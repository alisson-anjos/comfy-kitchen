# SPDX-License-Identifier: Apache-2.0
"""Experimental one-pass H3 temporal attention for Comfy Kitchen CUDA.

B=1, D=128, native conditioning before the target, equal Q/K/V length.
No global GPU constants, no score-matrix allocation, no per-frame attention loop.
Build the isolated native extension explicitly; existing Kitchen _C is untouched.
"""
import ctypes as C
from dataclasses import dataclass, field
import math
import sys
from pathlib import Path
import torch

VERSION = 'h3_native_temporal_kernel_v1'
_LIBRARIES = {}
_FEATURE_PRUNING = 1  # bit 0 of ck_temporal_features()


@dataclass(frozen=True)
class TemporalPolicy:
    source_start: int
    source_stop: int
    target_start: int
    target_stop: int
    source_frame_rows: int
    target_frame_rows: int
    frame_times: tuple
    strength: float = 2.
    window: float = .2
    falloff: float = .25
    cap: float = 6.
    _buffers: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self):
        rows=(self.source_start,self.source_stop,self.target_start,self.target_stop,self.source_frame_rows,self.target_frame_rows)
        if any(isinstance(v,bool) or not isinstance(v,int) for v in rows):
            raise ValueError('Temporal row bounds/counts must be integers')
        if not (0<=self.source_start<self.source_stop<=self.target_start<self.target_stop<2**24):
            raise ValueError('Native temporal policy requires disjoint source-before-target segments below 2**24 rows')
        if min(self.source_frame_rows,self.target_frame_rows)<=0:
            raise ValueError('Frame row counts must be positive')
        object.__setattr__(self,'frame_times',tuple(float(v) for v in self.frame_times))
        n=len(self.frame_times)
        if not n or self.source_stop-self.source_start != n*self.source_frame_rows or self.target_stop-self.target_start != n*self.target_frame_rows:
            raise ValueError('Temporal frame grids must have equal frame counts and fixed spatial rows')
        if not all(math.isfinite(v) for v in self.frame_times) or any(a>=b for a,b in zip(self.frame_times,self.frame_times[1:])):
            raise ValueError('Physical frame timestamps must be finite and strictly increasing')
        if not all(math.isfinite(v) for v in (self.strength,self.window,self.falloff,self.cap)) or min(self.strength,self.window,self.cap)<0 or self.falloff<=0:
            raise ValueError('Invalid temporal penalty parameters')

    def tensor(self,device):
        stream=torch.cuda.current_stream(device)
        key=(str(device),stream.cuda_stream)
        if key not in self._buffers:
            values=[self.source_start,self.source_stop,self.target_start,self.target_stop,self.source_frame_rows,self.target_frame_rows,self.strength,self.window,self.falloff,self.cap,*self.frame_times]
            self._buffers[key]=torch.tensor(values,dtype=torch.float32,device=device)
        return self._buffers[key]


def _library(device):
    major,minor=torch.cuda.get_device_capability(device);arch=f'{major}{minor}'
    if arch not in _LIBRARIES:
        suffix='.dll' if sys.platform=='win32' else '.so'
        path=Path(__file__).parent/'backends/cuda/native_temporal'/(f'libck_temporal_sm{arch}'+suffix)
        if not path.is_file():
            raise RuntimeError(f'Native temporal extension missing for SM{arch}. Build comfy_kitchen/backends/cuda/native_temporal/build.py --arch {arch}; existing Kitchen attention is unaffected.')
        lib=C.CDLL(str(path))
        lib.ck_temporal_abi_version.restype=C.c_int
        lib.ck_temporal_arch.restype=C.c_int
        if lib.ck_temporal_abi_version()!=1 or lib.ck_temporal_arch()!=int(arch):
            raise RuntimeError('Native temporal extension ABI or GPU architecture mismatch; rebuild the overlay.')
        ptr=C.c_void_p;meta=C.POINTER(C.c_int64)
        lib.ck_temporal_last_error.restype=C.c_char_p
        lib.ck_temporal_sol_workspace.argtypes=[C.c_int]*3;lib.ck_temporal_sol_workspace.restype=C.c_int64
        lib.ck_temporal_sol.argtypes=[ptr]*7+[meta,C.c_float,C.c_float,C.c_uint64];lib.ck_temporal_sol.restype=C.c_int
        if hasattr(lib,'ck_temporal_spark'):
            lib.ck_temporal_spark.argtypes=[ptr]*8+[meta,C.c_float,C.c_float,C.c_float,C.c_uint64];lib.ck_temporal_spark.restype=C.c_int
        if hasattr(lib,'ck_temporal_features'):
            lib.ck_temporal_features.argtypes=[];lib.ck_temporal_features.restype=C.c_int
        lib.ck_temporal_dense.argtypes=[ptr]*8+[meta,C.c_float,C.c_uint64];lib.ck_temporal_dense.restype=C.c_int
        _LIBRARIES[arch]=lib
    return _LIBRARIES[arch]


def is_available(device=None):
    if sys.platform not in ('linux','win32') or not torch.cuda.is_available():return False
    device=torch.device('cuda') if device is None else torch.device(device)
    if device.type!='cuda':return False
    major,minor=torch.cuda.get_device_capability(device)
    suffix='.dll' if sys.platform=='win32' else '.so'
    return (Path(__file__).parent/'backends/cuda/native_temporal'/(f'libck_temporal_sm{major}{minor}'+suffix)).is_file()


def supports_spark(device=None):
    if not is_available(device):
        return False
    device=torch.device('cuda') if device is None else torch.device(device)
    try:
        return hasattr(_library(device),'ck_temporal_spark')
    except RuntimeError:
        return False


def supports_temporal_pruning(device=None):
    """True when the loaded native binary itself reports far-field pruning.

    A binary older than this file still exports ck_temporal_spark but reads the
    pruning flag as preserve_mass, so the symbol alone is not enough. The key-order
    helpers of the installed Comfy Kitchen are needed too.
    """
    if not supports_spark(device):
        return False
    device=torch.device('cuda') if device is None else torch.device(device)
    return _has_pruning(_library(device)) and _has_key_order_helpers()


def _has_pruning(lib):
    return hasattr(lib,'ck_temporal_features') and bool(lib.ck_temporal_features() & _FEATURE_PRUNING)


def _has_key_order_helpers():
    from comfy_kitchen.backends import cuda as ck_cuda
    return hasattr(ck_cuda,'_group_rows') and (hasattr(ck_cuda,'_key_basis') or hasattr(ck_cuda,'_feature_basis'))


def _validate_pruning_chunk(chunk):
    if isinstance(chunk, bool) or not isinstance(chunk, int):
        raise ValueError('temporal_pruning_chunk must be an integer')
    if chunk != 0 and (chunk <= 64 or chunk % 64 != 0):
        raise ValueError(f'temporal_pruning_chunk must be 0 or a multiple of 64 > 64, got {chunk}')


def _sol_key_order_chunked(q, k, start, chunk_tokens):
    """Return int32 [B, H, T] key order grouping [start, T) inside local temporal chunks.

    Supports both the newer upstream comfy_kitchen (_key_basis + _group_rows(feat, order, start))
    and older installed releases (_feature_basis + _group_rows(feat)). Returns None if neither
    helper API is available so callers can fall back to global sol_key_order without pruning.
    """
    from comfy_kitchen.backends import cuda as ck_cuda

    batch, t, h, d = q.shape
    n, bh, dev = t - start, batch * h, q.device
    if n <= chunk_tokens:
        return ck_cuda.sol_key_order(q, k, start)

    order = torch.arange(t, device=dev, dtype=torch.int32).expand(bh, t).contiguous()
    head_rows = lambda x, b, rows: x[b, rows].transpose(0, 1)  # noqa: E731

    if hasattr(ck_cuda, '_key_basis') and hasattr(ck_cuda, '_group_rows'):
        basis_rows = ck_cuda._SOL_GROUP_BASIS_ROWS
        r = min(ck_cuda._SOL_GROUP_DIMS, d)

        def sample(x, want):
            step = max(1, n // want)
            i = torch.arange(n // step, device=dev)
            rows = start + i * step + (((i * 2654435769) & 0xFFFFFFFF) * step >> 32)
            x = torch.cat([head_rows(x, b, rows) for b in range(batch)]).float()
            x *= 127.0 / x.abs().amax(-1, keepdim=True).clamp_(min=1e-20)
            return x.round_().to(torch.int8)

        dir8, dsc, _ = ck_cuda._key_basis(
            sample(q, basis_rows[0]),
            sample(k, basis_rows[1]),
            torch.zeros(bh, d, dtype=torch.float32, device=dev),
        )
        w = (dir8 * dsc.unsqueeze(-1)).transpose(1, 2).to(k.dtype)
        feat = torch.empty(bh, n, r, dtype=torch.int8, device=dev)
        for b in range(batch):
            f = torch.bmm(head_rows(k, b, slice(start, None)), w[b * h:(b + 1) * h])
            f *= 127.0 / torch.linalg.vector_norm(f, dim=-1, keepdim=True, dtype=torch.float32).clamp_(min=1e-12)
            feat[b * h:(b + 1) * h] = f.round_()

        n_full = n // chunk_tokens
        full_n = n_full * chunk_tokens
        feat_c = torch.zeros(bh, chunk_tokens + 1, r, dtype=torch.int8, device=dev)
        chunk_ord = torch.empty(bh, chunk_tokens, dtype=torch.int32, device=dev)
        for c in range(n_full):
            c0 = c * chunk_tokens
            c1 = c0 + chunk_tokens
            feat_c[:, :chunk_tokens] = feat[:, c0:c1]
            ck_cuda._group_rows(feat_c, chunk_ord, 0)
            order[:, start + c0 : start + c1] = chunk_ord + (start + c0)

        rem = n - full_n
        if rem > 64:
            feat_r = torch.zeros(bh, rem + 1, r, dtype=torch.int8, device=dev)
            feat_r[:, :rem] = feat[:, full_n:]
            rem_ord = torch.empty(bh, rem, dtype=torch.int32, device=dev)
            ck_cuda._group_rows(feat_r, rem_ord, 0)
            order[:, start + full_n : t] = rem_ord + (start + full_n)
        return order.view(batch, h, t)

    if hasattr(ck_cuda, '_feature_basis') and hasattr(ck_cuda, '_group_rows'):
        basis_rows = ck_cuda._SOL_GROUP_BASIS_ROWS
        r = min(ck_cuda._SOL_GROUP_DIMS, d)
        step = max(1, n // basis_rows)
        w = ck_cuda._feature_basis(
            lambda: torch.cat([head_rows(q, b, slice(start, None, step)) for b in range(batch)]).float(),
            lambda: torch.cat([head_rows(k, b, slice(start, None, step)) for b in range(batch)]).float(),
            r,
        ).to(k.dtype)
        feat = torch.empty(bh, n, r, dtype=k.dtype, device=dev)
        for b in range(batch):
            torch.bmm(head_rows(k, b, slice(start, None)), w[b * h:(b + 1) * h], out=feat[b * h:(b + 1) * h])
        feat /= torch.linalg.vector_norm(feat, dim=-1, keepdim=True, dtype=torch.float32).clamp_(min=1e-12)

        n_full = n // chunk_tokens
        full_n = n_full * chunk_tokens
        if n_full > 0:
            max_chunks_per_call = max(1, 65535 // max(bh, 1))
            feat_full = feat[:, :full_n].view(bh, n_full, chunk_tokens, r)
            for c0 in range(0, n_full, max_chunks_per_call):
                c1 = min(n_full, c0 + max_chunks_per_call)
                nc = c1 - c0
                feat_c = torch.empty(bh * nc, chunk_tokens + 1, r, dtype=k.dtype, device=dev)
                feat_c[:, :chunk_tokens] = feat_full[:, c0:c1].reshape(bh * nc, chunk_tokens, r)
                feat_c[:, chunk_tokens] = 0
                sub_ord = ck_cuda._group_rows(feat_c).to(torch.int32).view(bh, nc, chunk_tokens)
                offsets = start + torch.arange(c0, c1, device=dev, dtype=torch.int32) * chunk_tokens
                sub_ord.add_(offsets.view(1, nc, 1))
                order[:, start + c0 * chunk_tokens : start + c1 * chunk_tokens] = sub_ord.reshape(bh, nc * chunk_tokens)

        rem = n - full_n
        if rem > 64:
            feat_r = torch.empty(bh, rem + 1, r, dtype=k.dtype, device=dev)
            feat_r[:, :rem] = feat[:, full_n:]
            feat_r[:, rem] = 0
            order[:, start + full_n : t] = (ck_cuda._group_rows(feat_r) + (start + full_n)).to(torch.int32)
        return order.view(batch, h, t)

    return None


def _validate(q,k,v,policy):
    if q.ndim!=4 or q.shape!=k.shape or q.shape!=v.shape or q.shape[0]!=1 or q.shape[-1]!=128:
        raise ValueError('Native temporal CUDA attention requires matching [1,H,N,128] Q/K/V')
    if q.numel()>=2**32:
        raise ValueError('Packed sequence exceeds the native temporal carrier offset range')
    if not q.is_cuda or q.device!=k.device or q.device!=v.device:
        raise ValueError('Native temporal Q/K/V must share a CUDA device')
    if q.dtype not in (torch.float16,torch.bfloat16) or q.dtype!=k.dtype or q.dtype!=v.dtype:
        raise ValueError('Native temporal attention requires matching FP16/BF16 Q/K/V')
    if not isinstance(policy,TemporalPolicy) or policy.target_stop>q.shape[2]:
        raise ValueError('Temporal policy exceeds the packed sequence')
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q,k,v)):
        raise ValueError('Native temporal kernels are inference-only')


def _checked(lib,status):
    if status<0:
        raise RuntimeError(lib.ck_temporal_last_error().decode(errors='replace'))


def int8_attention(q,k,v,policy,*,scale=None):
    """Kitchen quantization once, followed by one dense temporally biased launch."""
    _validate(q,k,v,policy)
    from comfy_kitchen.sage_attention import prequantize_int8_attention
    with torch.cuda.device(q.device):
        lib=_library(q.device);p=prequantize_int8_attention(q,k,v,scale=scale)
        if p.original_head_dim!=128 or p.cta_k not in (64,128):
            raise RuntimeError('Unsupported Kitchen prequantized carrier layout')
        # Native Kitchen's public prequantized contract: contiguous BHND Q/K,
        # flattened [B*H*D,padded_N] V, per-thread Q/K scales.
        expected_qsc=(1,q.shape[1],((q.shape[2]+127)//128)*32)
        expected_ksc=(1,q.shape[1],((q.shape[2]+p.cta_k-1)//p.cta_k)*4)
        if tuple(p.q_scale.shape)!=expected_qsc or tuple(p.k_scale.shape)!=expected_ksc or p.v_scale.numel()!=q.shape[1]*128:
            raise RuntimeError('Kitchen quantization scale layout changed; update the temporal extension.')
        if not all(t.is_contiguous() for t in (p.q,p.k,p.v,p.q_scale,p.k_scale,p.v_scale)):
            raise RuntimeError('Kitchen carrier layout changed; refusing unsafe temporal kernel dispatch')
        out=torch.empty_like(q,memory_format=torch.contiguous_format)
        metadata=(C.c_int64*5)(q.shape[2],q.shape[1],p.v.shape[1],p.cta_k,1 if q.dtype==torch.float16 else 2)
        parameters=policy.tensor(q.device)
        args=[t.data_ptr() for t in (p.q,p.k,p.v,out,p.q_scale,p.k_scale,p.v_scale,parameters)]
        status=lib.ck_temporal_dense(*args,metadata,p.attention_scale,torch.cuda.current_stream(q.device).cuda_stream)
        _checked(lib,status)
        return out


def sol_attn(q,k,v,policy,*,tau=1.3,token_aug=256,sink_q=(0,0),topk_ratio=0.0,key_order_from=None,order=None,preserve_mass=False,mass_log=0.0,temporal_pruning_chunk=0,_exact_all_keys=False,_fixed_key_bias=None):
    """One native Sol/Spark pipeline; temporal penalty (and optional redistribute
    mass preservation and far-field temporal pruning) fused in its exact consumer.

    All conditioning keys are exact sinks. The remaining video keys retain
    Sol's routing/pooled approximation or Spark's key-grouped top-k + summary
    tail. Setting temporal_pruning_chunk (e.g. 4096 or 2048) groups target keys
    inside local temporal windows and folds pure-far motion-reference blocks
    through their summary keys on clips with >= 24 latent frames. It is ignored when
    the loaded binary has no pruning (see supports_temporal_pruning). Private controls
    are test oracles.
    """
    _validate_pruning_chunk(temporal_pruning_chunk)
    _validate(q,k,v,policy)
    if not math.isfinite(tau) or not 0<=tau<=4:
        raise ValueError('sol-attn tau must be finite in [0,4]')
    if not math.isfinite(topk_ratio) or not 0<=topk_ratio<1:
        raise ValueError('sol-attn topk_ratio must be finite in [0,1)')
    if not math.isfinite(mass_log):
        raise ValueError('sol-attn mass_log must be finite')
    if order is not None and key_order_from is not None:
        raise ValueError('sol-attn: give order or key_order_from, not both')
    if (order is not None or key_order_from is not None) and token_aug:
        raise ValueError('spark-attn does not support token_aug')
    if token_aug not in (0,64,128,192,256):raise ValueError('Invalid token augmentation budget')
    n=q.shape[2];blocks=(n+63)//64
    if len(sink_q)!=2 or not 0<=sink_q[0]<=sink_q[1]<=blocks:raise ValueError('Invalid dense query block interval')
    sink_end=blocks if _exact_all_keys else (policy.target_start+63)//64
    use_spark=bool(topk_ratio>0 or order is not None or key_order_from is not None or preserve_mass)
    fixed=None
    if _fixed_key_bias is not None:
        if _fixed_key_bias.shape!=(n,) or _fixed_key_bias.device!=q.device or not torch.isfinite(_fixed_key_bias).all():
            raise ValueError('Invalid diagnostic key bias')
        fixed=(_fixed_key_bias.float()*math.log2(math.e)).contiguous()
    prune_active=bool(
        temporal_pruning_chunk > 0
        and key_order_from is not None
        and order is None
        and fixed is None
        and policy.strength > 0
        and policy.cap > 0
        and len(policy.frame_times) >= 24
        and (n - int(key_order_from)) > temporal_pruning_chunk * 4
    )
    with torch.cuda.device(q.device):
        lib=_library(q.device);heads=q.shape[1]
        if use_spark and not hasattr(lib,'ck_temporal_spark'):
            raise RuntimeError('Native temporal extension predates Spark-Attn support; rebuild the temporal overlay.')
        prune_active=prune_active and _has_pruning(lib)
        qn,kn,vn=[t.transpose(1,2) for t in (q,k,v)]
        # Kitchen producer uses aligned 16-byte loads; contiguous NHD is the
        # conservative fallback for unusual tensor views.
        qn,kn,vn=[t if t.stride(-1)==1 and t.data_ptr()%16==0 and all(t.shape[i]<=1 or t.stride(i)%8==0 for i in range(3)) else t.contiguous() for t in (qn,kn,vn)]
        if key_order_from is not None:
            start=int(key_order_from)
            if start<sink_end*64:
                raise ValueError(f'spark-attn key_order_from ({start}) must be >= exact sink prefix ({sink_end*64})')
            if start<n:
                if prune_active:
                    chunked=_sol_key_order_chunked(qn,kn,start,temporal_pruning_chunk)
                    if chunked is not None:
                        order=chunked
                    else:
                        prune_active=False
                if order is None:
                    from comfy_kitchen.backends.cuda import sol_key_order
                    order=sol_key_order(qn,kn,start)
            else:
                prune_active=False
                order=torch.arange(n,device=q.device,dtype=torch.int32).expand(1,heads,n).contiguous()
        elif order is not None:
            if order.dtype!=torch.int32 or tuple(order.shape)!=(1,heads,n) or order.device!=q.device:
                raise ValueError(f'spark-attn order must be int32 [1,{heads},{n}] on {q.device}')
            order=order.contiguous()
        size=lib.ck_temporal_sol_workspace(n,heads,token_aug);_checked(lib,size)
        workspace=torch.empty(size,dtype=torch.uint8,device=q.device)
        out=torch.empty((1,n,heads,128),dtype=q.dtype,device=q.device)
        parameters=policy.tensor(q.device)
        if use_spark:
            non_sink=max(0,blocks-sink_end)
            topk_count=max(0,min(non_sink-1,max(1,round(float(topk_ratio)*non_sink)))) if topk_ratio>0 else -1
            tail=2 if order is not None else 1
            flags=(1 if preserve_mass else 0)|(2 if prune_active else 0)
            values=[n,heads,1 if q.dtype==torch.float16 else 0,sink_end,*sink_q,token_aug,*qn.stride()[:3],*kn.stride()[:3],*vn.stride()[:3],topk_count,tail,flags]
            metadata=(C.c_int64*len(values))(*values)
            status=lib.ck_temporal_spark(qn.data_ptr(),kn.data_ptr(),vn.data_ptr(),None if order is None else order.data_ptr(),out.data_ptr(),workspace.data_ptr(),parameters.data_ptr(),None if fixed is None else fixed.data_ptr(),metadata,tau,128**-.5,float(mass_log),torch.cuda.current_stream(q.device).cuda_stream)
        else:
            values=[n,heads,1 if q.dtype==torch.float16 else 0,sink_end,*sink_q,token_aug,*qn.stride()[:3],*kn.stride()[:3],*vn.stride()[:3]]
            metadata=(C.c_int64*len(values))(*values)
            status=lib.ck_temporal_sol(qn.data_ptr(),kn.data_ptr(),vn.data_ptr(),out.data_ptr(),workspace.data_ptr(),parameters.data_ptr(),None if fixed is None else fixed.data_ptr(),metadata,tau,128**-.5,torch.cuda.current_stream(q.device).cuda_stream)
        _checked(lib,status)
        return out.transpose(1,2)
