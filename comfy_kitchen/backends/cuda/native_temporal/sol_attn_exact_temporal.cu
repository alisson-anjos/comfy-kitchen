/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Sol-Attn / Spark-Attn exact branch with fused H3 temporal bias: each query
// block walks its routed key-block list, resuming the online softmax (o/m/l)
// from route's handover.
//
// In ORDERED (Spark-Attn) mode, `ord` maps reordered positions back to their
// original sequence indices. Conditioning/motion-source rows live in the exact
// sink prefix `[0, sink_end * 64)` where `ord` is the identity (`key_order_from
// >= sink_end * 64`), while query rows resolve their original sequence index
// through `ord` before evaluating `ck_temporal_bias`.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

#include "sol_layout.cuh"
#include "temporal_bias.cuh"

namespace {
using namespace sol;

constexpr int HD = HEAD_DIM, BQ = BLOCK, BK = BLOCK;
constexpr int NWARP = BQ / 16, NTHREADS = NWARP * 32;
constexpr int KC = TILE_KC, NKT = TILE_NKT, NT = TILE_NT;   // tile shapes: sol_layout.cuh
constexpr int LDK = TILE_LDK, LDV = TILE_LDV;               // K / V^T tile row strides, XOR-swizzled
constexpr int TILE_B = BK * LDK > HD * LDV ? BK * LDK : HD * LDV;   // bytes of a staged tile, K or V^T
constexpr int NBUF = HD > 128 ? 3 : 4;
constexpr int SMEM = HD > 128 ? NBUF * TILE_B : 0;   // tiles past the static limit: sized at launch

#if SOL_HEAD_DIM <= 128 && defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900) || __CUDA_ARCH__ >= 1200)
#define SOL_EXACT_BOUNDS __launch_bounds__(NTHREADS, HD == 64 ? 4 : 3)
#else
#define SOL_EXACT_BOUNDS __launch_bounds__(NTHREADS)
#endif

template <typename TOut, bool ORDERED, bool PRESERVE_MASS>
__global__ void SOL_EXACT_BOUNDS sol_exact_kernel(
    const int8_t* __restrict__ qi, const float* __restrict__ qs,
    const int8_t* __restrict__ kiP, const float2* __restrict__ ksb,
    const int8_t* __restrict__ vTi, const float* __restrict__ vsc,
    const uint16_t* __restrict__ blk_idx, const int32_t* __restrict__ blk_cnt,
    const __nv_bfloat16* __restrict__ o_part, const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const int8_t* __restrict__ vRow,          // [B*H,Tp,D] int8, row-major (token tiles)
    const uint32_t* __restrict__ tok_idx, const int32_t* __restrict__ tok_cnt, int n_tok,
    TOut* __restrict__ out,
    int T, int Tp, int H, int NTB, float scale_log2, const float* temporal, float mass_log2,
    const int32_t* __restrict__ ord,   // ORDERED: [B*H, T] row order of the carriers (output goes back through it)
    const int32_t* __restrict__ q_ord, // ORDERED: ord when the q carriers were left in source row order, else null
    // summary tail (all null without it)
    const int8_t* __restrict__ sum_k,       // [B*H,NPAD,D] int8 summary keys (perm_d)
    const float2* __restrict__ sum_sb,      // [B*H,NPAD] (ks, log2 mass)
    const int8_t* __restrict__ sum_vT,      // [B*H][group][D][64] int8 summary V (vt_at)
    const uint32_t* __restrict__ sum_bits,  // [B*H,NQ,ceil(NTB/32)] unrouted blocks per query block
    int NPAD)
{
#if SOL_SUPPORTED_ARCH
#if SOL_HEAD_DIM > 128
    extern __shared__ __align__(16) int8_t sT[];
#else
    __shared__ __align__(16) int8_t sT[NBUF * TILE_B];
#endif
#define BUF(b)  (sT + (size_t)(b) * TILE_B)

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, qd = lane & 3;
    const int q_block = blockIdx.x, bh = blockIdx.y;
    const int batch = bh / H, head = bh % H;
    const int64_t bh_base = (int64_t)batch * T * H * HD + (int64_t)head * HD;
    const int64_t bh_s    = (int64_t)batch * T * H + head;
    const int64_t vT_base = (int64_t)bh * HD * Tp;
    const int64_t vsc_base = (int64_t)bh * HD;
    const int64_t kp_base = (int64_t)bh * Tp;   // pre-permuted K is [B*H, Tp, D]
    const int64_t kd_base = (int64_t)bh * Tp * HD;

    const int q_row0 = q_block * BQ + warp * 16 + g;
    const int orig_q0 = (ORDERED && ord) ? ord[(int64_t)bh * T + min(q_row0, T - 1)] : q_row0;
    const int orig_q1 = (ORDERED && ord) ? ord[(int64_t)bh * T + min(q_row0 + 8, T - 1)] : (q_row0 + 8);

    const int m_sa = (int)temporal[0], m_sb = (int)temporal[1];
    const CkRowTime qrow[2] = {ck_row_time(orig_q0, q_row0 < T, temporal), ck_row_time(orig_q1, q_row0 + 8 < T, temporal)};

    uint32_t qa[KC][4];
    float qsc[2];
    {
        int r0 = min(q_row0, T - 1), r1 = min(q_row0 + 8, T - 1);
        if (ORDERED && q_ord) { r0 = q_ord[(int64_t)bh * T + r0]; r1 = q_ord[(int64_t)bh * T + r1]; }
        const int8_t* p0 = qi + bh_base + (int64_t)r0 * H * HD;
        const int8_t* p1 = qi + bh_base + (int64_t)r1 * H * HD;
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            const int c0 = kc * 32 + qd * 8;      // perm_d put a0 and a2 side by side
            const uint2 a0 = *reinterpret_cast<const uint2*>(p0 + c0);
            const uint2 a1 = *reinterpret_cast<const uint2*>(p1 + c0);
            qa[kc][0] = a0.x; qa[kc][2] = a0.y;
            qa[kc][1] = a1.x; qa[kc][3] = a1.y;
        }
        qsc[0] = qs[bh_s + (int64_t)r0 * H] * scale_log2;
        qsc[1] = qs[bh_s + (int64_t)r1 * H] * scale_log2;
    }

    const uint16_t* my_idx = blk_idx + (int64_t)(bh * gridDim.x + q_block) * NTB;
    const int n_blocks = blk_cnt[bh * gridDim.x + q_block];

    // resume route's state: one (o, m, l) per (b, h, query block)
    float o_acc[NT][4];
    float m_r[2], l_r[2], c_r[2];   // c_r: scale o_acc / l_r are carried in
    {
        const int64_t qb_s = (int64_t)bh * gridDim.x + q_block;
        const __nv_bfloat16* orow = o_part + qb_s * HD;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c = nt * 8 + qd * 2;
            const float v0 = __bfloat162float(orow[c]);
            const float v1 = __bfloat162float(orow[c + 1]);
            o_acc[nt][0] = v0; o_acc[nt][2] = v0;
            o_acc[nt][1] = v1; o_acc[nt][3] = v1;
        }
        m_r[0] = m_r[1] = m_part[qb_s];
        c_r[0] = c_r[1] = m_part[qb_s];
        l_r[0] = l_r[1] = l_part[qb_s];
    }

    constexpr int KCH = HD / 16, CPT = HD / 32;   // 16 B chunks per K row; chunks per thread and tile
    constexpr int KROWS = NTHREADS / KCH;         // K rows per pass, when it is whole rows
    constexpr bool K_STRIDE = KROWS * KCH == NTHREADS;
    static_assert(NTHREADS == 128 && BK * KCH == CPT * NTHREADS, "staging assumes HD / 32 chunks per thread");
    int sk_off[CPT];   // only [0] is live under K_STRIDE
    #pragma unroll
    for (int i = 0; i < CPT; ++i) {
        const unsigned c = tid + i * NTHREADS, r = c / KCH;
        sk_off[i] = r * LDK + (((c % KCH) ^ swz_k(r)) << 4);
    }
    const int sv_off = (tid >> 2) * LDV + (((tid & 3) ^ swz_v(tid >> 2)) << 4);
    const int8_t* const k_src0 = kiP + kd_base + tid * 16;
    const int8_t* const v_src0 = vTi + vT_base + tid * 16;
    auto stage_k = [&](int kbi, int buf) {
        const int8_t* src = k_src0 + (int64_t)kbi * BK * HD;
        #pragma unroll
        for (int i = 0; i < CPT; ++i)
            cp_async16(BUF(buf) + (K_STRIDE ? sk_off[0] + i * KROWS * LDK : sk_off[i]), src + i * NTHREADS * 16);
    };
    auto stage_v = [&](int kbi, int buf) {
        const int8_t* src = v_src0 + (int64_t)kbi * HD * BK;
        #pragma unroll
        for (int i = 0; i < CPT; ++i) cp_async16(BUF(buf) + sv_off + i * 32 * LDV, src + i * 32 * BK);
    };

    static_assert(NBUF == 3 || NBUF == 4, "the requests below name the halves of three or four buffers");

    // Redistribute (preserve_mass): compute the per-query constant shift_log2 that
    // restores the motion-reference share to native_share * reference_mass:
    //   shift_log2(q) = log2(sum_{k in R} 2^s) - log2(sum_{k in R} 2^{s - p*LOG2E}) + mass_log2.
    // QK-only pre-pass over the motion-reference blocks [sa/64, ceil(sb/64)) using
    // BUF(0..1) before the main loop; zero V loads, zero extra output accumulators.
    float shift_log2[2] = {0.f, 0.f};
    if constexpr (PRESERVE_MASS) {
        const int sa = (int)temporal[0], sb = (int)temporal[1];
        const int ta = (int)temporal[2], tb = (int)temporal[3];
        const bool q0_in = (q_row0 < T) && (orig_q0 >= ta && orig_q0 < tb);
        const bool q1_in = (q_row0 + 8 < T) && (orig_q1 >= ta && orig_q1 < tb);
        const bool active = (temporal[6] != 0.f && temporal[9] != 0.f);
        if (!active) {
            shift_log2[0] = q0_in ? mass_log2 : 0.f;
            shift_log2[1] = q1_in ? mass_log2 : 0.f;
        } else if (__syncthreads_or(q0_in || q1_in)) {
            const int kb_lo = sa / BK;
            const int kb_hi = (sb + BK - 1) / BK;
            const int n_ref = kb_hi - kb_lo;
            float m_nat[2] = {-1e30f, -1e30f}, l_nat[2] = {0.f, 0.f};
            float m_bia[2] = {-1e30f, -1e30f}, l_bia[2] = {0.f, 0.f};
            if (n_ref > 0) {
                stage_k(kb_lo, 0);
                cp_commit();
                for (int r = 0; r < n_ref; ++r) {
                    const int kbi = kb_lo + r;
                    const int cur = r & 1;
                    if (r + 1 < n_ref) {
                        stage_k(kbi + 1, cur ^ 1);
                        cp_commit();
                        cp_wait<1>();
                    } else {
                        cp_wait<0>();
                    }
                    __syncthreads();
                    int32_t s_acc[NKT][4];
                    tile_qk(BUF(cur), qa, g, qd, s_acc);
                    float p_val[NKT][4];
                    float bmax_unused[2] = {-1e30f, -1e30f};
                    tile_scores<false>(s_acc, ksb + kp_base + (int64_t)kbi * BK, qsc, qd, p_val, bmax_unused);
                    const int key_base = kbi * BK;
                    float tm_nat[2] = {-1e30f, -1e30f}, tm_bia[2] = {-1e30f, -1e30f};
                    float s_bia_val[NKT][4];
                    const CkTileBias tb_ref = ck_tile_bias_rows(qrow, key_base, sa, sb, temporal);
                    #pragma unroll
                    for (int nt = 0; nt < NKT; ++nt) {
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int row = e >> 1;
                            const int key = key_base + perm_key(nt * 8 + qd * 2 + (e & 1));
                            if (key >= sa && key < sb) {
                                const float sn = p_val[nt][e];
                                const float sbv = sn + ck_tile_bias_at(tb_ref, qrow, row, key, sa, temporal);
                                s_bia_val[nt][e] = sbv;
                                tm_nat[row] = fmaxf(tm_nat[row], sn);
                                tm_bia[row] = fmaxf(tm_bia[row], sbv);
                            } else {
                                s_bia_val[nt][e] = -1e30f;
                            }
                        }
                    }
                    #pragma unroll
                    for (int row = 0; row < 2; ++row) {
                        tm_nat[row] = fmaxf(tm_nat[row], __shfl_xor_sync(0xffffffffu, tm_nat[row], 1));
                        tm_nat[row] = fmaxf(tm_nat[row], __shfl_xor_sync(0xffffffffu, tm_nat[row], 2));
                        tm_bia[row] = fmaxf(tm_bia[row], __shfl_xor_sync(0xffffffffu, tm_bia[row], 1));
                        tm_bia[row] = fmaxf(tm_bia[row], __shfl_xor_sync(0xffffffffu, tm_bia[row], 2));
                        const float nm_nat = fmaxf(m_nat[row], tm_nat[row]);
                        const float nm_bia = fmaxf(m_bia[row], tm_bia[row]);
                        if (nm_nat > -1e29f) l_nat[row] *= exp2f(m_nat[row] - nm_nat);
                        if (nm_bia > -1e29f) l_bia[row] *= exp2f(m_bia[row] - nm_bia);
                        m_nat[row] = nm_nat;
                        m_bia[row] = nm_bia;
                    }
                    #pragma unroll
                    for (int nt = 0; nt < NKT; ++nt) {
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int row = e >> 1;
                            const int key = key_base + perm_key(nt * 8 + qd * 2 + (e & 1));
                            if (key >= sa && key < sb) {
                                l_nat[row] += exp2f(p_val[nt][e] - m_nat[row]);
                                l_bia[row] += exp2f(s_bia_val[nt][e] - m_bia[row]);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                l_nat[row] += __shfl_xor_sync(0xffffffffu, l_nat[row], 1);
                l_nat[row] += __shfl_xor_sync(0xffffffffu, l_nat[row], 2);
                l_bia[row] += __shfl_xor_sync(0xffffffffu, l_bia[row], 1);
                l_bia[row] += __shfl_xor_sync(0xffffffffu, l_bia[row], 2);
                const bool in_tgt = row ? q1_in : q0_in;
                if (in_tgt && l_nat[row] > 0.f && l_bia[row] > 0.f)
                    shift_log2[row] = (m_nat[row] - m_bia[row]) + (log2f(l_nat[row]) - log2f(l_bia[row])) + mass_log2;
                else if (in_tgt)
                    shift_log2[row] = mass_log2;
            }
        }
    }

    int kbi0 = n_blocks > 0 ? my_idx[0] : 0;   // block of tile kb
    int kbi1 = n_blocks > 1 ? my_idx[1] : 0;   // block of tile kb + 1
    auto request = [&](int half, int kbi) {
        if (half >> 1 < n_blocks) {
            if (half & 1) stage_v(kbi, half % NBUF);
            else stage_k(kbi, half % NBUF);
        }
        cp_commit();
    };
    #pragma unroll
    for (int i = 0; i < NBUF - 1; ++i) request(i, i < 2 ? kbi0 : kbi1);

    // Unbiased tile compute for token-augmentation tiles and Spark summary tiles
    // (all motion-reference keys are exact sink blocks and never appear here).
    auto compute_tile = [&](const float2* kb_src) {   // K in buffer 0, V^T in buffer 1
        int32_t s_acc[NKT][4];
        tile_qk(BUF(0), qa, g, qd, s_acc);
        float p_val[NKT][4];
        float bmax[2] = {m_r[0] - 20.f, m_r[1] - 20.f};
        bool has[2] = {true, true};
        tile_scores<true>(s_acc, kb_src, qsc, qd, p_val, bmax);
        tile_softmax_pv<false>(p_val, bmax, has, BUF(1), g, qd, m_r, l_r, c_r, o_acc);
    };

    for (int kb = 0; kb < n_blocks; ++kb) {
        const int kbi2 = kb + 2 < n_blocks ? my_idx[kb + 2] : 0;
        cp_wait<NBUF - 2>();   // K(kb) has landed
        __syncthreads();
        int32_t s_acc[NKT][4];
        tile_qk(BUF(2 * kb % NBUF), qa, g, qd, s_acc);
        request(2 * kb + NBUF - 1, kbi1);
        float p_val[NKT][4];
        float bmax[2] = {m_r[0] - 20.f, m_r[1] - 20.f};
        bool has[2] = {true, true};
        tile_scores<false>(s_acc, ksb + kp_base + (int64_t)kbi0 * BK, qsc, qd, p_val, bmax);
        const int logical_key_base = kbi0 * BK;
        // Only tiles holding motion keys can carry a penalty or a shift (uniform over the CTA).
        const bool has_motion = logical_key_base < m_sb && logical_key_base + BK > m_sa;
        if (has_motion && (qrow[0].in || qrow[1].in)) {
            const CkTileBias tb = ck_tile_bias_rows(qrow, logical_key_base, m_sa, m_sb, temporal);
            #pragma unroll
            for (int nt = 0; nt < NKT; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    // perm_key maps the MMA physical key slot back to its logical row.
                    const int row = e >> 1, key = logical_key_base + perm_key(nt * 8 + qd * 2 + (e & 1));
                    if (key >= m_sa && key < m_sb)
                        p_val[nt][e] += ck_tile_bias_at(tb, qrow, row, key, m_sa, temporal) + (PRESERVE_MASS ? shift_log2[row] : 0.f);
                }
            }
        }
        #pragma unroll
        for (int nt = 0; nt < NKT; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) bmax[e >> 1] = fmaxf(bmax[e >> 1], p_val[nt][e]);
        }
        cp_wait<NBUF - 2>();   // V(kb) has landed
        __syncthreads();
        tile_softmax_pv<false>(p_val, bmax, has, BUF((2 * kb + 1) % NBUF), g, qd, m_r, l_r, c_r, o_acc);
        request(2 * kb + NBUF, NBUF == 4 ? kbi2 : kbi1);
        kbi0 = kbi1;
        kbi1 = kbi2;
    }

    // token tiles: the listed tokens gathered into the block layout
    if (n_tok > 0) {
        cp_wait<0>();
        __syncthreads();
        float2* sKsb = reinterpret_cast<float2*>(BUF(2));
        const int NG = (gridDim.x + TOK_GROUP - 1) / TOK_GROUP;
        const int64_t qs_tok = (int64_t)bh * NG + q_block / TOK_GROUP;
        const int n_sel = min(tok_cnt[qs_tok], n_tok);
        const uint32_t* my_tok = tok_idx + qs_tok * n_tok;
        constexpr int VEC = HD / 16;
        for (int ti = 0; ti < (n_sel + BK - 1) / BK; ++ti) {
            const int nvalid = min(BK, n_sel - ti * BK);
            for (int idx = tid; idx < BK * VEC; idx += NTHREADS) {
                const int p = idx / VEC, c16 = idx % VEC, jj = perm_key(p);
                int8_t* dst = BUF(0) + p * LDK + ((c16 ^ swz_k(p)) << 4);
                if (jj < nvalid) {
                    const uint32_t t = my_tok[ti * BK + jj];
                    cp_async16(dst, kiP + kd_base + ((int64_t)(t >> 6) * BK + perm_key_inv(t & 63)) * HD + c16 * 16);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < BK) {
                const int jj = perm_key(tid);
                float2 kb = make_float2(0.f, NEG);
                if (jj < nvalid) {
                    const uint32_t t = my_tok[ti * BK + jj];
                    kb = ksb[kp_base + (int64_t)(t >> 6) * BK + perm_key_inv(t & 63)];
                }
                sKsb[tid] = kb;
            }
            for (int idx = tid; idx < BK * VEC; idx += NTHREADS) {
                const int j = idx / VEC, c16 = idx % VEC, kp = perm_d(j);
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (j < nvalid)
                    raw = *reinterpret_cast<const uint4*>(
                        vRow + ((int64_t)bh * Tp + my_tok[ti * BK + j]) * HD + c16 * 16);
                const uint8_t* b = reinterpret_cast<const uint8_t*>(&raw);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int c = c16 * 16 + i;
                    BUF(1)[c * LDV + (((kp >> 4) ^ swz_v(c)) << 4) + (kp & 15)] = (int8_t)b[i];
                }
            }
            cp_commit();
            cp_wait<0>();
            __syncthreads();
            compute_tile(sKsb);
            __syncthreads();
        }
    }

    // summary tiles: 64 key blocks per tile, each one virtual key whose bias carries the block's mass,
    // scored by every row with its own query
    if (ORDERED && sum_bits) {
        cp_wait<0>();
        __syncthreads();
        float2* sKsb = reinterpret_cast<float2*>(BUF(2));
        const uint32_t* my_bits = sum_bits + ((int64_t)bh * gridDim.x + q_block) * ((NTB + 31) >> 5);
        constexpr int VEC = HD / 16;
        for (int base = 0; base < NTB; base += BK) {
            const uint32_t w0 = my_bits[base >> 5], w1 = base + 32 < NTB ? my_bits[(base >> 5) + 1] : 0u;
            if (!(w0 | w1)) continue;
            for (int idx = tid; idx < BK * VEC; idx += NTHREADS) {
                const int p = idx / VEC, c16 = idx % VEC;
                cp_async16(BUF(0) + p * LDK + ((c16 ^ swz_k(p)) << 4),
                           sum_k + ((int64_t)bh * NPAD + base + p) * HD + c16 * 16);
            }
            for (int idx = tid; idx < HD * 4; idx += NTHREADS) {
                const int c = idx >> 2, part = idx & 3;
                cp_async16(BUF(1) + c * LDV + ((part ^ swz_v(c)) << 4),
                           sum_vT + (int64_t)bh * HD * NPAD + vt_at(base / BK, c) + part * 16);
            }
            if (tid < BK)
                sKsb[tid] = (((tid < 32 ? w0 : w1) >> (tid & 31)) & 1u)
                    ? sum_sb[(int64_t)bh * NPAD + base + tid] : make_float2(0.f, NEG);
            cp_commit();
            cp_wait<0>();
            __syncthreads();
            compute_tile(sKsb);
            __syncthreads();
        }
    }

    // l is zero only when a row got no mass from either branch; zeros are right there
    const float inv0 = 1.f / fmaxf(l_r[0], 1e-30f);
    const float inv1 = 1.f / fmaxf(l_r[1], 1e-30f);
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = q_row0 + rr * 8;
        if (r >= T) continue;
        const int o = ORDERED ? ord[(int64_t)bh * T + r] : r;
        if (o < 0) continue;
        const float inv = rr ? inv1 : inv0;
        TOut* orow = out + bh_base + (int64_t)o * H * HD;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c = nt * 8 + qd * 2;
            orow[c]     = from_f32<TOut>(o_acc[nt][rr * 2]     * inv * vsc[vsc_base + c]);
            orow[c + 1] = from_f32<TOut>(o_acc[nt][rr * 2 + 1] * inv * vsc[vsc_base + c + 1]);
        }
    }
#endif  // SOL_SUPPORTED_ARCH
}

}  // namespace

void launch_sol_exact_temporal(
    const void* qi, const void* qs, const void* kiP, const void* ksb,
    const void* vTi, const void* vsc,
    const void* blk_idx, const void* blk_cnt,
    const void* o_part, const void* m_part, const void* l_part,
    const void* vRow, const void* tok_idx, const void* tok_cnt, int n_tok, void* out,
    int B, int T, int Tp, int H, int NQ, int NTB,
    float scale_log2, int elem, const float* temporal, int preserve_mass, float mass_log,
    cudaStream_t stream,
    const void* ord, const void* q_ord,
    const void* sum_k, const void* sum_sb, const void* sum_vT, const void* sum_bits, int NPAD)
{
    dim3 grid(NQ, B * H);
    const float mass_log2 = mass_log * 1.4426950408889634f;
#define SOLX_LAUNCH(TOut, ORD, PM)                                                     \
    allow_smem(sol_exact_kernel<TOut, ORD, PM>, SMEM);                                 \
    sol_exact_kernel<TOut, ORD, PM><<<grid, NTHREADS, SMEM, stream>>>(                 \
        (const int8_t*)qi, (const float*)qs, (const int8_t*)kiP, (const float2*)ksb,   \
        (const int8_t*)vTi, (const float*)vsc,                                         \
        (const uint16_t*)blk_idx, (const int32_t*)blk_cnt,                             \
        (const __nv_bfloat16*)o_part, (const float*)m_part, (const float*)l_part,     \
        (const int8_t*)vRow, (const uint32_t*)tok_idx, (const int32_t*)tok_cnt, n_tok, \
        (TOut*)out, T, Tp, H, NTB, scale_log2, temporal, mass_log2,                    \
        (const int32_t*)ord, (const int32_t*)q_ord,                                    \
        (const int8_t*)sum_k, (const float2*)sum_sb, (const int8_t*)sum_vT,            \
        (const uint32_t*)sum_bits, NPAD)
#define SOLX_DISPATCH(ORD, PM)                                                         \
    if (elem == sol::SOL_FP16) { SOLX_LAUNCH(__half, ORD, PM); }                       \
    else { SOLX_LAUNCH(__nv_bfloat16, ORD, PM); }
    if (ord) {
        if (preserve_mass) { SOLX_DISPATCH(true, true); }
        else { SOLX_DISPATCH(true, false); }
    } else {
        if (preserve_mass) { SOLX_DISPATCH(false, true); }
        else { SOLX_DISPATCH(false, false); }
    }
#undef SOLX_DISPATCH
#undef SOLX_LAUNCH
}
