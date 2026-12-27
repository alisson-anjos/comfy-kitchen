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

// Sol-Attn / Spark-Attn temporal orchestration over one caller-allocated workspace.
// Supports both Sol-Attn (tau threshold + optional token_aug) and Spark-Attn
// (per-head key grouping order + top-k routing + summary tail) with fused H3
// temporal bias in the exact consumer.

#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "sol_layout.cuh"

// Sibling-TU launchers. C++ linkage on purpose: a drifted prototype fails to
// link instead of corrupting at runtime.
void launch_sol_preprocess(const void*, const void*, const void*, void*, void*, void*,
                           void*, void*, void*, void*, void*, void*, void*, void*, void*,
                           void*, const void*, const void*, const void*,
                           int, int, int, int, int, int, int, int,
                           int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           int64_t, int64_t, int64_t, float, float, int, cudaStream_t);
size_t sol_preprocess_scratch_bytes(int, int, int);
void launch_sol_vtranspose(const void*, const void*, void*, void*, int, int, int, int,
                           int64_t, int64_t, int64_t, int, cudaStream_t, const void*);
void launch_sol_route(const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, void*, void*, void*, void*, void*, void*,
                      void*, const void*, int,
                      int, int, int, int, int, int, int, int, int, int, int, int,
                      float, cudaStream_t, int, const void*);
void launch_sol_topk_threshold(const void*, void*, int, int, int, int, int, int, cudaStream_t);
void launch_sol_summary(const void*, const void*, const void*, const void*, void*, void*, void*, void*,
                        int, int, int, int, int, int, int, float, cudaStream_t);
void launch_sol_exact_temporal(const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, const void*, const void*, int, void*,
                      int, int, int, int, int, int, float, int, const float*, int, float, cudaStream_t,
                      const void*, const void*, const void*, const void*, const void*, const void*, int, int);
void launch_sol_token(const void*, const void*, const void*, void*, void*, void*, void*,
                      const void*, const void*, const void*, void*, void*,
                      void*, void*, void*, void*, void*, void*, void*, void*, void*,
                      int, int, int, int, int, int, int, int, int, float, cudaStream_t);
int sol_token_splits(int, int, int);

namespace {

constexpr int HD = sol::HEAD_DIM;
constexpr int BLK = sol::BLOCK;

inline size_t align_slot(size_t n) { return (n + 127u) & ~(size_t)127u; }

struct Plan {
    int Tp, NTB, NPAD, NQ;
    size_t qiP, qs, kiP, ksb, vTi, vsc, kciP, kcs, vcT, thr, cen8, cens;
    size_t idx, cnt, oPart, mPart, lPart, statsV, qmean, vRow, tokIdx, tokCnt, tokRef, tokHist, tokBits;
    size_t tokTiles, tokTileCnt, gCen8, gCens, gRef, gBits;
    size_t tokPartO, tokPartM, tokPartL, skiP, sksb, svT, scratch, total;

    Plan(int B, int T, int H, int n_tok) {
        NTB = (T + BLK - 1) / BLK;
        Tp = NTB * BLK;
        NPAD = ((NTB + 63) / 64) * 64;      // route reads pooled keys in 64-block groups
        NQ = (T + BLK - 1) / BLK;
        const size_t bh = (size_t)B * H, tok = (size_t)B * T * H;
        size_t o = 0;
        auto take = [&](size_t bytes) { const size_t s = o; o = align_slot(o + bytes); return s; };
        qiP     = take(tok * HD);
        qs      = take(tok * sizeof(float));
        kiP     = take(bh * Tp * HD);
        ksb     = take(bh * Tp * 2 * sizeof(float));
        vTi     = take(bh * HD * Tp);
        vsc     = take(bh * HD * sizeof(float));
        kciP    = take(bh * NPAD * HD);
        kcs     = take(bh * NPAD * sizeof(float));
        vcT     = take(bh * HD * NPAD * sizeof(uint16_t));
        thr     = take(bh * NQ * sizeof(float));
        idx     = take(bh * NQ * NTB * sizeof(uint16_t));   // the only T^2 term
        cnt     = take(bh * NQ * sizeof(int32_t));
        cen8    = take(bh * NQ * HD);
        cens    = take(bh * NQ * sizeof(float));
        // route -> exact handover: one (o, m, l) per (b, h, query block)
        oPart   = take(bh * NQ * HD * sizeof(uint16_t));
        mPart   = take(bh * NQ * sizeof(float));
        lPart   = take(bh * NQ * sizeof(float));
        statsV  = take(bh * HD * sizeof(float));   // producer vamax accumulator
        qmean   = take(bh * NQ * HD * sizeof(float));     // f32 query-block means (coarse branch, token routing)
        // token routing (empty at n_tok 0)
        const size_t on = n_tok > 0 ? 1 : 0;
        const size_t NG = (NQ + sol::TOK_GROUP - 1) / sol::TOK_GROUP, W = (NTB + 31) / 32;
        vRow    = take(on * bh * Tp * HD);
        tokRef  = take(on * bh * NQ * sizeof(float));             // per query block (route)
        tokBits = take(bh * NQ * W * sizeof(uint32_t));           // also the summary tail's mask
        gCen8   = take(on * bh * NG * HD);                        // per group
        gCens   = take(on * bh * NG * sizeof(float));
        gRef    = take(on * bh * NG * sizeof(float));
        gBits   = take(on * bh * NG * W * sizeof(uint32_t));
        tokIdx  = take(on * bh * NG * n_tok * sizeof(uint32_t));
        tokCnt  = take(on * bh * NG * sizeof(int32_t));
        tokHist = take(on * bh * NG * sol::TOK_HIST_BINS * sizeof(uint32_t));
        const size_t groups = (size_t)((NG + BLK - 1) / BLK) * bh;   // CTAs of 64 rows
        tokTiles = take(on * groups * NTB * sizeof(uint16_t));
        tokTileCnt = take(on * groups * sizeof(int32_t));
        const size_t parts = (size_t)sol_token_splits(B, H, (int)NG) * bh * NG;
        tokPartO = take(on * parts * HD * sizeof(uint16_t));   // bf16 partial o
        tokPartM = take(on * parts * sizeof(float));
        tokPartL = take(on * parts * sizeof(float));
        // summary tail: one virtual key per key block
        skiP    = take(bh * NPAD * HD);
        sksb    = take(bh * NPAD * 2 * sizeof(float));
        svT     = take(bh * HD * NPAD);
        scratch = take(sol_preprocess_scratch_bytes(B, H, NPAD));
        total = o;
    }
};

void validate_token_aug(int n_tok) {
    if (n_tok < 0 || n_tok > sol::NTOK_MAX || n_tok % BLK)
        throw std::runtime_error("sol_attn: token_aug must be a multiple of 64 up to "
                                 + std::to_string(sol::NTOK_MAX) + ", got " + std::to_string(n_tok));
}

void validate_shape(int batch, int seq_len, int num_heads) {
    if (batch <= 0 || seq_len <= 0 || num_heads <= 0)
        throw std::runtime_error("sol_attn: batch, seq_len and num_heads must be positive");
    if ((seq_len + BLK - 1) / BLK > 65535)
        throw std::runtime_error("sol_attn: seq_len too long for 16-bit block ids");
    // gridDim.y for every stage.
    if ((int64_t)batch * num_heads > 65535)
        throw std::runtime_error("sol_attn: batch * num_heads exceeds the 65535 grid limit");
}

void run_route_exact(const Plan& p, char* w, void* out,
                     const void* blen, int tail,
                     int batch, int seq_len, int num_heads,
                     int sink_start, int sink_end, int sink_q_start, int sink_q_end,
                     float scale_log2, int elem, int n_tok, const float* temporal,
                     int preserve_mass, float mass_log,
                     cudaStream_t stream, const void* ord, int topk_count, int enable_prune)
{
    if (tail < 0 || tail > 2)
        throw std::runtime_error("sol_attn: tail must be 0, 1 or 2, got " + std::to_string(tail));
    if (ord && n_tok)
        throw std::runtime_error("sol_attn: a row order takes no token_aug");
    const bool summary = tail == 2;
    if (summary && !ord)
        throw std::runtime_error("sol_attn: the per-row tail (tail 2) needs a row order");
    if (summary)
        launch_sol_summary(w + p.kiP, w + p.ksb, w + p.vTi, w + p.qmean, w + p.scratch,
                           w + p.skiP, w + p.sksb, w + p.svT,
                           batch, seq_len, p.Tp, num_heads, p.NTB, p.NPAD, p.NQ, scale_log2, stream);
    const int diag_lo = ord ? 0 : -1;
    const int diag_span = ord ? 0 : 2;
    const void* thr = w + p.thr;
    if (topk_count >= 0) {
        launch_sol_route(w + p.cen8, w + p.cens, w + p.kciP, w + p.kcs, w + p.vcT, w + p.vsc,
                         thr, w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart, nullptr, nullptr,
                         blen, tail, batch, seq_len, num_heads, p.NTB, p.NPAD, p.NQ,
                         sink_start, sink_end, sink_q_start, sink_q_end, diag_lo, diag_span,
                         scale_log2, stream, 1, nullptr);
        launch_sol_topk_threshold(w + p.idx, w + p.thr, batch * num_heads, p.NTB, p.NQ,
                                  topk_count, sink_start, sink_end, stream);
    }
    launch_sol_route(w + p.cen8, w + p.cens, w + p.kciP, w + p.kcs, w + p.vcT, w + p.vsc,
                     thr, w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart,
                     n_tok ? w + p.tokRef : nullptr, (n_tok || summary) ? w + p.tokBits : nullptr,
                     blen, tail, batch, seq_len, num_heads, p.NTB, p.NPAD, p.NQ,
                     sink_start, sink_end, sink_q_start, sink_q_end, diag_lo, diag_span,
                     scale_log2, stream, 0, nullptr);
    if (n_tok)
        launch_sol_token(w + p.qmean, w + p.tokRef, w + p.tokBits,
                         w + p.gCen8, w + p.gCens, w + p.gRef, w + p.gBits,
                         w + p.kiP, w + p.ksb, w + p.vTi, w + p.tokTiles, w + p.tokTileCnt,
                         w + p.tokHist, w + p.tokIdx, w + p.tokCnt,
                         w + p.tokPartO, w + p.tokPartM, w + p.tokPartL,
                         w + p.oPart, w + p.mPart, w + p.lPart,
                         batch, p.Tp, num_heads, p.NQ, p.NTB, n_tok, tail,
                         sink_q_start, sink_q_end, scale_log2, stream);
    launch_sol_exact_temporal(w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb, w + p.vTi, w + p.vsc,
                     w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart,
                     w + p.vRow, w + p.tokIdx, w + p.tokCnt, n_tok, out,
                     batch, seq_len, p.Tp, num_heads, p.NQ, p.NTB,
                     scale_log2, elem, temporal, preserve_mass, mass_log, stream, ord, nullptr,
                     summary ? w + p.skiP : nullptr, summary ? w + p.sksb : nullptr,
                     summary ? w + p.svT : nullptr, summary ? w + p.tokBits : nullptr, p.NPAD, enable_prune);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("sol_attn: kernel launch failed: ")
                                 + cudaGetErrorString(err));
}

void launch_sol_attn_temporal(
    const void* q, const void* k, const void* v, void* out, void* workspace,
    int batch, int seq_len, int num_heads, int head_dim, int elem,
    float tau, float scale, const void* key_bias,
    const void* blen, int tail,
    int sink_start, int sink_end, int sink_q_start, int sink_q_end,
    int64_t qs_b, int64_t qs_t, int64_t qs_h,
    int64_t ks_b, int64_t ks_t, int64_t ks_h,
    int64_t vs_b, int64_t vs_t, int64_t vs_h,
    int n_tok, const float* temporal, int preserve_mass, float mass_log, cudaStream_t stream,
    const void* order, int topk_count, int enable_prune)
{
    if (head_dim != HD)
        throw std::runtime_error("sol_attn supports head_dim 128, got " + std::to_string(head_dim));
    validate_shape(batch, seq_len, num_heads);
    validate_token_aug(n_tok);

    const Plan p(batch, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    launch_sol_preprocess(q, k, v, w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb,
                          w + p.kciP, w + p.kcs, w + p.vcT, w + p.thr,
                          w + p.cen8, w + p.cens, w + p.vsc, w + p.qmean, w + p.scratch,
                          key_bias, blen, order,
                          batch, seq_len, seq_len, p.Tp, num_heads, p.NTB, p.NPAD, p.NQ,
                          qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h,
                          tau, scale_log2, elem, stream);
    launch_sol_vtranspose(v, w + p.vsc, w + p.vTi, n_tok ? w + p.vRow : nullptr, batch, seq_len, p.Tp, num_heads,
                          vs_b, vs_t, vs_h, elem, stream, order);
    run_route_exact(p, w, out, blen, tail, batch, seq_len, num_heads,
                    sink_start, sink_end, sink_q_start, sink_q_end,
                    scale_log2, elem, n_tok, temporal, preserve_mass, mass_log, stream, order, topk_count, enable_prune);
}

}  // namespace

#include "native_error.h"
CK_TEMPORAL_EXPORT int64_t ck_temporal_sol_workspace(int T,int H,int n_tok) {
    try { validate_shape(1,T,H); validate_token_aug(n_tok); return Plan(1,T,H,n_tok).total; }
    catch(const std::exception& e) { ck_temporal_set_error(e.what()); return -1; }
}
CK_TEMPORAL_EXPORT int ck_temporal_sol(const void* q,const void* k,const void* v,void* out,void* workspace,
        const float* temporal,const float* key_bias,const int64_t* m,float tau,float scale,uint64_t stream) {
    try {
        launch_sol_attn_temporal(q,k,v,out,workspace,1,m[0],m[1],128,m[2],tau,scale,key_bias,
            nullptr,1,0,m[3],m[4],m[5],
            m[7],m[8],m[9],m[10],m[11],m[12],m[13],m[14],m[15],m[6],temporal,0,0.f,(cudaStream_t)stream,
            nullptr,-1,0);
        return 0;
    } catch(const std::exception& e) {ck_temporal_set_error(e.what());return -1;}
}
// Bitmask of optional features. Binaries without this symbol have none, and read
// the pruning flag of ck_temporal_spark as preserve_mass. Bit 0: far-field pruning.
CK_TEMPORAL_EXPORT int ck_temporal_features() { return 1; }
CK_TEMPORAL_EXPORT int ck_temporal_spark(const void* q,const void* k,const void* v,const void* order,
        void* out,void* workspace,const float* temporal,const float* key_bias,const int64_t* m,
        float tau,float scale,float mass_log,uint64_t stream) {
    try {
        const int raw_flags = (int)m[18];
        const int preserve_mass = raw_flags & 1;
        const int enable_prune = ((raw_flags & 2) != 0 && key_bias == nullptr) ? 1 : 0;
        launch_sol_attn_temporal(q,k,v,out,workspace,1,m[0],m[1],128,m[2],tau,scale,key_bias,
            nullptr,(int)m[17],0,m[3],m[4],m[5],
            m[7],m[8],m[9],m[10],m[11],m[12],m[13],m[14],m[15],m[6],temporal,preserve_mass,mass_log,(cudaStream_t)stream,
            order,(int)m[16],enable_prune);
        return 0;
    } catch(const std::exception& e) {ck_temporal_set_error(e.what());return -1;}
}
