// coop_verify2.cu: verify steps (q_len 8; sliding window or full context) in one launch with a cooperative finalize, our
// own sm_90 code (the lead, Oct 30 2026). coop_verify.cu with more than one tile per CTA.
//
// Grid (C, HKV, B): CTA c of a (request, KV head) group takes tiles [c T / C, (c + 1) T / C) of the group's key range
// ([max(0, seq - W + 1), seq + 8) on sliding layers, [0, seq + 8) on full ones), 4 warps (warp w: heads 2w, 2w + 1 of
// the group, tokens 0..7). Its tiles stream through a RING-stage cp.async ring (page ids a ring ahead in registers); each
// lands, is converted to f16 rows in one pass (the new rows spliced in), and is computed with f16 mma.sync and an online
// softmax carried across the tiles. The CTA's partial goes into the workspace in an absolute exponent frame (|logit| < 64
// in log2 units by the QK norm) with vector reductions; every CTA waits at the group's arrival counter until all C have
// added (the host routes only grids that are resident at once) and finishes rows c, c + C, ... (a warp per row), zeroing
// what it read; the last one out resets the counters.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace okc_cp2 {

constexpr int D = 64;                 // head dim
constexpr int G = 8;                  // query heads per KV head
constexpr int L = 8;                  // tokens per verify block
constexpr int ROWS = G * L;           // 64 query rows per KV head: row = head_in_group * 8 + token
constexpr int TILE = 64;              // keys per tile
constexpr int KT = TILE * D;          // bytes of one FP8 K or V tile (64-byte rows)
constexpr int FH = 72;                // f16 row in halves (64 + 8 pad: conflict-free ldmatrix)
constexpr int F16T = TILE * FH * 2;   // bytes of one f16 K or V tile
constexpr int NTHREADS = 128;
constexpr int NEWK = 2, NEWV = 3;     // the warps that build the new K and V rows

#ifndef OKC_RING
#define OKC_RING 4
#endif
constexpr int RING = OKC_RING;     // FP8 ring stages
__device__ __forceinline__ void cp_async_wait_ring() { asm volatile("cp.async.wait_group %0;" ::"n"(RING - 1) : "memory"); }
struct Smem {
    alignas(128) uint8_t k8[RING][KT];    // the FP8 ring
    alignas(128) uint8_t v8[RING][KT];
    alignas(128) uint8_t k16[F16T];       // the tile being computed, f16 rows
    alignas(128) uint8_t v16[F16T];
    alignas(16) uint8_t knew[L][D];
    alignas(16) uint8_t vnew[L][D];
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void sts128(uint32_t a, uint4 v) {
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
    return v;
}
__device__ __forceinline__ void ldsm_x4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
// two floats -> two E4M3 bytes, x0 in the low byte (round to nearest, saturating)
__device__ __forceinline__ uint32_t e4m3x2(float x0, float x1) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(x1), "f"(x0));
    return r;
}
__device__ __forceinline__ uint32_t f16x2_of_e4m3x2(uint32_t two) {
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<uint16_t>(two & 0xffffu)));
    return r;
}
__device__ __forceinline__ uint4 f16x8_of_e4m3x8(uint32_t lo, uint32_t hi) {
    return make_uint4(f16x2_of_e4m3x2(lo), f16x2_of_e4m3x2(lo >> 16), f16x2_of_e4m3x2(hi), f16x2_of_e4m3x2(hi >> 16));
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float bf16f(uint32_t bits16) { return __uint_as_float(bits16 << 16); }
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// A lane's 16 dims of a 64-dim row in the f16 A-fragment order: x[i] = dim 16 (i >> 2) + 8 ((i >> 1) & 1) + 2 q + (i & 1),
// so x[2k], x[2k + 1] is the RoPE pair 8 (k >> 1) + 4 (k & 1) + q.
__device__ __forceinline__ int lane_dim(int i, int q) { return 16 * (i >> 2) + 8 * ((i >> 1) & 1) + 2 * q + (i & 1); }
// the raw bf16 pairs of a lane's 16 dims (issued early), then to floats
__device__ __forceinline__ void load16_raw(const uint16_t* __restrict__ row, int q, uint32_t* r) {
#pragma unroll
    for (int i = 0; i < 16; i += 2) r[i >> 1] = __ldg(reinterpret_cast<const uint32_t*>(row + lane_dim(i, q)));
}
__device__ __forceinline__ void unpack16(const uint32_t* r, float* x) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[2 * i] = bf16f(r[i] & 0xffffu);
        x[2 * i + 1] = bf16f(r[i] >> 16);
    }
}
__device__ __forceinline__ void rms16(float* x, float eps) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss = fmaf(x[i], x[i], ss);
    ss = quad_sum(ss);
    const float r = rsqrtf(ss * (1.0f / D) + eps);
#pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= r;
}
// interleaved RoPE: pair (2i, 2i + 1) turns by the reference's fp32 angle pos * inv_freq[i] (inv_freq by its own torch
// formula, from the host), reduced by 2 pi in three Cody-Waite parts, then the fast sin/cos on [-pi, pi]
__device__ __forceinline__ void rope16(float* x, int pos, const float* invf) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {   // x[2k], x[2k + 1]: pair 8 (k >> 1) + 4 (k & 1) + q, frequency invf[k]
        const float ang = __fmul_rn(static_cast<float>(pos), invf[k]);
        const float n = rintf(ang * 0.15915494f);
        float r = fmaf(-n, 6.28125f, ang);
        r = fmaf(-n, 1.9353071693331003e-3f, r);
        r = fmaf(-n, 1.0253131677018246e-11f, r);
        float si, co;
        __sincosf(r, &si, &co);
        const float ev = x[2 * k], od = x[2 * k + 1];
        x[2 * k] = ev * co - od * si;
        x[2 * k + 1] = ev * si + od * co;
    }
}


__device__ __forceinline__ void red_add_f32x2(float* p, float x, float y) {
    asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(x), "f"(y) : "memory");
}
__device__ __forceinline__ void red_add_f32(float* p, float x) {
    asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(x) : "memory");
}
__device__ __forceinline__ void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ int atom_add_acq_rel_gpu(int* p, int v) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ int ld_acquire_gpu(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}


__global__ void __launch_bounds__(NTHREADS)
coop_verify2_kernel(const uint16_t* __restrict__ qkv,            // [B * 8, stride] bf16 bits
                    const int64_t* __restrict__ cache_loc,        // [B * 8] flat cache rows of the new tokens
                    uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,   // [rows, HKV, 64] E4M3
                    const int32_t* __restrict__ page_table, const int32_t* __restrict__ seq_lens,
                    const float* __restrict__ k_scale_p, const float* __restrict__ v_scale_p,
                    const float* __restrict__ inv_freq,           // [32] fp32, the reference's RoPE frequencies
                    uint16_t* __restrict__ out,                   // [B * 8, HQ * 64] bf16 bits
                    float* __restrict__ ws_o,                     // [B * HKV * 64, 64] fp32, zero between calls
                    float* __restrict__ ws_l,                     // [B * HKV * 64] fp32, zero between calls
                    int* __restrict__ cnt,                        // [B * HKV, 2] arrivals, departures; zero between calls
                    int HKV, int page, int max_pages, int window, int stride, int rope,
                    float sc_log2,                                // qk_scale_factor * sm_scale * log2(e)
                    float eps) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    Smem& S = *reinterpret_cast<Smem*>(smem_raw);
    const int C = static_cast<int>(gridDim.x);
    const int c = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int grp = b * HKV + h;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    const int HQ = HKV * G, RS = HKV * D;
    const uint16_t* tok = qkv + static_cast<int64_t>(b * L + g) * stride;   // this lane's token row

    // ---- 0. seq, this CTA's tiles, the first page ids ----
    const int seq = __ldg(seq_lens + b);
    const int end = seq + L;
    const int kstart = window ? max(0, seq - window + 1) : 0;
    const int T = (end - kstart + TILE - 1) / TILE;
    const int t_lo = static_cast<int>((static_cast<int64_t>(c) * T) / C);
    const int nt = static_cast<int>((static_cast<int64_t>(c + 1) * T) / C) - t_lo;
    const int key0 = kstart + t_lo * TILE;                        // this CTA's keys: [key0, key1)
    const int key1 = min(key0 + nt * TILE, end);
    const bool has_new = nt > 0 && key1 > seq;
    const int32_t* table_b = page_table + static_cast<int64_t>(b) * max_pages;
    const int kk = tid >> 1, c0 = 2 * (tid & 1);                // copies: key tid >> 1, 16-byte chunks c0, c0 + 1
    auto page_row = [&](int i) -> int64_t {                       // the cache row of this thread's key of tile i
        const int t = key0 + i * TILE + kk;
        if (i >= nt || t >= seq) return -1;
        return (page == 1) ? static_cast<int64_t>(__ldg(table_b + t))
                           : static_cast<int64_t>(__ldg(table_b + t / page)) * page + (t % page);
    };
    auto issue = [&](int i, int64_t row) {                        // tile i into ring stage i % RING (one commit group)
        if (i < nt) {
            const uint32_t kd = smem_u32(S.k8[i % RING]) + kk * D + 16 * c0;
            const uint32_t vd = smem_u32(S.v8[i % RING]) + kk * D + 16 * c0;
            if (row >= 0) {
                const uint8_t* ks = k_cache + row * RS + h * D + 16 * c0;
                const uint8_t* vs = v_cache + row * RS + h * D + 16 * c0;
                cp_async_16(kd, ks);
                cp_async_16(kd + 16, ks + 16);
                cp_async_16(vd, vs);
                cp_async_16(vd + 16, vs + 16);
            } else {   // a new position (spliced in at the f16 pass) or past the block: zeros
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                sts128(kd, z);
                sts128(kd + 16, z);
                sts128(vd, z);
                sts128(vd + 16, z);
            }
        }
        cp_async_commit();
    };
    int64_t rowr[RING];
#pragma unroll
    for (int i = 0; i < RING; ++i) rowr[i] = page_row(i);

    // ---- then the loads that need nothing else ----
    const float k_scale = __ldg(k_scale_p), v_scale = __ldg(v_scale_p);
    uint32_t qraw[2][8];
    load16_raw(tok + (h * G + 2 * warp) * D, q, qraw[0]);
    load16_raw(tok + (h * G + 2 * warp + 1) * D, q, qraw[1]);
    uint32_t nraw[8];
    if (warp == NEWK) load16_raw(tok + (HQ + h) * D, q, nraw);
    if (warp == NEWV) load16_raw(tok + (HQ + HKV + h) * D, q, nraw);
    float invf[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) invf[k] = rope ? __ldg(inv_freq + 8 * (k >> 1) + 4 * (k & 1) + q) : 0.f;
    const int R0 = c + C * warp;                                  // the first row this warp finishes (if < 64)
    uint32_t gate0 = 0u;
    if (R0 < ROWS)
        gate0 = __ldg(reinterpret_cast<const uint32_t*>(qkv + static_cast<int64_t>(b * L + R0 % L) * stride +
                                                        (HQ + 2 * HKV) * D + (h * G + R0 / L) * D + 2 * lane));
    const float sc = sc_log2 * k_scale;

    // ---- 1. the first RING tiles into the ring; the next tile's page ids ----
#pragma unroll
    for (int i = 0; i < RING; ++i) issue(i, rowr[i]);
    int64_t rq[RING];   // page rows of tiles i + RING .. i + 2 RING - 1 (a shift register: one ring ahead of the copies)
#pragma unroll
    for (int k = 0; k < RING; ++k) rq[k] = page_row(RING + k);

    // ---- 2a. the block's new K rows (warp NEWK) and V rows (warp NEWV) of this head, quad g = token g ----
    if (has_new && (warp == NEWK || warp == NEWV)) {
        const bool isk = warp == NEWK;
        const int pos = seq + g;
        float x[16];
        unpack16(nraw, x);
        if (isk) {
            rms16(x, eps);
            if (rope) rope16(x, pos, invf);
        }
        const float is = __fdividef(1.0f, isk ? k_scale : v_scale);
        const bool own = pos >= key0 && pos < key1;               // one writer per cache row
        uint8_t* dst = (isk ? k_cache : v_cache) + __ldg(cache_loc + b * L + g) * RS + h * D;
        uint8_t* sdst = isk ? S.knew[g] : S.vnew[g];
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const int dim = lane_dim(i, q);
            const uint16_t two = static_cast<uint16_t>(e4m3x2(x[i] * is, x[i + 1] * is));
            *reinterpret_cast<uint16_t*>(sdst + dim) = two;
            if (own) *reinterpret_cast<uint16_t*>(dst + dim) = two;
        }
    }

    // ---- 2b. query rows: lane rows g (head 2 warp, token g) and g + 8 (head 2 warp + 1, token g) ----
    uint32_t qa[4][4];
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        float x[16];
        unpack16(qraw[rr], x);
        rms16(x, eps);
        if (rope) rope16(x, seq + g, invf);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            qa[s][rr] = f16x2_of_e4m3x2(e4m3x2(x[4 * s], x[4 * s + 1]));
            qa[s][2 + rr] = f16x2_of_e4m3x2(e4m3x2(x[4 * s + 2], x[4 * s + 3]));
        }
    }

    // ---- 3. the tiles: land, f16 pass (new rows spliced in), refill the ring, compute with an online softmax ----
    float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.f, 0.f};
    float acc[8][4];
#pragma unroll
    for (int jn = 0; jn < 8; ++jn) acc[jn][0] = acc[jn][1] = acc[jn][2] = acc[jn][3] = 0.f;
    const int pos_j = seq + g;
    const int lo_j = window ? pos_j - window + 1 : 0;
    const int mi = lane >> 3, r8 = lane & 7;
    const uint32_t kt = smem_u32(S.k16), vt = smem_u32(S.v16);
    for (int i = 0; i < nt; ++i) {
        cp_async_wait_ring();                                     // tile i's group (all but the RING - 1 newest) has landed
        __syncthreads();                                          // ... for every thread; the last tile's compute is done
        {
            const int t = key0 + i * TILE + kk;
            uint4 ka0, ka1, va0, va1;
            if (t >= seq && t < end) {
                const uint8_t* kn = S.knew[t - seq] + 16 * c0;
                const uint8_t* vn = S.vnew[t - seq] + 16 * c0;
                ka0 = *reinterpret_cast<const uint4*>(kn);
                ka1 = *reinterpret_cast<const uint4*>(kn + 16);
                va0 = *reinterpret_cast<const uint4*>(vn);
                va1 = *reinterpret_cast<const uint4*>(vn + 16);
            } else {
                const uint32_t ks = smem_u32(S.k8[i % RING]) + kk * D + 16 * c0, vs = smem_u32(S.v8[i % RING]) + kk * D + 16 * c0;
                ka0 = lds128(ks);
                ka1 = lds128(ks + 16);
                va0 = lds128(vs);
                va1 = lds128(vs + 16);
            }
            const uint32_t kd = kt + (kk * FH + 16 * c0) * 2;
            const uint32_t vd = vt + (kk * FH + 16 * c0) * 2;
            sts128(kd, f16x8_of_e4m3x8(ka0.x, ka0.y));
            sts128(kd + 16, f16x8_of_e4m3x8(ka0.z, ka0.w));
            sts128(kd + 32, f16x8_of_e4m3x8(ka1.x, ka1.y));
            sts128(kd + 48, f16x8_of_e4m3x8(ka1.z, ka1.w));
            sts128(vd, f16x8_of_e4m3x8(va0.x, va0.y));
            sts128(vd + 16, f16x8_of_e4m3x8(va0.z, va0.w));
            sts128(vd + 32, f16x8_of_e4m3x8(va1.x, va1.y));
            sts128(vd + 48, f16x8_of_e4m3x8(va1.z, va1.w));
        }
        __syncthreads();                                          // the f16 tile is complete; ring stage i % RING is free
        issue(i + RING, rq[0]);
#pragma unroll
        for (int k = 0; k < RING - 1; ++k) rq[k] = rq[k + 1];
        rq[RING - 1] = page_row(i + 2 * RING);

        const int tb = key0 + i * TILE;
        float s[8][4];
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            s[jn][0] = s[jn][1] = s[jn][2] = s[jn][3] = 0.f;
#pragma unroll
            for (int sp = 0; sp < 4; sp += 2) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4(kt + ((8 * jn + r8) * FH + 16 * sp + 8 * mi) * 2, b0, b1, b2, b3);
                mma_f16(s[jn], qa[sp], b0, b1);
                mma_f16(s[jn], qa[sp + 1], b2, b3);
            }
        }
        if (tb + TILE - 1 > seq || (window && tb < seq + L - window)) {   // an edge tile: causal and window masks
#pragma unroll
            for (int jn = 0; jn < 8; ++jn) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int kx = tb + 8 * jn + 2 * q + e;
                    if (kx > pos_j || kx < lo_j) { s[jn][e] = -INFINITY; s[jn][2 + e] = -INFINITY; }
                }
            }
        }
        float mt0 = -INFINITY, mt1 = -INFINITY;
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            mt0 = fmaxf(mt0, fmaxf(s[jn][0], s[jn][1]));
            mt1 = fmaxf(mt1, fmaxf(s[jn][2], s[jn][3]));
        }
        mt0 = quad_max(mt0);
        mt1 = quad_max(mt1);
        const float mn0 = fmaxf(m_run[0], mt0), mn1 = fmaxf(m_run[1], mt1);
        const float of0 = (mn0 == -INFINITY) ? 0.f : mn0 * sc, of1 = (mn1 == -INFINITY) ? 0.f : mn1 * sc;
        const float al0 = ex2(fmaf(m_run[0], sc, -of0)), al1 = ex2(fmaf(m_run[1], sc, -of1));
        m_run[0] = mn0;
        m_run[1] = mn1;
        float ps0 = 0.f, ps1 = 0.f;
        uint32_t pa[4][4];
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            const float p0 = ex2(fmaf(s[jn][0], sc, -of0)), p1 = ex2(fmaf(s[jn][1], sc, -of0));
            const float p2 = ex2(fmaf(s[jn][2], sc, -of1)), p3 = ex2(fmaf(s[jn][3], sc, -of1));
            ps0 += p0 + p1;
            ps1 += p2 + p3;
            pa[jn >> 1][(jn & 1) * 2 + 0] = pack_f16x2(p0, p1);
            pa[jn >> 1][(jn & 1) * 2 + 1] = pack_f16x2(p2, p3);
        }
        l_run[0] = fmaf(l_run[0], al0, ps0);
        l_run[1] = fmaf(l_run[1], al1, ps1);
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            acc[jn][0] *= al0; acc[jn][1] *= al0;
            acc[jn][2] *= al1; acc[jn][3] *= al1;
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
            for (int jn = 0; jn < 8; jn += 2) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(vt + ((16 * ks + 8 * (mi & 1) + r8) * FH + 8 * (jn + (mi >> 1))) * 2, b0, b1, b2, b3);
                mma_f16(acc[jn], pa[ks], b0, b1);
                mma_f16(acc[jn + 1], pa[ks], b2, b3);
            }
        }
    }
    cp_async_wait_all();                                          // the ring's trailing (empty) groups

    // ---- 4a. the partial into the workspace, absolute frame: O 2^(m sc), l 2^(m sc) ----
    if (nt > 0) {
        const float f0 = (m_run[0] == -INFINITY) ? 0.f : ex2(m_run[0] * sc);
        const float f1 = (m_run[1] == -INFINITY) ? 0.f : ex2(m_run[1] * sc);
        const float l0 = quad_sum(l_run[0]), l1 = quad_sum(l_run[1]);
        const int Ra = (2 * warp) * L + g, Rb = Ra + L;
        float* oa = ws_o + (static_cast<int64_t>(grp) * ROWS + Ra) * D + 2 * q;
        float* ob = ws_o + (static_cast<int64_t>(grp) * ROWS + Rb) * D + 2 * q;
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            red_add_f32x2(oa + 8 * jn, acc[jn][0] * f0, acc[jn][1] * f0);
            red_add_f32x2(ob + 8 * jn, acc[jn][2] * f1, acc[jn][3] * f1);
        }
        if (q == 0) {
            red_add_f32(ws_l + grp * ROWS + Ra, l0 * f0);
            red_add_f32(ws_l + grp * ROWS + Rb, l1 * f1);
        }
    }

    // ---- 4b. arrive, wait for the group's C CTAs, finish rows c, c + C, ... (a warp per row), depart ----
    fence_acq_rel_gpu();
    __syncthreads();
    int* arr = cnt + 2 * grp;
    if (tid == 0) {
        atom_add_acq_rel_gpu(arr, 1);
        while (ld_acquire_gpu(arr) < C) __nanosleep(64);
    }
    __syncthreads();
    fence_acq_rel_gpu();
    for (int R = R0, first = 1; R < ROWS; R += 4 * C, first = 0) {
        float2* srcp = reinterpret_cast<float2*>(ws_o + (static_cast<int64_t>(grp) * ROWS + R) * D + 2 * lane);
        const float2 o = __ldcg(srcp);
        const float Ls = __ldcg(ws_l + grp * ROWS + R);
        const uint32_t gt = first ? gate0
                                  : __ldg(reinterpret_cast<const uint32_t*>(qkv + static_cast<int64_t>(b * L + R % L) * stride +
                                                                            (HQ + 2 * HKV) * D + (h * G + R / L) * D + 2 * lane));
        const float inv = __fdividef(v_scale, Ls);
        const float ox = o.x * inv, oy = o.y * inv;
        const float rn = rsqrtf(warp_sum(ox * ox + oy * oy) * (1.0f / D) + eps);
        const float s0 = __fdividef(rn, 1.0f + __expf(-bf16f(gt & 0xffffu)));
        const float s1 = __fdividef(rn, 1.0f + __expf(-bf16f(gt >> 16)));
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(b * L + R % L) * (HQ * D) + (h * G + R / L) * D + 2 * lane) =
            __floats2bfloat162_rn(ox * s0, oy * s1);
        __stcg(srcp, make_float2(0.f, 0.f));
        if (lane == 0) __stcg(ws_l + grp * ROWS + R, 0.f);
    }
    __syncthreads();
    if (tid == 0 && atom_add_acq_rel_gpu(arr + 1, 1) == C - 1) {   // the last one out resets the group's counters
        arr[0] = 0;
        arr[1] = 0;
    }
}

}  // namespace okc_cp2

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

// CTAs that can be resident at once (the cooperative finalize needs the whole grid resident)
int64_t coop2_capacity() {
    int per_sm = 0, sms = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaFuncSetAttribute(okc_cp2::coop_verify2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(okc_cp2::Smem)));
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, okc_cp2::coop_verify2_kernel, okc_cp2::NTHREADS, sizeof(okc_cp2::Smem));
    return static_cast<int64_t>(per_sm) * sms;
}

// Verify steps (q_len 8, 8 query heads per KV head), sliding or full; grid (C, HKV, B) with C * HKV * B <= coop2_capacity().
void coop_verify2(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
                  torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale,
                  torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_o, torch::Tensor ws_l, torch::Tensor cnt,
                  int64_t HKV, int64_t page, int64_t window, int64_t rope, int64_t C, double sc_log2, double eps) {
    using namespace okc_cp2;
    const int B = static_cast<int>(seq_lens.size(0));
    const int max_pages = static_cast<int>(page_table.size(1));
    const int stride = static_cast<int>(qkv.size(-1));
    TORCH_CHECK(C >= 1 && C <= 4096, "coop_verify2: CTAs per group");
    TORCH_CHECK(ws_o.numel() >= static_cast<int64_t>(B) * HKV * ROWS * D && ws_l.numel() >= static_cast<int64_t>(B) * HKV * ROWS &&
                cnt.numel() >= static_cast<int64_t>(B) * HKV * 2, "coop_verify2: workspace too small");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaFuncSetAttribute(coop_verify2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Smem)));
    coop_verify2_kernel<<<dim3(static_cast<unsigned>(C), static_cast<unsigned>(HKV), static_cast<unsigned>(B)), NTHREADS, sizeof(Smem), stream>>>(
        reinterpret_cast<const uint16_t*>(qkv.data_ptr()), cache_loc.data_ptr<int64_t>(),
        reinterpret_cast<uint8_t*>(k_cache.data_ptr()), reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
        page_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
        inv_freq.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), ws_o.data_ptr<float>(), ws_l.data_ptr<float>(),
        cnt.data_ptr<int>(), static_cast<int>(HKV), static_cast<int>(page), max_pages, static_cast<int>(window), stride,
        static_cast<int>(rope), static_cast<float>(sc_log2), static_cast<float>(eps));
    const cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "coop_verify2: launch failed: ", cudaGetErrorString(err));
}
