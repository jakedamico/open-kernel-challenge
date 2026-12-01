// sliding_decode.cu: the single-launch decode step (q_len 1) for sliding-window layers, our own sm_90a code
// (PLAN.md job 3, report techniques 1 and 4). One CTA per (request, KV head) streams the whole 2,048-key
// window: no split-KV partials, no merge kernel, no new-token kernel.
//
//   grid (HKV, B), NWARPS warps (4, or 8 when few CTAs run). Warp w owns a contiguous slice of the window's keys
//   and runs an online softmax over 32-key tiles. The tiles arrive through a per-warp cp.async ring of NST
//   stages (one key's 64 FP8 bytes of K and of V per lane, 16-byte copies into 80-byte padded rows), so NST-1
//   tiles are in flight while one computes. The mma.sync m16n8k16 fragments are built straight from the FP8
//   ring: 2-byte K pairs and 1-byte V elements read from shared memory and converted with cvt.rn.f16x2.e4m3x2
//   (exact), QK^T over 16 rows (the 8 query heads of the group plus 8 zero rows), the exp2 softmax in the mma
//   C layout, then P.V. The query rows are RMS-normalized, RoPEd and pre-scaled by sm_scale * qk_scale_factor
//   * k_scale * log2(e) once, so scores come out in log2 units. Warp 0 builds the new token's K and V rows for
//   this head (RMS, RoPE, 1/scale, E4M3), stores them to the cache row cache_loc[b], and the tile holding
//   position seq takes the same FP8 bytes from shared memory (no cache round trip). At the end the warps'
//   (m, l, acc) partials merge in shared memory, then RMSnorm * sigmoid(gate) -> bf16.
//
// Matches problems/muse_attention_decode/reference.py: _rms (eps 1e-5, scaleless), interleaved RoPE with
// theta^(-2i/64) angles computed as fp32 pos * inv_freq (one rounding, like torch) and precise sincosf, keys
// dequantized as fp8 * k_scale, values as fp8 * v_scale, the window [p - 2047, p].
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace okc_sliding {

constexpr int D = 64;            // head dim
constexpr int G = 8;             // query heads per KV head
constexpr int TILE = 32;         // keys per tile per warp
constexpr int ROWB = 80;         // bytes per key row in the FP8 ring (64 + 16 pad: conflict-free 8-row fragment reads)
constexpr int TILEB = TILE * ROWB;   // bytes per K (or V) tile in the ring

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint32_t two) {   // low 16 bits: two e4m3 values
    uint32_t r;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<uint16_t>(two)));
    return r;
}
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t r;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint32_t lds_u16(uint32_t a) {
    uint16_t v;
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t lds_u8(uint32_t a) {
    uint16_t v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=h"(v) : "r"(a));
    return v;
}
// D = A (16x16 f16, row) * B (16x8 f16, col) + C, f32 accumulate.
__device__ __forceinline__ void mma_f16(float& d0, float& d1, float& d2, float& d3,
                                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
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
__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

// RMS-normalize a 64-wide row spread over a quad of lanes (16 values per lane), in place.
__device__ __forceinline__ void quad_rms(float* x, float eps) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
    ss = quad_sum(ss);
    float r = rsqrtf(ss * (1.0f / D) + eps);
#pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= r;
}
// The lane's 16 dims of a 64-wide row: value index i = 4*s + 2*h + e <-> dim 16*s + 8*h + 2*q + e.
__device__ __forceinline__ int lane_dim(int i, int q) { return 16 * (i >> 2) + 8 * ((i >> 1) & 1) + 2 * q + (i & 1); }
// Interleaved RoPE on the lane's 8 (even, odd) pairs; pair index = dim / 2.
__device__ __forceinline__ void quad_rope(float* x, int pos, float theta, int q) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int pair = 8 * s + 4 * h + q;
            float inv_freq = powf(theta, -static_cast<float>(2 * pair) / static_cast<float>(D));
            float ang = static_cast<float>(pos) * inv_freq;    // one fp32 rounding, as torch computes it
            float sn, cs;
            sincosf(ang, &sn, &cs);
            float e = x[4 * s + 2 * h], o = x[4 * s + 2 * h + 1];
            x[4 * s + 2 * h] = e * cs - o * sn;
            x[4 * s + 2 * h + 1] = e * sn + o * cs;
        }
    }
}

template <int PAGE>
__device__ __forceinline__ int64_t cache_row(const int32_t* __restrict__ table_b, int t) {
    if (PAGE == 1) return static_cast<int64_t>(table_b[t]);
    return static_cast<int64_t>(table_b[t / PAGE]) * PAGE + (t % PAGE);
}

template <int NWARPS>
struct Partials {
    __align__(16) float acc[NWARPS][G][D];
    float m[NWARPS][G];
    float l[NWARPS][G];
    __align__(16) uint8_t knew[D];
    __align__(16) uint8_t vnew[D];
};

// Shared memory: the FP8 rings first (NWARPS * NST * 2 * TILEB bytes), then Partials.
template <int PAGE, int NWARPS, int NST>
__global__ void __launch_bounds__(NWARPS * 32)
sliding_decode_kernel(const uint16_t* __restrict__ qkv,        // [B, STRIDE] bf16 bits
                      const int64_t* __restrict__ cache_loc,    // [B]
                      uint8_t* __restrict__ k_cache,            // [rows, HKV, 64] e4m3
                      uint8_t* __restrict__ v_cache,
                      const int32_t* __restrict__ page_table,   // [B, max_pages]
                      const int32_t* __restrict__ seq_lens,     // [B]
                      const float* __restrict__ k_scale_p, const float* __restrict__ v_scale_p,
                      uint16_t* __restrict__ out,               // [B, HQ*64] bf16 bits
                      int HKV, int max_pages, int window, int stride,
                      float qk_scale_times_sm_scale_log2e,      // sm_scale * qk_scale_factor * log2(e)
                      float rope_theta, float eps) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint8_t* ring = smem_raw;
    Partials<NWARPS>& sm = *reinterpret_cast<Partials<NWARPS>*>(smem_raw + NWARPS * NST * 2 * TILEB);
    const int h = blockIdx.x;            // KV head
    const int b = blockIdx.y;            // request
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q4 = lane & 3, row = lane >> 2;   // this lane's query head (row) and quad position
    const int HQ = HKV * G;
    const int RS = HKV * D;              // cache row stride in bytes (fp8)
    const int seq = seq_lens[b];
    const float k_scale = *k_scale_p, v_scale = *v_scale_p;
    const int32_t* table_b = page_table + static_cast<int64_t>(b) * max_pages;
    const uint16_t* qkv_b = qkv + static_cast<int64_t>(b) * stride;

    // ---- the window: keys [kstart, seq], the last one is the new token ----
    const int nkeys = min(seq + 1, window);
    const int kstart = seq + 1 - nkeys;
    const int per = ((nkeys + NWARPS - 1) / NWARPS + TILE - 1) / TILE * TILE;   // keys per warp, whole tiles
    const int wstart = kstart + warp * per;
    const int wend = min(wstart + per, seq + 1);
    const int ntiles = wend > wstart ? (wend - wstart + TILE - 1) / TILE : 0;

    // ---- the new token's K and V rows for this head: warp 0 builds them, stores to the cache, keeps FP8 copies ----
    if (warp == 0) {
        float kx[16], vx[16];
        const uint16_t* krow = qkv_b + (HQ + h) * D;
        const uint16_t* vrow = qkv_b + (HQ + HKV + h) * D;
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            int dim = lane_dim(i, q4);
            uint32_t tk = *reinterpret_cast<const uint32_t*>(krow + dim);
            uint32_t tv = *reinterpret_cast<const uint32_t*>(vrow + dim);
            kx[i] = bf16_to_f32(static_cast<uint16_t>(tk & 0xffffu)); kx[i + 1] = bf16_to_f32(static_cast<uint16_t>(tk >> 16));
            vx[i] = bf16_to_f32(static_cast<uint16_t>(tv & 0xffffu)); vx[i + 1] = bf16_to_f32(static_cast<uint16_t>(tv >> 16));
        }
        quad_rms(kx, eps);
        if (rope_theta > 0.f) quad_rope(kx, seq, rope_theta, q4);
        const float ik = 1.0f / k_scale, iv = 1.0f / v_scale;
        if (row == 0) {   // every quad holds the full row; quad 0 (lanes 0..3) writes it
            uint8_t* kdst = k_cache + cache_loc[b] * RS + h * D;
            uint8_t* vdst = v_cache + cache_loc[b] * RS + h * D;
#pragma unroll
            for (int i = 0; i < 16; i += 2) {
                int dim = lane_dim(i, q4);
                uint16_t kk = cvt_f32x2_to_e4m3x2(kx[i] * ik, kx[i + 1] * ik);
                uint16_t vv = cvt_f32x2_to_e4m3x2(vx[i] * iv, vx[i + 1] * iv);
                *reinterpret_cast<uint16_t*>(kdst + dim) = kk;
                *reinterpret_cast<uint16_t*>(vdst + dim) = vv;
                *reinterpret_cast<uint16_t*>(sm.knew + dim) = kk;
                *reinterpret_cast<uint16_t*>(sm.vnew + dim) = vv;
            }
        }
    }

    // ---- start the ring: tiles 0 .. NST-2 of this warp in flight ----
    uint8_t* wring = ring + warp * (NST * 2 * TILEB);
    const uint8_t* kbase = k_cache + h * D;
    const uint8_t* vbase = v_cache + h * D;
    auto issue = [&](int tile) {
        const int t = wstart + tile * TILE + lane;
        const int slot = tile % NST;
        const uint32_t kdst = smem_u32(wring + slot * 2 * TILEB + lane * ROWB);
        const uint32_t vdst = kdst + TILEB;
        if (t < wend && t != seq) {
            const int64_t r = cache_row<PAGE>(table_b, t);
            const uint8_t* kp = kbase + r * RS;
            const uint8_t* vp = vbase + r * RS;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                cp_async_16(kdst + 16 * c, kp + 16 * c);
                cp_async_16(vdst + 16 * c, vp + 16 * c);
            }
        } else {
            // Keys past the warp's range (and the new token's slot, spliced later) get zero rows: the masked
            // probabilities are 0, and 0 * NaN from stale shared memory would poison P.V.
            uint8_t* kz = wring + slot * 2 * TILEB + lane * ROWB;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                *reinterpret_cast<uint4*>(kz + 16 * c) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(kz + TILEB + 16 * c) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();   // an empty group keeps the wait_group arithmetic uniform
    };
#pragma unroll
    for (int p = 0; p < NST - 1; ++p) issue(p);

    // ---- queries: 8 heads of this group, RMS, RoPE, scale, as f16 A fragments (rows 8..15 are zero) ----
    uint32_t qa[4][2];   // per k-step s: a0 (dims 16s + 2q + {0,1}), a2 (dims 16s + 8 + 2q + {0,1}); a1 = a3 = 0
    {
        float x[16];
        const uint16_t* qrow = qkv_b + (h * G + row) * D;
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            int dim = lane_dim(i, q4);
            uint32_t two = *reinterpret_cast<const uint32_t*>(qrow + dim);
            x[i] = bf16_to_f32(static_cast<uint16_t>(two & 0xffffu));
            x[i + 1] = bf16_to_f32(static_cast<uint16_t>(two >> 16));
        }
        quad_rms(x, eps);
        if (rope_theta > 0.f) quad_rope(x, seq, rope_theta, q4);
        const float sc = qk_scale_times_sm_scale_log2e * k_scale;
#pragma unroll
        for (int i = 0; i < 16; ++i) x[i] *= sc;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            qa[s][0] = pack_f16x2(x[4 * s + 0], x[4 * s + 1]);
            qa[s][1] = pack_f16x2(x[4 * s + 2], x[4 * s + 3]);
        }
    }
    __syncthreads();   // sm.knew / sm.vnew are complete before any tile that holds position seq is used

    // ---- the online softmax over this warp's tiles ----
    float m_i = -INFINITY, l_i = 0.f;
    float acc[8][2];     // P.V C fragments: n-tile j (dims 8j + 2q + {0,1}) for row `row`; rows 8..15 dropped
#pragma unroll
    for (int j = 0; j < 8; ++j) { acc[j][0] = 0.f; acc[j][1] = 0.f; }

    for (int tile = 0; tile < ntiles; ++tile) {
        issue(tile + NST - 1);          // keep NST-1 tiles in flight (an empty group past the end)
        cp_async_wait<NST - 1>();       // this warp's tile `tile` has landed
        const int slot = tile % NST;
        const int t0 = wstart + tile * TILE;
        uint8_t* ktile = wring + slot * 2 * TILEB;
        uint8_t* vtile = ktile + TILEB;
        // the new token's row comes from shared memory, not from the cache
        if (t0 <= seq && seq < t0 + TILE && lane == seq - t0) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                *reinterpret_cast<uint4*>(ktile + lane * ROWB + 16 * c) = *reinterpret_cast<const uint4*>(sm.knew + 16 * c);
                *reinterpret_cast<uint4*>(vtile + lane * ROWB + 16 * c) = *reinterpret_cast<const uint4*>(sm.vnew + 16 * c);
            }
        }
        __syncwarp();   // every lane's copies (and the splice) are visible to the whole warp
        const uint32_t kt = smem_u32(ktile), vt = smem_u32(vtile);

        // -- QK^T: 4 n-tiles (8 keys each) x 4 k-steps (16 dims each); B fragments straight from the FP8 ring --
        float s[4][2];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            const uint32_t krow_a = kt + (8 * j + row) * ROWB + 2 * q4;    // key 8j + lane/4, dims 2q + ...
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t b0 = cvt_e4m3x2_to_f16x2(lds_u16(krow_a + 16 * ks));
                const uint32_t b1 = cvt_e4m3x2_to_f16x2(lds_u16(krow_a + 16 * ks + 8));
                mma_f16(d0, d1, d2, d3, qa[ks][0], 0u, qa[ks][1], 0u, b0, b1);
            }
            s[j][0] = d0; s[j][1] = d1;   // row `row`, keys 8j + 2q + {0,1}; d2, d3 are the zero rows
        }
        // -- mask keys past the warp's end --
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                if (t0 + 8 * j + 2 * q4 + e >= wend) s[j][e] = -INFINITY;
            }
        }
        // -- online softmax (scores already in log2 units) --
        float mt = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) mt = fmaxf(mt, fmaxf(s[j][0], s[j][1]));
        mt = quad_max(mt);
        const float m_new = fmaxf(m_i, mt);
        const float alpha = exp2f(m_i - m_new);     // m_i = -inf on the first tile -> 0
        float psum = 0.f;
        uint32_t pa[2][2];                            // P as A fragments for the 2 k-steps of 16 keys
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float p0 = exp2f(s[j][0] - m_new), p1 = exp2f(s[j][1] - m_new);
            psum += p0 + p1;
            pa[j >> 1][j & 1] = pack_f16x2(p0, p1);
        }
        psum = quad_sum(psum);
        l_i = l_i * alpha + psum;
        m_i = m_new;
#pragma unroll
        for (int j = 0; j < 8; ++j) { acc[j][0] *= alpha; acc[j][1] *= alpha; }

        // -- P.V: 8 n-tiles (8 dims each) x 2 k-steps (16 keys each); B[k = key][n = dim] from the FP8 ring --
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            // this lane's keys: 16ks + 2q, +1 (b0) and 16ks + 2q + 8, +9 (b1); its dim: 8j + lane/4
            const uint32_t vrow0 = vt + (16 * ks + 2 * q4) * ROWB + row;
            const uint32_t vrow1 = vrow0 + ROWB;
            const uint32_t vrow2 = vrow0 + 8 * ROWB;
            const uint32_t vrow3 = vrow2 + ROWB;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t b0 = cvt_e4m3x2_to_f16x2(lds_u8(vrow0 + 8 * j) | (lds_u8(vrow1 + 8 * j) << 8));
                const uint32_t b1 = cvt_e4m3x2_to_f16x2(lds_u8(vrow2 + 8 * j) | (lds_u8(vrow3 + 8 * j) << 8));
                float d0 = acc[j][0], d1 = acc[j][1], d2 = 0.f, d3 = 0.f;
                mma_f16(d0, d1, d2, d3, pa[ks][0], 0u, pa[ks][1], 0u, b0, b1);
                acc[j][0] = d0; acc[j][1] = d1;
            }
        }
        __syncwarp();   // all lanes are done with this slot before a later issue() refills it
    }
    cp_async_wait<0>();

    // ---- merge the warps' partials in shared memory ----
    if (q4 == 0) { sm.m[warp][row] = m_i; sm.l[warp][row] = l_i; }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sm.acc[warp][row][8 * j + 2 * q4] = acc[j][0];
        sm.acc[warp][row][8 * j + 2 * q4 + 1] = acc[j][1];
    }
    __syncthreads();
    if (tid < 128) {
        // thread tid: row tid / 16, dims 4 * (tid % 16) .. +3
        const int r = tid >> 4, d0 = 4 * (tid & 15);
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) M = fmaxf(M, sm.m[w][r]);
        float L = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            const float f = exp2f(sm.m[w][r] - M);   // 0 for an empty warp (m = -inf)
            L += sm.l[w][r] * f;
#pragma unroll
            for (int e = 0; e < 4; ++e) o[e] += sm.acc[w][r][d0 + e] * f;
        }
        const float inv = v_scale / L;
#pragma unroll
        for (int e = 0; e < 4; ++e) o[e] *= inv;
        // RMSnorm over the row's 64 dims (16 threads) times sigmoid(gate)
        float ss = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.0f / D) + eps);
        const int hq = h * G + r;
        const uint16_t* grow = qkv_b + (HQ + 2 * HKV) * D + hq * D + d0;
        uint2 g2 = *reinterpret_cast<const uint2*>(grow);
        const float gv[4] = {bf16_to_f32(static_cast<uint16_t>(g2.x & 0xffffu)), bf16_to_f32(static_cast<uint16_t>(g2.x >> 16)),
                             bf16_to_f32(static_cast<uint16_t>(g2.y & 0xffffu)), bf16_to_f32(static_cast<uint16_t>(g2.y >> 16))};
        uint16_t ob[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float y = o[e] * rn * (1.0f / (1.0f + expf(-gv[e])));
            __nv_bfloat16 yb = __float2bfloat16(y);
            ob[e] = *reinterpret_cast<uint16_t*>(&yb);
        }
        uint2 packed;
        packed.x = static_cast<uint32_t>(ob[0]) | (static_cast<uint32_t>(ob[1]) << 16);
        packed.y = static_cast<uint32_t>(ob[2]) | (static_cast<uint32_t>(ob[3]) << 16);
        *reinterpret_cast<uint2*>(out + static_cast<int64_t>(b) * (HQ * D) + hq * D + d0) = packed;
    }
}

template <int NWARPS, int NST>
constexpr size_t smem_bytes() { return static_cast<size_t>(NWARPS) * NST * 2 * TILEB + sizeof(Partials<NWARPS>); }


// ============================================================================================================
// The verify step (q_len 8) on sliding layers: one CTA per (request, KV head), 4 warps, each owning 16 rows =
// 2 query heads x 8 tokens over every key of the union window [seq - 2047, seq + 7]. The CTA stages 64-key
// tiles through a shared cp.async ring, converts each tile once to padded f16 K and V tiles (double-buffered),
// and the warps read mma fragments with ldmatrix (K) and ldmatrix.trans (V). Rows mask keys per token
// (causal: t <= seq + j; window: t > seq + j - 2048). Warp 0 builds the 8 new K/V rows (one per quad), stores
// them to the cache and keeps FP8 copies that the conversion step takes instead of the cache bytes.
// ============================================================================================================
constexpr int VL = 8;                 // tokens per request in a verify step
constexpr int VTILE = 64;             // keys per CTA tile
constexpr int VTILEB = VTILE * ROWB;  // bytes per K (or V) FP8 tile in the ring
constexpr int FROW = 72;              // f16 elements per converted row (64 + 8 pad: 144 B, ldmatrix conflict-free)
constexpr int VTHREADS = 128;

__device__ __forceinline__ void ldsm_x4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void sts_u128(uint32_t a, uint4 v) {
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 lds_u128(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
// 16 FP8 bytes (one uint4) -> 16 f16 (two uint4 of f16x2 pairs).
__device__ __forceinline__ void cvt16_e4m3_to_f16(uint4 in, uint4& lo, uint4& hi) {
    lo.x = cvt_e4m3x2_to_f16x2(in.x);         lo.y = cvt_e4m3x2_to_f16x2(in.x >> 16);
    lo.z = cvt_e4m3x2_to_f16x2(in.y);         lo.w = cvt_e4m3x2_to_f16x2(in.y >> 16);
    hi.x = cvt_e4m3x2_to_f16x2(in.z);         hi.y = cvt_e4m3x2_to_f16x2(in.z >> 16);
    hi.z = cvt_e4m3x2_to_f16x2(in.w);         hi.w = cvt_e4m3x2_to_f16x2(in.w >> 16);
}

struct VerifySmem {
    __align__(16) uint16_t k16[2][VTILE * FROW];
    __align__(16) uint16_t v16[2][VTILE * FROW];
    __align__(16) uint8_t knew[VL][D];
    __align__(16) uint8_t vnew[VL][D];
};

// Shared memory: the FP8 ring (NST * 2 * VTILEB) then VerifySmem.
template <int PAGE, int NST>
__global__ void __launch_bounds__(VTHREADS)
sliding_verify_kernel(const uint16_t* __restrict__ qkv,        // [B*8, STRIDE] bf16 bits
                      const int64_t* __restrict__ cache_loc,    // [B*8]
                      uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
                      const int32_t* __restrict__ page_table, const int32_t* __restrict__ seq_lens,
                      const float* __restrict__ k_scale_p, const float* __restrict__ v_scale_p,
                      uint16_t* __restrict__ out,               // [B*8, HQ*64] bf16 bits
                      int HKV, int max_pages, int window, int stride,
                      float qk_scale_times_sm_scale_log2e, float rope_theta, float eps) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint8_t* ring = smem_raw;
    VerifySmem& sm = *reinterpret_cast<VerifySmem*>(smem_raw + NST * 2 * VTILEB);
    const int h = blockIdx.x, b = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q4 = lane & 3, j = lane >> 2;          // this lane's token (both of its rows) and quad position
    const int HQ = HKV * G, RS = HKV * D;
    const int seq = seq_lens[b];
    const float k_scale = *k_scale_p, v_scale = *v_scale_p;
    const int32_t* table_b = page_table + static_cast<int64_t>(b) * max_pages;
    const uint16_t* qkv_j = qkv + static_cast<int64_t>(b * VL + j) * stride;   // this lane's token row

    // ---- the union window [kstart, seq + 7] ----
    const int end = seq + VL;
    const int kstart = max(0, seq + VL - 1 - (window - 1));
    const int ntiles = (end - kstart + VTILE - 1) / VTILE;

    // ---- the 8 new K/V rows: warp 0, quad j builds token j's row for this head ----
    if (warp == 0) {
        float kx[16], vx[16];
        const uint16_t* krow = qkv_j + (HQ + h) * D;
        const uint16_t* vrow = qkv_j + (HQ + HKV + h) * D;
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            int dim = lane_dim(i, q4);
            uint32_t tk = *reinterpret_cast<const uint32_t*>(krow + dim);
            uint32_t tv = *reinterpret_cast<const uint32_t*>(vrow + dim);
            kx[i] = bf16_to_f32(static_cast<uint16_t>(tk & 0xffffu)); kx[i + 1] = bf16_to_f32(static_cast<uint16_t>(tk >> 16));
            vx[i] = bf16_to_f32(static_cast<uint16_t>(tv & 0xffffu)); vx[i + 1] = bf16_to_f32(static_cast<uint16_t>(tv >> 16));
        }
        quad_rms(kx, eps);
        if (rope_theta > 0.f) quad_rope(kx, seq + j, rope_theta, q4);
        const float ik = 1.0f / k_scale, iv = 1.0f / v_scale;
        uint8_t* kdst = k_cache + cache_loc[b * VL + j] * RS + h * D;
        uint8_t* vdst = v_cache + cache_loc[b * VL + j] * RS + h * D;
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            int dim = lane_dim(i, q4);
            uint16_t kk = cvt_f32x2_to_e4m3x2(kx[i] * ik, kx[i + 1] * ik);
            uint16_t vv = cvt_f32x2_to_e4m3x2(vx[i] * iv, vx[i + 1] * iv);
            *reinterpret_cast<uint16_t*>(kdst + dim) = kk;
            *reinterpret_cast<uint16_t*>(vdst + dim) = vv;
            *reinterpret_cast<uint16_t*>(sm.knew[j] + dim) = kk;
            *reinterpret_cast<uint16_t*>(sm.vnew[j] + dim) = vv;
        }
    }

    // ---- the ring: thread tid copies key (tid >> 1), chunks 2*(tid & 1), +1 of K and V ----
    const int my_key = tid >> 1, my_c0 = 2 * (tid & 1);
    const uint8_t* kbase = k_cache + h * D;
    const uint8_t* vbase = v_cache + h * D;
    auto issue = [&](int tile) {
        const int t = kstart + tile * VTILE + my_key;
        const int slot = tile % NST;
        uint8_t* kdst8 = ring + slot * 2 * VTILEB + my_key * ROWB + 16 * my_c0;
        if (t < seq) {   // cached keys; new tokens (t >= seq) are taken from sm.knew at conversion time
            const int64_t r = cache_row<PAGE>(table_b, t);
            const uint8_t* kp = kbase + r * RS + 16 * my_c0;
            const uint8_t* vp = vbase + r * RS + 16 * my_c0;
            const uint32_t kd = smem_u32(kdst8);
            cp_async_16(kd, kp);           cp_async_16(kd + 16, kp + 16);
            cp_async_16(kd + VTILEB, vp);  cp_async_16(kd + VTILEB + 16, vp + 16);
        }
        cp_async_commit();
    };
#pragma unroll
    for (int p = 0; p < NST - 1; ++p) issue(p);

    // ---- queries: rows r0 = head 2w (token j), r1 = head 2w + 1 (token j); A fragments ----
    uint32_t qa[4][4];
    {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            float x[16];
            const int head = h * G + 2 * warp + rr;    // this CTA's KV head owns query heads h*G .. h*G + 7
            const uint16_t* qrow = qkv_j + head * D;
#pragma unroll
            for (int i = 0; i < 16; i += 2) {
                int dim = lane_dim(i, q4);
                uint32_t two = *reinterpret_cast<const uint32_t*>(qrow + dim);
                x[i] = bf16_to_f32(static_cast<uint16_t>(two & 0xffffu));
                x[i + 1] = bf16_to_f32(static_cast<uint16_t>(two >> 16));
            }
            quad_rms(x, eps);
            if (rope_theta > 0.f) quad_rope(x, seq + j, rope_theta, q4);
            const float sc = qk_scale_times_sm_scale_log2e * k_scale;
#pragma unroll
            for (int i = 0; i < 16; ++i) x[i] *= sc;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                qa[s][rr] = pack_f16x2(x[4 * s + 0], x[4 * s + 1]);        // a0 (rr = 0) / a1 (rr = 1): dims 16s + 2q
                qa[s][2 + rr] = pack_f16x2(x[4 * s + 2], x[4 * s + 3]);    // a2 / a3: dims 16s + 8 + 2q
            }
        }
    }

    float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
    float acc[8][4];
#pragma unroll
    for (int jn = 0; jn < 8; ++jn) { acc[jn][0] = acc[jn][1] = acc[jn][2] = acc[jn][3] = 0.f; }
    const int pos_j = seq + j;
    const int lo_j = pos_j - (window - 1);     // the oldest visible key for this lane's token

    for (int tile = 0; tile < ntiles; ++tile) {
        issue(tile + NST - 1);
        cp_async_wait<NST - 1>();
        __syncthreads();                       // the whole tile has landed, every warp is done with the f16 buffers of tile - 2
        const int slot = tile % NST, buf = tile & 1;
        const int t0 = kstart + tile * VTILE;
        // -- convert this thread's key (32 FP8 bytes of K and of V) into the f16 tiles; new tokens from sm.knew/vnew --
        {
            const int t = t0 + my_key;
            uint4 kraw[2], vraw[2];
            if (t >= end) {
                kraw[0] = kraw[1] = vraw[0] = vraw[1] = make_uint4(0u, 0u, 0u, 0u);
            } else if (t >= seq) {
                const int nj = t - seq;
                kraw[0] = *reinterpret_cast<const uint4*>(sm.knew[nj] + 16 * my_c0);
                kraw[1] = *reinterpret_cast<const uint4*>(sm.knew[nj] + 16 * my_c0 + 16);
                vraw[0] = *reinterpret_cast<const uint4*>(sm.vnew[nj] + 16 * my_c0);
                vraw[1] = *reinterpret_cast<const uint4*>(sm.vnew[nj] + 16 * my_c0 + 16);
            } else {
                const uint32_t ksrc = smem_u32(ring + slot * 2 * VTILEB + my_key * ROWB + 16 * my_c0);
                kraw[0] = lds_u128(ksrc);          kraw[1] = lds_u128(ksrc + 16);
                vraw[0] = lds_u128(ksrc + VTILEB); vraw[1] = lds_u128(ksrc + VTILEB + 16);
            }
            const uint32_t k16a = smem_u32(&sm.k16[buf][my_key * FROW + 16 * my_c0]);
            const uint32_t v16a = smem_u32(&sm.v16[buf][my_key * FROW + 16 * my_c0]);
            uint4 lo, hi;
            cvt16_e4m3_to_f16(kraw[0], lo, hi); sts_u128(k16a, lo);      sts_u128(k16a + 16, hi);
            cvt16_e4m3_to_f16(kraw[1], lo, hi); sts_u128(k16a + 32, lo); sts_u128(k16a + 48, hi);
            cvt16_e4m3_to_f16(vraw[0], lo, hi); sts_u128(v16a, lo);      sts_u128(v16a + 16, hi);
            cvt16_e4m3_to_f16(vraw[1], lo, hi); sts_u128(v16a + 32, lo); sts_u128(v16a + 48, hi);
        }
        __syncthreads();
        const uint32_t k16t = smem_u32(sm.k16[buf]), v16t = smem_u32(sm.v16[buf]);

        // -- QK^T: 8 n-tiles (8 keys) x 4 k-steps (16 dims), K fragments by ldmatrix.x4 (two k-steps per load) --
        float s[8][4];
        const int mat = lane >> 3, r8 = lane & 7;
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
            for (int ks = 0; ks < 4; ks += 2) {
                const uint32_t addr = k16t + ((8 * jn + r8) * FROW + 16 * ks + 8 * mat) * 2;
                uint32_t b0, b1, b2, b3;
                ldsm_x4(addr, b0, b1, b2, b3);
                mma_f16(d0, d1, d2, d3, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
                mma_f16(d0, d1, d2, d3, qa[ks + 1][0], qa[ks + 1][1], qa[ks + 1][2], qa[ks + 1][3], b2, b3);
            }
            s[jn][0] = d0; s[jn][1] = d1; s[jn][2] = d2; s[jn][3] = d3;
        }
        // -- masks: both rows share token j; key t visible iff lo_j <= t <= pos_j --
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int t = t0 + 8 * jn + 2 * q4 + e;
                if (t > pos_j || t < lo_j) { s[jn][e] = -INFINITY; s[jn][2 + e] = -INFINITY; }
            }
        }
        // -- online softmax for the two rows --
        float mt0 = -INFINITY, mt1 = -INFINITY;
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            mt0 = fmaxf(mt0, fmaxf(s[jn][0], s[jn][1]));
            mt1 = fmaxf(mt1, fmaxf(s[jn][2], s[jn][3]));
        }
        mt0 = quad_max(mt0); mt1 = quad_max(mt1);
        const float mn0 = fmaxf(m_r[0], mt0), mn1 = fmaxf(m_r[1], mt1);
        // a tile may hold no visible key for a token (the causal edge): keep the running max finite
        const float ms0 = (mn0 == -INFINITY) ? 0.f : mn0, ms1 = (mn1 == -INFINITY) ? 0.f : mn1;
        const float al0 = exp2f(m_r[0] - ms0), al1 = exp2f(m_r[1] - ms1);
        float ps0 = 0.f, ps1 = 0.f;
        uint32_t pa[4][4];
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            const float p0 = exp2f(s[jn][0] - ms0), p1 = exp2f(s[jn][1] - ms0);
            const float p2 = exp2f(s[jn][2] - ms1), p3 = exp2f(s[jn][3] - ms1);
            ps0 += p0 + p1; ps1 += p2 + p3;
            pa[jn >> 1][(jn & 1) * 2 + 0] = pack_f16x2(p0, p1);   // a0 (jn even) / a2 (jn odd): row r0
            pa[jn >> 1][(jn & 1) * 2 + 1] = pack_f16x2(p2, p3);   // a1 / a3: row r1
        }
        ps0 = quad_sum(ps0); ps1 = quad_sum(ps1);
        l_r[0] = l_r[0] * al0 + ps0; l_r[1] = l_r[1] * al1 + ps1;
        m_r[0] = mn0; m_r[1] = mn1;   // stays -inf until a visible key arrives
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) { acc[jn][0] *= al0; acc[jn][1] *= al0; acc[jn][2] *= al1; acc[jn][3] *= al1; }

        // -- P.V: 8 n-tiles (dims) x 4 k-steps (16 keys), V fragments by ldmatrix.x4.trans (two n-tiles per load) --
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
            for (int jn = 0; jn < 8; jn += 2) {
                const int key_r = 16 * ks + 8 * (mat & 1) + r8;
                const int dim0 = 8 * (jn + (mat >> 1));
                const uint32_t addr = v16t + (key_r * FROW + dim0) * 2;
                uint32_t b0, b1, b2, b3;
                ldsm_x4_trans(addr, b0, b1, b2, b3);
                mma_f16(acc[jn][0], acc[jn][1], acc[jn][2], acc[jn][3], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
                mma_f16(acc[jn + 1][0], acc[jn + 1][1], acc[jn + 1][2], acc[jn + 1][3], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b2, b3);
            }
        }
    }
    cp_async_wait<0>();

    // ---- epilogue per warp: each lane finishes its two rows (16 dims each) ----
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int head = h * G + 2 * warp + rr;
        const float inv = v_scale / l_r[rr];
        float o[16];
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) { o[2 * jn] = acc[jn][2 * rr] * inv; o[2 * jn + 1] = acc[jn][2 * rr + 1] * inv; }
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) ss += o[i] * o[i];
        ss = quad_sum(ss);
        const float rn = rsqrtf(ss * (1.0f / D) + eps);
        const uint16_t* grow = qkv_j + (HQ + 2 * HKV) * D + head * D;
        uint16_t* orow = out + static_cast<int64_t>(b * VL + j) * (HQ * D) + head * D;
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            const int dim = 8 * jn + 2 * q4;    // acc n-tile jn, columns 2q, 2q + 1
            const uint32_t g2 = *reinterpret_cast<const uint32_t*>(grow + dim);
            const float g0 = bf16_to_f32(static_cast<uint16_t>(g2 & 0xffffu)), g1 = bf16_to_f32(static_cast<uint16_t>(g2 >> 16));
            const float y0 = o[2 * jn] * rn * (1.0f / (1.0f + expf(-g0)));
            const float y1 = o[2 * jn + 1] * rn * (1.0f / (1.0f + expf(-g1)));
            __nv_bfloat16 b0 = __float2bfloat16(y0), b1 = __float2bfloat16(y1);
            const uint32_t packed = static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&b0)) | (static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&b1)) << 16);
            *reinterpret_cast<uint32_t*>(orow + dim) = packed;
        }
    }
}

template <int NST>
constexpr size_t verify_smem_bytes() { return static_cast<size_t>(NST) * 2 * VTILEB + sizeof(VerifySmem); }

}  // namespace okc_sliding

// ---- host side: launched from Python through load_inline; no syncs, graph-capturable ----
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

// nwarps: 4 or 8 (8 when few CTAs run: batch 1); stages: 2 or 4 (4 needs about 165 KB of shared memory with 8 warps).
void sliding_decode(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
                    torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale,
                    torch::Tensor out, int64_t HKV, int64_t page, int64_t window, double qk_scale_sm_log2e,
                    double rope_theta, double eps, int64_t nwarps, int64_t stages) {
    using namespace okc_sliding;
    const int B = static_cast<int>(seq_lens.size(0));
    const int max_pages = static_cast<int>(page_table.size(1));
    const int stride = static_cast<int>(qkv.size(-1));
    dim3 grid(static_cast<unsigned>(HKV), static_cast<unsigned>(B));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto kern, int threads, size_t smem) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        kern<<<grid, threads, smem, stream>>>(
            reinterpret_cast<const uint16_t*>(qkv.data_ptr()), cache_loc.data_ptr<int64_t>(),
            reinterpret_cast<uint8_t*>(k_cache.data_ptr()), reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
            page_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(out.data_ptr()), static_cast<int>(HKV), max_pages, static_cast<int>(window), stride,
            static_cast<float>(qk_scale_sm_log2e), static_cast<float>(rope_theta), static_cast<float>(eps));
    };
#define OKC_LAUNCH(P, W, S) launch(sliding_decode_kernel<P, W, S>, W * 32, smem_bytes<W, S>())
    if (page == 1) {
        if (nwarps == 8) { if (stages == 4) OKC_LAUNCH(1, 8, 4); else OKC_LAUNCH(1, 8, 2); }
        else             { if (stages == 4) OKC_LAUNCH(1, 4, 4); else OKC_LAUNCH(1, 4, 2); }
    } else if (page == 64) {
        if (nwarps == 8) { if (stages == 4) OKC_LAUNCH(64, 8, 4); else OKC_LAUNCH(64, 8, 2); }
        else             { if (stages == 4) OKC_LAUNCH(64, 4, 4); else OKC_LAUNCH(64, 4, 2); }
    } else {
        TORCH_CHECK(false, "sliding_decode: unsupported page size");
    }
#undef OKC_LAUNCH
}

void sliding_verify(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
                    torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale,
                    torch::Tensor out, int64_t HKV, int64_t page, int64_t window, double qk_scale_sm_log2e,
                    double rope_theta, double eps, int64_t stages) {
    using namespace okc_sliding;
    const int B = static_cast<int>(seq_lens.size(0));
    const int max_pages = static_cast<int>(page_table.size(1));
    const int stride = static_cast<int>(qkv.size(-1));
    dim3 grid(static_cast<unsigned>(HKV), static_cast<unsigned>(B));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto kern, size_t smem) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        kern<<<grid, VTHREADS, smem, stream>>>(
            reinterpret_cast<const uint16_t*>(qkv.data_ptr()), cache_loc.data_ptr<int64_t>(),
            reinterpret_cast<uint8_t*>(k_cache.data_ptr()), reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
            page_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(out.data_ptr()), static_cast<int>(HKV), max_pages, static_cast<int>(window), stride,
            static_cast<float>(qk_scale_sm_log2e), static_cast<float>(rope_theta), static_cast<float>(eps));
    };
    if (page == 1) { if (stages == 4) launch(sliding_verify_kernel<1, 4>, verify_smem_bytes<4>()); else launch(sliding_verify_kernel<1, 2>, verify_smem_bytes<2>()); }
    else if (page == 64) { if (stages == 4) launch(sliding_verify_kernel<64, 4>, verify_smem_bytes<4>()); else launch(sliding_verify_kernel<64, 2>, verify_smem_bytes<2>()); }
    else TORCH_CHECK(false, "sliding_verify: unsupported page size");
}
