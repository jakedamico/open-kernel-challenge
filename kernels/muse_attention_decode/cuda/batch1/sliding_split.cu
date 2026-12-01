// sliding_split.cu (v063): the single-launch split-KV decode step (q_len 1) for sliding-window layers, our own
// sm_90a code (PLAN.md job 3; report techniques 1 and 4).
//
//   grid (HKV, B, nsplit), NWARPS warps per CTA, ONE 32-key tile per warp. Each lane loads its key's 64 FP8 bytes of
//   K and V straight to registers; K is kept FP8 in an 80-byte padded shared row (QK^T fragments: 2-byte loads and
//   cvt.rn.f16x2.e4m3x2), V is converted to f16 into a 144-byte padded row and read with ldmatrix.trans (P.V
//   fragments), because the H100 profile of the all-FP8 version was MIO-throttled by 64 one-byte loads per tile per
//   lane. QK^T runs on mma.sync m16n8k16 over 16 rows (the 8 query heads plus 8 zero rows), the exp2 softmax in the
//   mma C layout, then P.V. The warps' (m, l, acc) partials merge in shared memory (the merge buffer aliases the tile
//   buffers after a barrier); the CTA adds acc * 2^M and l * 2^M into an fp32 workspace for its (request, KV head)
//   group with v4 reds, takes an acq_rel ticket, and the last-arriving CTA normalizes, applies RMSnorm * sigmoid(gate),
//   stores bf16 and clears the workspace and the counter (reads, barrier, zeroes). The CTA whose range holds position
//   seq builds the new token's K and V rows (RMS, RoPE, 1/scale, E4M3), stores them to the cache row cache_loc[b]
//   and splices the same bytes into its tile. RoPE angles come from lo/hi cos-sin tables (pos = hi * 4096 + lo,
//   cos(a + b) = cos a cos b - sin a sin b): 4 independent L2 loads per pair instead of a precise sincosf.
//   The merge primitives are in cuda/common/okc_hopper.cuh's forms (that header is sm_90a-only and pulls CUTLASS;
//   batch1 stays sm_90-portable so the 5070 can gate it).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace okc_split {

constexpr int D = 64;
constexpr int G = 8;
constexpr int TILE = 32;
constexpr int KROWB = 80;              // FP8 K row in shared memory: 64 + 16 pad
constexpr int VROW = 72;               // f16 V row: 64 + 8 pad halves (144 B: 16-aligned, ldmatrix conflict-free)
constexpr int KTILEB = TILE * KROWB;   // 2560
constexpr int VTILEB = TILE * VROW * 2;   // 4608
constexpr int WARP_SMEM = KTILEB + VTILEB;   // 7168 per warp
constexpr int GROUP_O = G * D;
constexpr int ROPE_LO_BITS = 12, ROPE_LO = 1 << ROPE_LO_BITS, ROPE_HI = 256;   // positions below 2^20
constexpr int ROPE_PAIRS = D / 2;
// rope table layout (floats): cos_lo[LO][32], sin_lo[LO][32], cos_hi[HI][32], sin_hi[HI][32]
constexpr int ROPE_OFF_SIN_LO = ROPE_LO * ROPE_PAIRS;
constexpr int ROPE_OFF_COS_HI = 2 * ROPE_LO * ROPE_PAIRS;
constexpr int ROPE_OFF_SIN_HI = 2 * ROPE_LO * ROPE_PAIRS + ROPE_HI * ROPE_PAIRS;

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint32_t two) {
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<uint16_t>(two)));
    return r;
}
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint32_t lds_u16(uint32_t a) {
    uint16_t v;
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ void sts_u128(uint32_t a, uint4 v) {
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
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
__device__ __forceinline__ void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ int atom_add_acq_rel_gpu(int* p, int v) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ void red_add_f32x4(float* p, float a, float b, float c, float d) {
    atomicAdd(reinterpret_cast<float4*>(p), make_float4(a, b, c, d));   // sm_90 red.global.add.v4.f32
}
__device__ __forceinline__ void quad_rms(float* x, float eps) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
    ss = quad_sum(ss);
    const float r = rsqrtf(ss * (1.0f / D) + eps);
#pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= r;
}
__device__ __forceinline__ int lane_dim(int i, int q) { return 16 * (i >> 2) + 8 * ((i >> 1) & 1) + 2 * q + (i & 1); }
// Interleaved RoPE on the lane's 8 (even, odd) pairs from the lo/hi tables; pair index = dim / 2.
__device__ __forceinline__ void quad_rope_tab(float* x, int pos, const float* __restrict__ tab, int q) {
    const int lo = pos & (ROPE_LO - 1), hi = pos >> ROPE_LO_BITS;
    const float* cl = tab + lo * ROPE_PAIRS;
    const float* sl = tab + ROPE_OFF_SIN_LO + lo * ROPE_PAIRS;
    const float* ch = tab + ROPE_OFF_COS_HI + hi * ROPE_PAIRS;
    const float* sh = tab + ROPE_OFF_SIN_HI + hi * ROPE_PAIRS;
    float c[8], s[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {   // pairs 8*(k>>1) + 4*(k&1) + q, in the lane's value order
        const int pair = 8 * (k >> 1) + 4 * (k & 1) + q;
        const float a = __ldg(cl + pair), b = __ldg(sl + pair), cc = __ldg(ch + pair), dd = __ldg(sh + pair);
        c[k] = a * cc - b * dd;
        s[k] = b * cc + a * dd;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float e = x[2 * k], o = x[2 * k + 1];
        x[2 * k] = e * c[k] - o * s[k];
        x[2 * k + 1] = e * s[k] + o * c[k];
    }
}
template <int PAGE>
__device__ __forceinline__ int64_t cache_row(const int32_t* __restrict__ table_b, int t) {
    if (PAGE == 1) return static_cast<int64_t>(table_b[t]);
    return static_cast<int64_t>(table_b[t / PAGE]) * PAGE + (t % PAGE);
}

template <int NWARPS>
struct Smem {
    // per warp: the FP8 K tile then the f16 V tile; after the tiles are consumed the same bytes hold the
    // merge buffer acc[NWARPS][8][64] fp32 (2 KB per warp, fits inside 7 KB)
    __align__(16) uint8_t tiles[NWARPS][WARP_SMEM];
    float m[NWARPS][G];
    float l[NWARPS][G];
    __align__(16) uint8_t knew[D];
    __align__(16) uint8_t vnew[D];
    int ticket;
};

template <int PAGE, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, (NWARPS == 16) ? 1 : ((NWARPS == 8) ? 3 : 6))   // caps registers at 85 for 4 and 8 warps
sliding_decode_split_kernel(const uint16_t* __restrict__ qkv,        // [B, STRIDE] bf16 bits
                            const int64_t* __restrict__ cache_loc,    // [B]
                            uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
                            const int32_t* __restrict__ page_table, const int32_t* __restrict__ seq_lens,
                            const float* __restrict__ k_scale_p, const float* __restrict__ v_scale_p,
                            const float* __restrict__ rope_tab,       // the lo/hi cos-sin tables (unused when rope == 0)
                            float* __restrict__ ws_o,                 // [groups, 8, 64] fp32, zero between calls
                            float* __restrict__ ws_l,                 // [groups, 8]
                            int* __restrict__ cnt,                    // [groups] tickets, zero between calls
                            uint16_t* __restrict__ out,               // [B, HQ*64] bf16 bits
                            int HKV, int max_pages, int window, int stride, int rope, int nsplit,
                            float qk_scale_times_sm_scale_log2e, float eps) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    Smem<NWARPS>& sm = *reinterpret_cast<Smem<NWARPS>*>(smem_raw);
    const int h = blockIdx.x, b = blockIdx.y, split = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q4 = lane & 3, row = lane >> 2;
    const int HQ = HKV * G, RS = HKV * D;
    const int grp = b * HKV + h;
    const int seq = seq_lens[b];
    const float k_scale = *k_scale_p, v_scale = *v_scale_p;
    const int32_t* table_b = page_table + static_cast<int64_t>(b) * max_pages;
    const uint16_t* qkv_b = qkv + static_cast<int64_t>(b) * stride;

    // ---- this CTA's key range inside the window [kstart, seq] ----
    const int nkeys = min(seq + 1, window);
    const int kstart = seq + 1 - nkeys;
    const int cstart = kstart + split * (NWARPS * TILE);
    const int cend = min(cstart + NWARPS * TILE, seq + 1);
    const bool has_new = (cstart <= seq) && (seq < cend);
    const int t0 = cstart + warp * TILE;
    const bool tile_valid = t0 < cend;
    const int t = t0 + lane;
    const bool key_valid = tile_valid && t < cend && t != seq;

    // ---- independent loads first: the key row (plain 16-byte loads to registers), the query row, the gate ----
    uint4 kraw[4], vraw[4];
    if (key_valid) {
        const int64_t r = cache_row<PAGE>(table_b, t);
        const uint4* kp = reinterpret_cast<const uint4*>(k_cache + r * RS + h * D);
        const uint4* vp = reinterpret_cast<const uint4*>(v_cache + r * RS + h * D);
#pragma unroll
        for (int c = 0; c < 4; ++c) { kraw[c] = __ldg(kp + c); vraw[c] = __ldg(vp + c); }
    } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) { kraw[c] = make_uint4(0u, 0u, 0u, 0u); vraw[c] = make_uint4(0u, 0u, 0u, 0u); }
    }
    const int r_ep = tid >> 4, d_ep = 4 * (tid & 15);   // threads 0..127: epilogue row and dims
    uint2 g2 = make_uint2(0u, 0u);
    if (tid < 128) g2 = *reinterpret_cast<const uint2*>(qkv_b + (HQ + 2 * HKV) * D + (h * G + r_ep) * D + d_ep);
    float x[16];
    {
        const uint16_t* qrow = qkv_b + (h * G + row) * D;
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const int dim = lane_dim(i, q4);
            const uint32_t two = *reinterpret_cast<const uint32_t*>(qrow + dim);
            x[i] = bf16_to_f32(static_cast<uint16_t>(two & 0xffffu));
            x[i + 1] = bf16_to_f32(static_cast<uint16_t>(two >> 16));
        }
    }

    // ---- the new token's K and V rows (the owning CTA only): warp 0 builds, quad 0 stores to the cache ----
    if (has_new && warp == 0) {
        float kx[16], vx[16];
        const uint16_t* krow = qkv_b + (HQ + h) * D;
        const uint16_t* vrow = qkv_b + (HQ + HKV + h) * D;
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const int dim = lane_dim(i, q4);
            const uint32_t tk = *reinterpret_cast<const uint32_t*>(krow + dim);
            const uint32_t tv = *reinterpret_cast<const uint32_t*>(vrow + dim);
            kx[i] = bf16_to_f32(static_cast<uint16_t>(tk & 0xffffu)); kx[i + 1] = bf16_to_f32(static_cast<uint16_t>(tk >> 16));
            vx[i] = bf16_to_f32(static_cast<uint16_t>(tv & 0xffffu)); vx[i + 1] = bf16_to_f32(static_cast<uint16_t>(tv >> 16));
        }
        quad_rms(kx, eps);
        if (rope) quad_rope_tab(kx, seq, rope_tab, q4);
        const float ik = 1.0f / k_scale, iv = 1.0f / v_scale;
        if (row == 0) {
            uint8_t* kdst = k_cache + cache_loc[b] * RS + h * D;
            uint8_t* vdst = v_cache + cache_loc[b] * RS + h * D;
#pragma unroll
            for (int i = 0; i < 16; i += 2) {
                const int dim = lane_dim(i, q4);
                const uint16_t kk = cvt_f32x2_to_e4m3x2(kx[i] * ik, kx[i + 1] * ik);
                const uint16_t vv = cvt_f32x2_to_e4m3x2(vx[i] * iv, vx[i + 1] * iv);
                *reinterpret_cast<uint16_t*>(kdst + dim) = kk;
                *reinterpret_cast<uint16_t*>(vdst + dim) = vv;
                *reinterpret_cast<uint16_t*>(sm.knew + dim) = kk;
                *reinterpret_cast<uint16_t*>(sm.vnew + dim) = vv;
            }
        }
    }

    // ---- queries: RMS, RoPE, scale; f16 A fragments (rows 8..15 zero) ----
    uint32_t qa[4][2];
    {
        quad_rms(x, eps);
        if (rope) quad_rope_tab(x, seq, rope_tab, q4);
        const float sc = qk_scale_times_sm_scale_log2e * k_scale;
#pragma unroll
        for (int i = 0; i < 16; ++i) x[i] *= sc;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            qa[s][0] = pack_f16x2(x[4 * s + 0], x[4 * s + 1]);
            qa[s][1] = pack_f16x2(x[4 * s + 2], x[4 * s + 3]);
        }
    }
    __syncthreads();   // knew/vnew complete

    // ---- stage the tile: K as FP8 (80-byte rows), V as f16 (144-byte rows); the new token from shared memory ----
    uint8_t* ktile = sm.tiles[warp];
    uint8_t* vtile = ktile + KTILEB;
    if (tile_valid) {
        if (has_new && t == seq) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                kraw[c] = *reinterpret_cast<const uint4*>(sm.knew + 16 * c);
                vraw[c] = *reinterpret_cast<const uint4*>(sm.vnew + 16 * c);
            }
        }
        const uint32_t ka = smem_u32(ktile + lane * KROWB);
        const uint32_t va = smem_u32(vtile + lane * (VROW * 2));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            sts_u128(ka + 16 * c, kraw[c]);
            uint4 lo, hi;
            lo.x = cvt_e4m3x2_to_f16x2(vraw[c].x); lo.y = cvt_e4m3x2_to_f16x2(vraw[c].x >> 16);
            lo.z = cvt_e4m3x2_to_f16x2(vraw[c].y); lo.w = cvt_e4m3x2_to_f16x2(vraw[c].y >> 16);
            hi.x = cvt_e4m3x2_to_f16x2(vraw[c].z); hi.y = cvt_e4m3x2_to_f16x2(vraw[c].z >> 16);
            hi.z = cvt_e4m3x2_to_f16x2(vraw[c].w); hi.w = cvt_e4m3x2_to_f16x2(vraw[c].w >> 16);
            sts_u128(va + 32 * c, lo);
            sts_u128(va + 32 * c + 16, hi);
        }
    }
    __syncwarp();

    // ---- the tile ----
    float m_i = -INFINITY, l_i = 0.f;
    float acc[8][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) { acc[j][0] = 0.f; acc[j][1] = 0.f; }
    if (tile_valid) {
        const uint32_t kt = smem_u32(ktile), vt = smem_u32(vtile);
        float s[4][2];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            const uint32_t krow_a = kt + (8 * j + row) * KROWB + 2 * q4;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t b0 = cvt_e4m3x2_to_f16x2(lds_u16(krow_a + 16 * ks));
                const uint32_t b1 = cvt_e4m3x2_to_f16x2(lds_u16(krow_a + 16 * ks + 8));
                mma_f16(d0, d1, d2, d3, qa[ks][0], 0u, qa[ks][1], 0u, b0, b1);
            }
            s[j][0] = d0; s[j][1] = d1;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                if (t0 + 8 * j + 2 * q4 + e >= cend) s[j][e] = -INFINITY;
            }
        }
        float mt = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) mt = fmaxf(mt, fmaxf(s[j][0], s[j][1]));
        mt = quad_max(mt);
        m_i = mt;
        float psum = 0.f;
        uint32_t pa[2][2];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p0 = exp2f(s[j][0] - mt), p1 = exp2f(s[j][1] - mt);
            psum += p0 + p1;
            pa[j >> 1][j & 1] = pack_f16x2(p0, p1);
        }
        l_i = quad_sum(psum);
        // P.V: 8 n-tiles (dims) x 2 k-steps (16 keys); V fragments by ldmatrix.x4.trans (two n-tiles per load)
        const int mat = lane >> 3, r8 = lane & 7;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const int key_r = 16 * ks + 8 * (mat & 1) + r8;
                const int dim0 = 8 * (j + (mat >> 1));
                uint32_t b0, b1, b2, b3;
                ldsm_x4_trans(vt + (key_r * VROW + dim0) * 2, b0, b1, b2, b3);
                float z2 = 0.f, z3 = 0.f;
                mma_f16(acc[j][0], acc[j][1], z2, z3, pa[ks][0], 0u, pa[ks][1], 0u, b0, b1);
                z2 = 0.f; z3 = 0.f;
                mma_f16(acc[j + 1][0], acc[j + 1][1], z2, z3, pa[ks][0], 0u, pa[ks][1], 0u, b2, b3);
            }
        }
    }

    // ---- merge the warps in shared memory (the buffer aliases the tiles: barrier first), then the CTA's partial ----
    __syncthreads();
    float (*macc)[G][D] = reinterpret_cast<float (*)[G][D]>(sm.tiles[0]);   // [NWARPS][8][64] inside the tile bytes
    if (q4 == 0) { sm.m[warp][row] = m_i; sm.l[warp][row] = l_i; }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        macc[warp][row][8 * j + 2 * q4] = acc[j][0];
        macc[warp][row][8 * j + 2 * q4 + 1] = acc[j][1];
    }
    __syncthreads();
    float* wo = ws_o + static_cast<int64_t>(grp) * GROUP_O + r_ep * D + d_ep;
    float* wl = ws_l + static_cast<int64_t>(grp) * G + r_ep;
    if (tid < 128) {
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) M = fmaxf(M, sm.m[w][r_ep]);
        if (M != -INFINITY) {   // an empty CTA adds nothing
            float L = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                const float f = exp2f(sm.m[w][r_ep] - M);
                L += sm.l[w][r_ep] * f;
#pragma unroll
                for (int e = 0; e < 4; ++e) o[e] += macc[w][r_ep][d_ep + e] * f;
            }
            const float twoM = exp2f(M);    // scores are bounded (normalized q and k), so 2^M stays finite in fp32
            red_add_f32x4(wo, o[0] * twoM, o[1] * twoM, o[2] * twoM, o[3] * twoM);
            if ((tid & 15) == 0) atomicAdd(wl, L * twoM);
        }
    }
    // ---- the ticket: every thread releases its adds, one thread takes the acq_rel ticket, the last CTA finishes ----
    fence_acq_rel_gpu();
    __syncthreads();
    if (tid == 0) sm.ticket = atom_add_acq_rel_gpu(cnt + grp, 1);
    __syncthreads();
    if (sm.ticket != nsplit - 1) return;
    fence_acq_rel_gpu();
    if (tid < 128) {
        float o[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) o[e] = __ldcg(wo + e);
        const float L = __ldcg(wl);
        const float inv = v_scale / L;
#pragma unroll
        for (int e = 0; e < 4; ++e) o[e] *= inv;
        float ss = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.0f / D) + eps);
        const int hq = h * G + r_ep;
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
        *reinterpret_cast<uint2*>(out + static_cast<int64_t>(b) * (HQ * D) + hq * D + d_ep) = packed;
    }
    __syncthreads();   // every read of the workspace is done before any thread clears it
    if (tid < 128) {
#pragma unroll
        for (int e = 0; e < 4; ++e) wo[e] = 0.f;
        if ((tid & 15) == 0) *wl = 0.f;
    }
    if (tid == 0) cnt[grp] = 0;
}

}  // namespace okc_split

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

// nwarps 4, 8 or 16 (keys per CTA = 32 * nwarps); nsplit = ceil(window / keys per CTA), from the config only.
void sliding_decode_split(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
                          torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale,
                          torch::Tensor rope_tab, torch::Tensor ws_o, torch::Tensor ws_l, torch::Tensor cnt, torch::Tensor out,
                          int64_t HKV, int64_t page, int64_t window, int64_t rope, double qk_scale_sm_log2e, double eps,
                          int64_t nwarps) {
    using namespace okc_split;
    const int B = static_cast<int>(seq_lens.size(0));
    const int max_pages = static_cast<int>(page_table.size(1));
    const int stride = static_cast<int>(qkv.size(-1));
    const int keys_per_cta = static_cast<int>(nwarps) * TILE;
    const int nsplit = (static_cast<int>(window) + keys_per_cta - 1) / keys_per_cta;
    dim3 grid(static_cast<unsigned>(HKV), static_cast<unsigned>(B), static_cast<unsigned>(nsplit));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto kern, int threads, size_t smem) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        kern<<<grid, threads, smem, stream>>>(
            reinterpret_cast<const uint16_t*>(qkv.data_ptr()), cache_loc.data_ptr<int64_t>(),
            reinterpret_cast<uint8_t*>(k_cache.data_ptr()), reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
            page_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
            rope_tab.data_ptr<float>(), ws_o.data_ptr<float>(), ws_l.data_ptr<float>(), cnt.data_ptr<int>(),
            reinterpret_cast<uint16_t*>(out.data_ptr()), static_cast<int>(HKV), max_pages, static_cast<int>(window), stride,
            static_cast<int>(rope), nsplit, static_cast<float>(qk_scale_sm_log2e), static_cast<float>(eps));
    };
#define OKC_LAUNCH(P, W) launch(sliding_decode_split_kernel<P, W>, W * 32, sizeof(Smem<W>))
    if (page == 1) {
        if (nwarps == 16) OKC_LAUNCH(1, 16); else if (nwarps == 8) OKC_LAUNCH(1, 8); else OKC_LAUNCH(1, 4);
    } else if (page == 64) {
        if (nwarps == 16) OKC_LAUNCH(64, 16); else if (nwarps == 8) OKC_LAUNCH(64, 8); else OKC_LAUNCH(64, 4);
    } else {
        TORCH_CHECK(false, "sliding_decode_split: unsupported page size");
    }
#undef OKC_LAUNCH
}
