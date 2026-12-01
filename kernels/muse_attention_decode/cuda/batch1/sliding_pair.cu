// sliding_pair.cu (v064): the single-launch split-KV decode step (q_len 1) for sliding-window layers with one CTA
// per (request, KV HEAD PAIR, split): Triton's block-diagonal 16-row tile in CUDA. Rows 0..7 of the mma tile are the
// first KV head's 8 query heads, rows 8..15 the second's; the QK^T k-steps run over the whole 128-dim cache row
// (the queries hold zeros outside their own head's 64 dims), so every mma row is useful, each lane reads one whole
// 128-byte K row and one V row per key (full-line DRAM traffic), and the CTA count halves against sliding_split.cu
// (b32: 256 CTAs of 8 warps, two per SM, one wave on 132 SMs). Otherwise as v063: one 32-key tile per warp, K FP8
// in shared memory (cp.async, 144-byte rows) with 2-byte fragment loads, V converted to f16 (272-byte rows) and
// read with ldmatrix.trans, table RoPE, the warps merged in shared memory (the buffer aliases the tiles), fp32
// workspace reds of acc * 2^M and l * 2^M, an acq_rel ticket, the last-arriving CTA finalizing and clearing.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace okc_pair {

constexpr int D = 64;
constexpr int G = 8;
constexpr int W2 = 2 * D;              // the pair's 128 dims
constexpr int TILE = 32;
constexpr int KROWB = 144;             // FP8 K row (both heads): 128 + 16 pad
constexpr int VROW = 136;              // f16 V row (both heads): 128 + 8 pad halves = 272 B (16-aligned, ldmatrix conflict-free)
constexpr int KTILEB = TILE * KROWB;   // 4608
constexpr int VTILEB = TILE * VROW * 2;   // 8704
constexpr int WARP_SMEM = KTILEB + VTILEB;   // 13312 per warp
constexpr int ROWS = 16;               // mma rows: 2 heads x 8 query heads
constexpr int GROUP_O = ROWS * D;      // fp32 workspace floats per (request, pair): 16 rows x 64 own dims
constexpr int ROPE_LO_BITS = 12, ROPE_LO = 1 << ROPE_LO_BITS, ROPE_HI = 256;
constexpr int ROPE_PAIRS = D / 2;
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
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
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
    atomicAdd(reinterpret_cast<float4*>(p), make_float4(a, b, c, d));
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
__device__ __forceinline__ void quad_rope_tab(float* x, int pos, const float* __restrict__ tab, int q) {
    const int lo = pos & (ROPE_LO - 1), hi = pos >> ROPE_LO_BITS;
    const float* cl = tab + lo * ROPE_PAIRS;
    const float* sl = tab + ROPE_OFF_SIN_LO + lo * ROPE_PAIRS;
    const float* ch = tab + ROPE_OFF_COS_HI + hi * ROPE_PAIRS;
    const float* sh = tab + ROPE_OFF_SIN_HI + hi * ROPE_PAIRS;
    float c[8], s[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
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
// Load a bf16 row's 16 lane dims (the lane_dim pattern) as floats.
__device__ __forceinline__ void load_row16(const uint16_t* __restrict__ rowp, int q, float* x) {
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
        const int dim = lane_dim(i, q);
        const uint32_t two = *reinterpret_cast<const uint32_t*>(rowp + dim);
        x[i] = bf16_to_f32(static_cast<uint16_t>(two & 0xffffu));
        x[i + 1] = bf16_to_f32(static_cast<uint16_t>(two >> 16));
    }
}

template <int NWARPS>
struct Smem {
    __align__(16) uint8_t tiles[NWARPS][WARP_SMEM];   // per warp: K FP8 then V f16; later the merge buffer acc[NWARPS][16][64]
    float m[NWARPS][ROWS];
    float l[NWARPS][ROWS];
    __align__(16) uint8_t knew[W2];    // the new token's K row, both heads
    __align__(16) uint8_t vnew[W2];
    int ticket;
};

template <int PAGE, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, (NWARPS == 8) ? 2 : 4)
sliding_decode_pair_kernel(const uint16_t* __restrict__ qkv, const int64_t* __restrict__ cache_loc,
                           uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
                           const int32_t* __restrict__ page_table, const int32_t* __restrict__ seq_lens,
                           const float* __restrict__ k_scale_p, const float* __restrict__ v_scale_p,
                           const float* __restrict__ rope_tab, float* __restrict__ ws_o, float* __restrict__ ws_l,
                           int* __restrict__ cnt, uint16_t* __restrict__ out,
                           int HKV, int max_pages, int window, int stride, int rope, int nsplit,
                           float qk_scale_times_sm_scale_log2e, float eps) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    Smem<NWARPS>& sm = *reinterpret_cast<Smem<NWARPS>*>(smem_raw);
    const int pair = blockIdx.x, b = blockIdx.y, split = blockIdx.z;
    const int h0 = 2 * pair;                  // the pair's first KV head; rows 0..7 are its query heads, rows 8..15 head h0 + 1's
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q4 = lane & 3, row = lane >> 2;
    const int HQ = HKV * G, RS = HKV * D;
    const int npairs = HKV / 2;
    const int grp = b * npairs + pair;
    const int seq = seq_lens[b];
    const float k_scale = *k_scale_p, v_scale = *v_scale_p;
    const int32_t* table_b = page_table + static_cast<int64_t>(b) * max_pages;
    const uint16_t* qkv_b = qkv + static_cast<int64_t>(b) * stride;

    const int nkeys = min(seq + 1, window);
    const int kstart = seq + 1 - nkeys;
    const int cstart = kstart + split * (NWARPS * TILE);
    const int cend = min(cstart + NWARPS * TILE, seq + 1);
    const bool has_new = (cstart <= seq) && (seq < cend);
    const int t0 = cstart + warp * TILE;
    const bool tile_valid = t0 < cend;
    const int t = t0 + lane;
    const bool key_valid = tile_valid && t < cend && t != seq;

    // ---- stage K (cp.async into FP8 rows) and start V (registers), then the independent loads ----
    uint8_t* ktile = sm.tiles[warp];
    uint8_t* vtile = ktile + KTILEB;
    uint4 vraw[8];
    {
        const uint32_t ka = smem_u32(ktile + lane * KROWB);
        if (key_valid) {
            const int64_t r = cache_row<PAGE>(table_b, t);
            const uint8_t* kp = k_cache + r * RS + h0 * D;
            const uint4* vp = reinterpret_cast<const uint4*>(v_cache + r * RS + h0 * D);
#pragma unroll
            for (int c = 0; c < 8; ++c) { cp_async_16(ka + 16 * c, kp + 16 * c); vraw[c] = __ldg(vp + c); }
        } else {
#pragma unroll
            for (int c = 0; c < 8; ++c) { sts_u128(ka + 16 * c, make_uint4(0u, 0u, 0u, 0u)); vraw[c] = make_uint4(0u, 0u, 0u, 0u); }
        }
        cp_async_commit();
    }
    // the finalizer's gate values: thread tid handles row (tid >> 4) + 16 * pass, dims 4 * (tid & 15)
    constexpr int EP_PASSES = (ROWS * 16 + NWARPS * 32 - 1) / (NWARPS * 32);   // 1 at 8 warps, 2 at 4 warps
    const int d_ep = 4 * (tid & 15);
    uint2 g2[EP_PASSES];
#pragma unroll
    for (int ps = 0; ps < EP_PASSES; ++ps) {
        const int r_ep = (tid >> 4) + ps * (NWARPS * 2);
        g2[ps] = make_uint2(0u, 0u);
        if (r_ep < ROWS) g2[ps] = *reinterpret_cast<const uint2*>(qkv_b + (HQ + 2 * HKV) * D + (16 * pair + r_ep) * D + d_ep);
    }
    // this lane's two query rows: head h0 (row) and head h0 + 1 (row + 8), both at token seq
    float x0[16], x1[16];
    load_row16(qkv_b + (h0 * G + row) * D, q4, x0);
    load_row16(qkv_b + ((h0 + 1) * G + row) * D, q4, x1);

    // ---- the new token's K and V rows for both heads (the owning CTA): warp 0, quads 0 and 1 ----
    if (has_new && warp == 0) {   // every lane takes part (the quad reductions shuffle across the full warp); quads 0 and 1 store
        const int hh = h0 + (row & 1);   // quad 0: head h0, quad 1: head h0 + 1 (quads 2..7 recompute one of them, unused)
        float kx[16], vx[16];
        load_row16(qkv_b + (HQ + hh) * D, q4, kx);
        load_row16(qkv_b + (HQ + HKV + hh) * D, q4, vx);
        quad_rms(kx, eps);
        if (rope) quad_rope_tab(kx, seq, rope_tab, q4);
        const float ik = 1.0f / k_scale, iv = 1.0f / v_scale;
        if (row < 2) {
            uint8_t* kdst = k_cache + cache_loc[b] * RS + hh * D;
            uint8_t* vdst = v_cache + cache_loc[b] * RS + hh * D;
#pragma unroll
            for (int i = 0; i < 16; i += 2) {
                const int dim = lane_dim(i, q4);
                const uint16_t kk = cvt_f32x2_to_e4m3x2(kx[i] * ik, kx[i + 1] * ik);
                const uint16_t vv = cvt_f32x2_to_e4m3x2(vx[i] * iv, vx[i + 1] * iv);
                *reinterpret_cast<uint16_t*>(kdst + dim) = kk;
                *reinterpret_cast<uint16_t*>(vdst + dim) = vv;
                *reinterpret_cast<uint16_t*>(sm.knew + row * D + dim) = kk;
                *reinterpret_cast<uint16_t*>(sm.vnew + row * D + dim) = vv;
            }
        }
    }

    // ---- queries: RMS, RoPE, scale; A fragments over 8 k-steps of the 128-dim row (block diagonal) ----
    uint32_t qa0[4][2], qa1[4][2];   // head h0: k-steps 0..3 (a0, a2); head h0 + 1: k-steps 4..7 (a1, a3)
    {
        quad_rms(x0, eps); quad_rms(x1, eps);
        if (rope) { quad_rope_tab(x0, seq, rope_tab, q4); quad_rope_tab(x1, seq, rope_tab, q4); }
        const float sc = qk_scale_times_sm_scale_log2e * k_scale;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            qa0[s][0] = pack_f16x2(x0[4 * s + 0] * sc, x0[4 * s + 1] * sc);
            qa0[s][1] = pack_f16x2(x0[4 * s + 2] * sc, x0[4 * s + 3] * sc);
            qa1[s][0] = pack_f16x2(x1[4 * s + 0] * sc, x1[4 * s + 1] * sc);
            qa1[s][1] = pack_f16x2(x1[4 * s + 2] * sc, x1[4 * s + 3] * sc);
        }
    }
    cp_async_wait_all();
    __syncthreads();   // K tiles landed (every lane's copies), knew/vnew complete

    // ---- V to f16 rows (the new token's row from shared memory), and the K splice ----
    if (tile_valid) {
        if (has_new && t == seq) {
            const uint32_t ka = smem_u32(ktile + lane * KROWB);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                sts_u128(ka + 16 * c, *reinterpret_cast<const uint4*>(sm.knew + 16 * c));
                vraw[c] = *reinterpret_cast<const uint4*>(sm.vnew + 16 * c);
            }
        }
        const uint32_t va = smem_u32(vtile + lane * (VROW * 2));
#pragma unroll
        for (int c = 0; c < 8; ++c) {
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

    // ---- the tile: QK^T over 8 k-steps (rows 0..7 use k-steps 0..3, rows 8..15 use 4..7), softmax per row, P.V ----
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float acc0[8][2], acc1[8][2];   // rows 0..7 x dims 0..63 (n-tiles 0..7); rows 8..15 x dims 64..127 (n-tiles 8..15)
#pragma unroll
    for (int j = 0; j < 8; ++j) { acc0[j][0] = acc0[j][1] = 0.f; acc1[j][0] = acc1[j][1] = 0.f; }
    if (tile_valid) {
        const uint32_t kt = smem_u32(ktile), vt = smem_u32(vtile);
        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            const uint32_t krow_a = kt + (8 * j + row) * KROWB + 2 * q4;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {   // head h0's dims: rows 0..7 live
                const uint32_t b0 = cvt_e4m3x2_to_f16x2(lds_u16(krow_a + 16 * ks));
                const uint32_t b1 = cvt_e4m3x2_to_f16x2(lds_u16(krow_a + 16 * ks + 8));
                mma_f16(d0, d1, d2, d3, qa0[ks][0], 0u, qa0[ks][1], 0u, b0, b1);
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {   // head h0 + 1's dims: rows 8..15 live
                const uint32_t b0 = cvt_e4m3x2_to_f16x2(lds_u16(krow_a + 64 + 16 * ks));
                const uint32_t b1 = cvt_e4m3x2_to_f16x2(lds_u16(krow_a + 64 + 16 * ks + 8));
                mma_f16(d0, d1, d2, d3, 0u, qa1[ks][0], 0u, qa1[ks][1], b0, b1);
            }
            s[j][0] = d0; s[j][1] = d1; s[j][2] = d2; s[j][3] = d3;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                if (t0 + 8 * j + 2 * q4 + e >= cend) { s[j][e] = -INFINITY; s[j][2 + e] = -INFINITY; }
            }
        }
        float mt0 = -INFINITY, mt1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) { mt0 = fmaxf(mt0, fmaxf(s[j][0], s[j][1])); mt1 = fmaxf(mt1, fmaxf(s[j][2], s[j][3])); }
        m0 = quad_max(mt0); m1 = quad_max(mt1);
        float ps0 = 0.f, ps1 = 0.f;
        uint32_t pa[2][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p0 = exp2f(s[j][0] - m0), p1 = exp2f(s[j][1] - m0);
            const float p2 = exp2f(s[j][2] - m1), p3 = exp2f(s[j][3] - m1);
            ps0 += p0 + p1; ps1 += p2 + p3;
            pa[j >> 1][(j & 1) * 2 + 0] = pack_f16x2(p0, p1);   // rows 0..7
            pa[j >> 1][(j & 1) * 2 + 1] = pack_f16x2(p2, p3);   // rows 8..15
        }
        l0 = quad_sum(ps0); l1 = quad_sum(ps1);
        const int mat = lane >> 3, r8 = lane & 7;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            // head h0's dims (n-tiles 0..7): rows 0..7 kept
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const int key_r = 16 * ks + 8 * (mat & 1) + r8;
                const int dim0 = 8 * (j + (mat >> 1));
                uint32_t b0, b1, b2, b3;
                ldsm_x4_trans(vt + (key_r * VROW + dim0) * 2, b0, b1, b2, b3);
                float z2 = 0.f, z3 = 0.f;
                mma_f16(acc0[j][0], acc0[j][1], z2, z3, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
                z2 = 0.f; z3 = 0.f;
                mma_f16(acc0[j + 1][0], acc0[j + 1][1], z2, z3, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b2, b3);
            }
            // head h0 + 1's dims (n-tiles 8..15): rows 8..15 kept
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const int key_r = 16 * ks + 8 * (mat & 1) + r8;
                const int dim0 = 64 + 8 * (j + (mat >> 1));
                uint32_t b0, b1, b2, b3;
                ldsm_x4_trans(vt + (key_r * VROW + dim0) * 2, b0, b1, b2, b3);
                float z0 = 0.f, z1 = 0.f;
                mma_f16(z0, z1, acc1[j][0], acc1[j][1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
                z0 = 0.f; z1 = 0.f;
                mma_f16(z0, z1, acc1[j + 1][0], acc1[j + 1][1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b2, b3);
            }
        }
    }

    // ---- merge the warps in shared memory (aliasing the tiles: barrier first), then the CTA's partial ----
    __syncthreads();
    float (*macc)[ROWS][D] = reinterpret_cast<float (*)[ROWS][D]>(sm.tiles[0]);   // [NWARPS][16][64]: each row's own 64 dims
    if (q4 == 0) { sm.m[warp][row] = m0; sm.l[warp][row] = l0; sm.m[warp][row + 8] = m1; sm.l[warp][row + 8] = l1; }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        macc[warp][row][8 * j + 2 * q4] = acc0[j][0];
        macc[warp][row][8 * j + 2 * q4 + 1] = acc0[j][1];
        macc[warp][row + 8][8 * j + 2 * q4] = acc1[j][0];
        macc[warp][row + 8][8 * j + 2 * q4 + 1] = acc1[j][1];
    }
    __syncthreads();
#pragma unroll
    for (int ps = 0; ps < EP_PASSES; ++ps) {
        const int r_ep = (tid >> 4) + ps * (NWARPS * 2);
        if (r_ep < ROWS) {
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) M = fmaxf(M, sm.m[w][r_ep]);
            if (M != -INFINITY) {
                float L = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int w = 0; w < NWARPS; ++w) {
                    const float f = exp2f(sm.m[w][r_ep] - M);
                    L += sm.l[w][r_ep] * f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) o[e] += macc[w][r_ep][d_ep + e] * f;
                }
                const float twoM = exp2f(M);
                red_add_f32x4(ws_o + static_cast<int64_t>(grp) * GROUP_O + r_ep * D + d_ep, o[0] * twoM, o[1] * twoM, o[2] * twoM, o[3] * twoM);
                if ((tid & 15) == 0) atomicAdd(ws_l + static_cast<int64_t>(grp) * ROWS + r_ep, L * twoM);
            }
        }
    }
    fence_acq_rel_gpu();
    __syncthreads();
    if (tid == 0) sm.ticket = atom_add_acq_rel_gpu(cnt + grp, 1);
    __syncthreads();
    if (sm.ticket != nsplit - 1) return;
    fence_acq_rel_gpu();
#pragma unroll
    for (int ps = 0; ps < EP_PASSES; ++ps) {
        const int r_ep = (tid >> 4) + ps * (NWARPS * 2);
        if (r_ep < ROWS) {
            float* wo = ws_o + static_cast<int64_t>(grp) * GROUP_O + r_ep * D + d_ep;
            float o[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) o[e] = __ldcg(wo + e);
            const float L = __ldcg(ws_l + static_cast<int64_t>(grp) * ROWS + r_ep);
            const float inv = v_scale / L;
#pragma unroll
            for (int e = 0; e < 4; ++e) o[e] *= inv;
            float ss = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            ss += __shfl_xor_sync(0xffffffffu, ss, 8);
            const float rn = rsqrtf(ss * (1.0f / D) + eps);
            const int hq = 16 * pair + r_ep;   // rows 0..7 -> head h0's query heads, 8..15 -> head h0 + 1's
            const float gv[4] = {bf16_to_f32(static_cast<uint16_t>(g2[ps].x & 0xffffu)), bf16_to_f32(static_cast<uint16_t>(g2[ps].x >> 16)),
                                 bf16_to_f32(static_cast<uint16_t>(g2[ps].y & 0xffffu)), bf16_to_f32(static_cast<uint16_t>(g2[ps].y >> 16))};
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
    }
    __syncthreads();   // every read of the workspace is done before any thread clears it
#pragma unroll
    for (int ps = 0; ps < EP_PASSES; ++ps) {
        const int r_ep = (tid >> 4) + ps * (NWARPS * 2);
        if (r_ep < ROWS) {
            float* wo = ws_o + static_cast<int64_t>(grp) * GROUP_O + r_ep * D + d_ep;
#pragma unroll
            for (int e = 0; e < 4; ++e) wo[e] = 0.f;
            if ((tid & 15) == 0) ws_l[static_cast<int64_t>(grp) * ROWS + r_ep] = 0.f;
        }
    }
    if (tid == 0) cnt[grp] = 0;
}

}  // namespace okc_pair

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

// nwarps 4 or 8 (keys per CTA = 32 * nwarps); grid (HKV/2, B, ceil(window / keys per CTA)); HKV must be even.
void sliding_decode_pair(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
                         torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale,
                         torch::Tensor rope_tab, torch::Tensor ws_o, torch::Tensor ws_l, torch::Tensor cnt, torch::Tensor out,
                         int64_t HKV, int64_t page, int64_t window, int64_t rope, double qk_scale_sm_log2e, double eps,
                         int64_t nwarps) {
    using namespace okc_pair;
    TORCH_CHECK(HKV % 2 == 0, "sliding_decode_pair: HKV must be even");
    const int B = static_cast<int>(seq_lens.size(0));
    const int max_pages = static_cast<int>(page_table.size(1));
    const int stride = static_cast<int>(qkv.size(-1));
    const int keys_per_cta = static_cast<int>(nwarps) * TILE;
    const int nsplit = (static_cast<int>(window) + keys_per_cta - 1) / keys_per_cta;
    dim3 grid(static_cast<unsigned>(HKV / 2), static_cast<unsigned>(B), static_cast<unsigned>(nsplit));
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
#define OKC_LAUNCH(P, W) launch(sliding_decode_pair_kernel<P, W>, W * 32, sizeof(Smem<W>))
    if (page == 1) { if (nwarps == 8) OKC_LAUNCH(1, 8); else OKC_LAUNCH(1, 4); }
    else if (page == 64) { if (nwarps == 8) OKC_LAUNCH(64, 8); else OKC_LAUNCH(64, 4); }
    else TORCH_CHECK(false, "sliding_decode_pair: unsupported page size");
#undef OKC_LAUNCH
}
