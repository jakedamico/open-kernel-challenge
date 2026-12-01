// sliding_verify_split.cu (v068): the single-launch split-KV VERIFY step (q_len 8) for sliding-window layers, our own
// sm_90a code (PLAN.md job 3). One CTA per (request, KV head, chunk of NTILES x 64 keys); grid (HKV, B, nsplit).
// 4 warps, each owning 16 rows = 2 query heads x 8 tokens, over the chunk's keys: the CTA stages each 64-key tile
// once (K FP8 by cp.async into 80-byte rows, V converted to f16 into 144-byte rows), the warps read mma.sync
// fragments with 2-byte loads (K) and ldmatrix.trans (V), mask per token (causal t <= seq + j, window t > seq + j -
// 2048) and run an online softmax over the chunk's tiles. The CTA stores its (m, l, acc) partial for its 64 rows as
// plain fp32 to a workspace slot [group][split]; the last-arriving CTA (acq_rel ticket) merges the nsplit partials
// with the max-rescaled sum, applies RMSnorm * sigmoid(gate) and stores bf16, then clears the counter. Any CTA whose
// range reaches the new positions builds all 8 new K/V rows (RMS, table RoPE, 1/scale, E4M3) with warp 0's quads,
// stores them to the cache (identical bytes from two CTAs are harmless) and splices the rows in its range into its
// tiles from shared memory. RoPE angles come from the lo/hi cos-sin tables.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace okc_vsplit {

constexpr int D = 64;
constexpr int G = 8;
constexpr int VL = 8;                 // tokens per request
constexpr int ROWS = 64;              // 8 heads x 8 tokens per KV head
constexpr int TILE = 64;              // keys per tile
constexpr int KROWB = 80;             // FP8 K row: 64 + 16 pad
constexpr int VROW = 72;              // f16 V row: 64 + 8 pad halves (144 B)
constexpr int KTILEB = TILE * KROWB;  // 5120
constexpr int VTILEB = TILE * VROW * 2;   // 9216
constexpr int NTHREADS = 128;
constexpr int PART_O = ROWS * D;      // fp32 per partial: 64 rows x 64 dims
constexpr int PART_ML = 2 * ROWS;     // m then l per row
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
__device__ __forceinline__ void load_row16(const uint16_t* __restrict__ rowp, int q, float* x) {
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
        const int dim = lane_dim(i, q);
        const uint32_t two = *reinterpret_cast<const uint32_t*>(rowp + dim);
        x[i] = bf16_to_f32(static_cast<uint16_t>(two & 0xffffu));
        x[i + 1] = bf16_to_f32(static_cast<uint16_t>(two >> 16));
    }
}

template <int NTILES>
struct Smem {
    __align__(16) uint8_t k8[NTILES][KTILEB];     // FP8 K tiles
    __align__(16) uint8_t v16[NTILES][VTILEB];    // f16 V tiles
    __align__(16) uint8_t knew[VL][D];
    __align__(16) uint8_t vnew[VL][D];
    int ticket;
};

template <int PAGE, int NTILES>
__global__ void __launch_bounds__(NTHREADS, 3)
sliding_verify_split_kernel(const uint16_t* __restrict__ qkv,        // [B*8, STRIDE] bf16 bits
                            const int64_t* __restrict__ cache_loc,    // [B*8]
                            uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
                            const int32_t* __restrict__ page_table, const int32_t* __restrict__ seq_lens,
                            const float* __restrict__ k_scale_p, const float* __restrict__ v_scale_p,
                            const float* __restrict__ rope_tab,
                            float* __restrict__ ws_o,                 // [groups, nsplit, 64, 64] partial sums (unnormalized)
                            float* __restrict__ ws_ml,                // [groups, nsplit, 128]: m[64] then l[64]
                            int* __restrict__ cnt,                    // [groups] tickets, zero between calls
                            uint16_t* __restrict__ out,               // [B*8, HQ*64] bf16 bits
                            int HKV, int max_pages, int window, int stride, int rope, int nsplit,
                            float qk_scale_times_sm_scale_log2e, float eps) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    Smem<NTILES>& sm = *reinterpret_cast<Smem<NTILES>*>(smem_raw);
    const int h = blockIdx.x, b = blockIdx.y, split = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q4 = lane & 3, j = lane >> 2;          // this lane's token for both of its rows
    const int HQ = HKV * G, RS = HKV * D;
    const int grp = b * HKV + h;
    const int seq = seq_lens[b];
    const float k_scale = *k_scale_p, v_scale = *v_scale_p;
    const int32_t* table_b = page_table + static_cast<int64_t>(b) * max_pages;
    const uint16_t* qkv_j = qkv + static_cast<int64_t>(b * VL + j) * stride;

    // ---- the union window [kstart, seq + 7] and this CTA's chunk ----
    const int end = seq + VL;
    const int kstart = max(0, seq + VL - 1 - (window - 1));
    const int cstart = kstart + split * (NTILES * TILE);
    const int cend = min(cstart + NTILES * TILE, end);
    const bool has_new = (cend > seq) && (cstart < end);       // the chunk reaches a new position
    const int my_key = tid >> 1, my_c0 = 2 * (tid & 1);        // staging: thread -> key, chunks 2(tid&1), +1

    // ---- stage the K tiles (cp.async) and start the V rows (registers): 2 x 16 B per tile per thread ----
    uint4 vraw[NTILES][2];
#pragma unroll
    for (int tt = 0; tt < NTILES; ++tt) {
        const int t = cstart + tt * TILE + my_key;
        const uint32_t ka = smem_u32(sm.k8[tt] + my_key * KROWB + 16 * my_c0);
        if (t < seq && t < cend) {
            const int64_t r = cache_row<PAGE>(table_b, t);
            const uint8_t* kp = k_cache + r * RS + h * D + 16 * my_c0;
            const uint4* vp = reinterpret_cast<const uint4*>(v_cache + r * RS + h * D + 16 * my_c0);
            cp_async_16(ka, kp); cp_async_16(ka + 16, kp + 16);
            vraw[tt][0] = __ldg(vp); vraw[tt][1] = __ldg(vp + 1);
        } else {
            sts_u128(ka, make_uint4(0u, 0u, 0u, 0u)); sts_u128(ka + 16, make_uint4(0u, 0u, 0u, 0u));
            vraw[tt][0] = make_uint4(0u, 0u, 0u, 0u); vraw[tt][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    cp_async_commit();

    // ---- the new K/V rows (any CTA that reaches them): warp 0, quad j builds token j's rows for this head ----
    if (has_new && warp == 0) {
        float kx[16], vx[16];
        load_row16(qkv_j + (HQ + h) * D, q4, kx);
        load_row16(qkv_j + (HQ + HKV + h) * D, q4, vx);
        quad_rms(kx, eps);
        if (rope) quad_rope_tab(kx, seq + j, rope_tab, q4);
        const float ik = 1.0f / k_scale, iv = 1.0f / v_scale;
        uint8_t* kdst = k_cache + cache_loc[b * VL + j] * RS + h * D;
        uint8_t* vdst = v_cache + cache_loc[b * VL + j] * RS + h * D;
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const int dim = lane_dim(i, q4);
            const uint16_t kk = cvt_f32x2_to_e4m3x2(kx[i] * ik, kx[i + 1] * ik);
            const uint16_t vv = cvt_f32x2_to_e4m3x2(vx[i] * iv, vx[i + 1] * iv);
            *reinterpret_cast<uint16_t*>(kdst + dim) = kk;
            *reinterpret_cast<uint16_t*>(vdst + dim) = vv;
            *reinterpret_cast<uint16_t*>(sm.knew[j] + dim) = kk;
            *reinterpret_cast<uint16_t*>(sm.vnew[j] + dim) = vv;
        }
    }

    // ---- queries: rows r0 = head 2w (token j), r1 = head 2w + 1 (token j); A fragments ----
    uint32_t qa[4][4];
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        float x[16];
        const int head = h * G + 2 * warp + rr;
        load_row16(qkv_j + head * D, q4, x);
        quad_rms(x, eps);
        if (rope) quad_rope_tab(x, seq + j, rope_tab, q4);
        const float sc = qk_scale_times_sm_scale_log2e * k_scale;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            qa[s][rr] = pack_f16x2(x[4 * s + 0] * sc, x[4 * s + 1] * sc);
            qa[s][2 + rr] = pack_f16x2(x[4 * s + 2] * sc, x[4 * s + 3] * sc);
        }
    }
    cp_async_wait_all();
    __syncthreads();   // K tiles landed, knew/vnew complete

    // ---- V to f16 (the new rows from shared memory) and the K splice, per tile ----
#pragma unroll
    for (int tt = 0; tt < NTILES; ++tt) {
        const int t = cstart + tt * TILE + my_key;
        uint4 v0 = vraw[tt][0], v1 = vraw[tt][1];
        if (t >= seq && t < cend) {   // a new token: both K and V rows from shared memory
            const int nj = t - seq;
            const uint32_t ka = smem_u32(sm.k8[tt] + my_key * KROWB + 16 * my_c0);
            sts_u128(ka, *reinterpret_cast<const uint4*>(sm.knew[nj] + 16 * my_c0));
            sts_u128(ka + 16, *reinterpret_cast<const uint4*>(sm.knew[nj] + 16 * my_c0 + 16));
            v0 = *reinterpret_cast<const uint4*>(sm.vnew[nj] + 16 * my_c0);
            v1 = *reinterpret_cast<const uint4*>(sm.vnew[nj] + 16 * my_c0 + 16);
        }
        const uint32_t va = smem_u32(sm.v16[tt] + (my_key * VROW + 16 * my_c0) * 2);
        uint4 lo, hi;
        lo.x = cvt_e4m3x2_to_f16x2(v0.x); lo.y = cvt_e4m3x2_to_f16x2(v0.x >> 16); lo.z = cvt_e4m3x2_to_f16x2(v0.y); lo.w = cvt_e4m3x2_to_f16x2(v0.y >> 16);
        hi.x = cvt_e4m3x2_to_f16x2(v0.z); hi.y = cvt_e4m3x2_to_f16x2(v0.z >> 16); hi.z = cvt_e4m3x2_to_f16x2(v0.w); hi.w = cvt_e4m3x2_to_f16x2(v0.w >> 16);
        sts_u128(va, lo); sts_u128(va + 16, hi);
        lo.x = cvt_e4m3x2_to_f16x2(v1.x); lo.y = cvt_e4m3x2_to_f16x2(v1.x >> 16); lo.z = cvt_e4m3x2_to_f16x2(v1.y); lo.w = cvt_e4m3x2_to_f16x2(v1.y >> 16);
        hi.x = cvt_e4m3x2_to_f16x2(v1.z); hi.y = cvt_e4m3x2_to_f16x2(v1.z >> 16); hi.z = cvt_e4m3x2_to_f16x2(v1.w); hi.w = cvt_e4m3x2_to_f16x2(v1.w >> 16);
        sts_u128(va + 32, lo); sts_u128(va + 48, hi);
    }
    __syncthreads();

    // ---- the online softmax over the chunk's tiles ----
    float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
    float acc[8][4];
#pragma unroll
    for (int jn = 0; jn < 8; ++jn) { acc[jn][0] = acc[jn][1] = acc[jn][2] = acc[jn][3] = 0.f; }
    const int pos_j = seq + j;
    const int lo_j = pos_j - (window - 1);
    const int row = lane >> 2, mat = lane >> 3, r8 = lane & 7;
#pragma unroll
    for (int tt = 0; tt < NTILES; ++tt) {
        const int t0 = cstart + tt * TILE;
        if (t0 >= cend) break;
        const uint32_t kt = smem_u32(sm.k8[tt]), vt = smem_u32(sm.v16[tt]);
        float s[8][4];
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            const uint32_t krow_a = kt + (8 * jn + row) * KROWB + 2 * q4;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t b0 = cvt_e4m3x2_to_f16x2(lds_u16(krow_a + 16 * ks));
                const uint32_t b1 = cvt_e4m3x2_to_f16x2(lds_u16(krow_a + 16 * ks + 8));
                mma_f16(d0, d1, d2, d3, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
            }
            s[jn][0] = d0; s[jn][1] = d1; s[jn][2] = d2; s[jn][3] = d3;
        }
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int t = t0 + 8 * jn + 2 * q4 + e;
                if (t > pos_j || t < lo_j || t >= cend) { s[jn][e] = -INFINITY; s[jn][2 + e] = -INFINITY; }
            }
        }
        float mt0 = -INFINITY, mt1 = -INFINITY;
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) { mt0 = fmaxf(mt0, fmaxf(s[jn][0], s[jn][1])); mt1 = fmaxf(mt1, fmaxf(s[jn][2], s[jn][3])); }
        mt0 = quad_max(mt0); mt1 = quad_max(mt1);
        const float mn0 = fmaxf(m_r[0], mt0), mn1 = fmaxf(m_r[1], mt1);
        const float ms0 = (mn0 == -INFINITY) ? 0.f : mn0, ms1 = (mn1 == -INFINITY) ? 0.f : mn1;
        const float al0 = exp2f(m_r[0] - ms0), al1 = exp2f(m_r[1] - ms1);
        float ps0 = 0.f, ps1 = 0.f;
        uint32_t pa[4][4];
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            const float p0 = exp2f(s[jn][0] - ms0), p1 = exp2f(s[jn][1] - ms0);
            const float p2 = exp2f(s[jn][2] - ms1), p3 = exp2f(s[jn][3] - ms1);
            ps0 += p0 + p1; ps1 += p2 + p3;
            pa[jn >> 1][(jn & 1) * 2 + 0] = pack_f16x2(p0, p1);
            pa[jn >> 1][(jn & 1) * 2 + 1] = pack_f16x2(p2, p3);
        }
        ps0 = quad_sum(ps0); ps1 = quad_sum(ps1);
        l_r[0] = l_r[0] * al0 + ps0; l_r[1] = l_r[1] * al1 + ps1;
        m_r[0] = mn0; m_r[1] = mn1;
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) { acc[jn][0] *= al0; acc[jn][1] *= al0; acc[jn][2] *= al1; acc[jn][3] *= al1; }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
            for (int jn = 0; jn < 8; jn += 2) {
                const int key_r = 16 * ks + 8 * (mat & 1) + r8;
                const int dim0 = 8 * (jn + (mat >> 1));
                uint32_t b0, b1, b2, b3;
                ldsm_x4_trans(vt + (key_r * VROW + dim0) * 2, b0, b1, b2, b3);
                mma_f16(acc[jn][0], acc[jn][1], acc[jn][2], acc[jn][3], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
                mma_f16(acc[jn + 1][0], acc[jn + 1][1], acc[jn + 1][2], acc[jn + 1][3], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b2, b3);
            }
        }
    }

    // ---- store this CTA's partial: rows (2w + rr) * 8 + j, their m, l and 64 unnormalized sums ----
    float* po = ws_o + (static_cast<int64_t>(grp) * nsplit + split) * PART_O;
    float* pml = ws_ml + (static_cast<int64_t>(grp) * nsplit + split) * PART_ML;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = (2 * warp + rr) * VL + j;
        if (q4 == 0) { pml[r] = m_r[rr]; pml[ROWS + r] = l_r[rr]; }
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            *reinterpret_cast<float2*>(po + r * D + 8 * jn + 2 * q4) = make_float2(acc[jn][2 * rr], acc[jn][2 * rr + 1]);
        }
    }
    fence_acq_rel_gpu();
    __syncthreads();
    if (tid == 0) sm.ticket = atom_add_acq_rel_gpu(cnt + grp, 1);
    __syncthreads();
    if (sm.ticket != nsplit - 1) return;
    fence_acq_rel_gpu();

    // ---- the last CTA merges the nsplit partials: thread -> row tid >> 1, dims 32 * (tid & 1) .. +31 ----
    {
        const int r = tid >> 1, d0 = 32 * (tid & 1);
        const float* go = ws_o + static_cast<int64_t>(grp) * nsplit * PART_O + r * D + d0;
        const float* gml = ws_ml + static_cast<int64_t>(grp) * nsplit * PART_ML;
        float M = -INFINITY;
        for (int sp = 0; sp < nsplit; ++sp) M = fmaxf(M, __ldcg(gml + sp * PART_ML + r));
        float L = 0.f, o[32];
#pragma unroll
        for (int e = 0; e < 32; ++e) o[e] = 0.f;
        for (int sp = 0; sp < nsplit; ++sp) {
            const float m = __ldcg(gml + sp * PART_ML + r);
            if (m == -INFINITY) continue;
            const float f = exp2f(m - M);
            L += __ldcg(gml + sp * PART_ML + ROWS + r) * f;
            const float4* src = reinterpret_cast<const float4*>(go + static_cast<int64_t>(sp) * PART_O);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float4 v = __ldcg(src + e);
                o[4 * e] += v.x * f; o[4 * e + 1] += v.y * f; o[4 * e + 2] += v.z * f; o[4 * e + 3] += v.w * f;
            }
        }
        const float inv = v_scale / L;
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 32; ++e) { o[e] *= inv; ss += o[e] * o[e]; }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);   // the row's other half (tid ^ 1)
        const float rn = rsqrtf(ss * (1.0f / D) + eps);
        const int head = h * G + r / VL, tok = r % VL;
        const uint16_t* grow = qkv + static_cast<int64_t>(b * VL + tok) * stride + (HQ + 2 * HKV) * D + head * D + d0;
        uint16_t* orow = out + static_cast<int64_t>(b * VL + tok) * (HQ * D) + head * D + d0;
#pragma unroll
        for (int e = 0; e < 32; e += 2) {
            const uint32_t g2 = *reinterpret_cast<const uint32_t*>(grow + e);
            const float ga = bf16_to_f32(static_cast<uint16_t>(g2 & 0xffffu)), gb = bf16_to_f32(static_cast<uint16_t>(g2 >> 16));
            __nv_bfloat16 y0 = __float2bfloat16(o[e] * rn * (1.0f / (1.0f + expf(-ga))));
            __nv_bfloat16 y1 = __float2bfloat16(o[e + 1] * rn * (1.0f / (1.0f + expf(-gb))));
            *reinterpret_cast<uint32_t*>(orow + e) = static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&y0)) | (static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&y1)) << 16);
        }
    }
    __syncthreads();
    if (tid == 0) cnt[grp] = 0;
}

}  // namespace okc_vsplit

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

// ntiles 2 or 4 (keys per CTA = 64 * ntiles); nsplit = ceil((window + 7) / keys per CTA), from the config only.
void sliding_verify_split(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
                          torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale,
                          torch::Tensor rope_tab, torch::Tensor ws_o, torch::Tensor ws_ml, torch::Tensor cnt, torch::Tensor out,
                          int64_t HKV, int64_t page, int64_t window, int64_t rope, double qk_scale_sm_log2e, double eps,
                          int64_t ntiles) {
    using namespace okc_vsplit;
    const int B = static_cast<int>(seq_lens.size(0));
    const int max_pages = static_cast<int>(page_table.size(1));
    const int stride = static_cast<int>(qkv.size(-1));
    const int keys_per_cta = static_cast<int>(ntiles) * TILE;
    const int nsplit = (static_cast<int>(window) + VL - 1 + keys_per_cta - 1) / keys_per_cta;
    TORCH_CHECK(ws_o.numel() >= static_cast<int64_t>(B) * HKV * nsplit * PART_O, "sliding_verify_split: workspace too small");
    dim3 grid(static_cast<unsigned>(HKV), static_cast<unsigned>(B), static_cast<unsigned>(nsplit));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto kern, size_t smem) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        kern<<<grid, NTHREADS, smem, stream>>>(
            reinterpret_cast<const uint16_t*>(qkv.data_ptr()), cache_loc.data_ptr<int64_t>(),
            reinterpret_cast<uint8_t*>(k_cache.data_ptr()), reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
            page_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
            rope_tab.data_ptr<float>(), ws_o.data_ptr<float>(), ws_ml.data_ptr<float>(), cnt.data_ptr<int>(),
            reinterpret_cast<uint16_t*>(out.data_ptr()), static_cast<int>(HKV), max_pages, static_cast<int>(window), stride,
            static_cast<int>(rope), nsplit, static_cast<float>(qk_scale_sm_log2e), static_cast<float>(eps));
    };
    if (page == 1) { if (ntiles == 4) launch(sliding_verify_split_kernel<1, 4>, sizeof(Smem<4>)); else launch(sliding_verify_split_kernel<1, 2>, sizeof(Smem<2>)); }
    else if (page == 64) { if (ntiles == 4) launch(sliding_verify_split_kernel<64, 4>, sizeof(Smem<4>)); else launch(sliding_verify_split_kernel<64, 2>, sizeof(Smem<2>)); }
    else TORCH_CHECK(false, "sliding_verify_split: unsupported page size");
}
