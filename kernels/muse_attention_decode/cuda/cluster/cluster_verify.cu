// cluster_verify.cu: the sliding-window verify step (q_len 8) in one launch, our own sm_90 code (the lead's cluster line,
// PLAN.md Handoffs, Oct 30 4:32 pm ET).
//
// Grid (C, HKV, B) in thread-block clusters of (C, 1, 1): one cluster per (request, KV head). The request's union window
// [max(0, seq - W + 1), seq + 8) is cut into 64-key tiles; CTA c of the cluster takes tiles [c T / C, (c + 1) T / C).
// 8 warps: warp w owns query rows of heads 2 (w & 3) and 2 (w & 3) + 1 (tokens 0..7) over the CTA's tiles of parity
// w >> 2; warps w and w + 4 combine in registers (a 64-thread named barrier); warps 4 and 5 also build the block's new
// K and V rows.
//   0. seq, the CTA's tiles and their page ids; then every load that needs nothing else (the scales, the query rows,
//      the new K/V rows, the RoPE frequencies, the gate values this CTA will finish).
//   1. Every tile's K and V rows at once (cp.async).
//   2. While they land: a CTA whose tiles reach the new positions builds the block's 8 new K and V rows of its head (RMS
//      norm, RoPE, / scale, E4M3) into shared memory and writes the rows it owns to the cache; every warp builds its 16
//      query rows (RMS norm, RoPE, E4M3 rounding as the reference rounds queries, then f16: exact) as mma.sync A
//      fragments. RoPE takes the reference's own fp32 angle pos * inv_freq, reduced by 2 pi (Cody-Waite), fast sincos.
//   3. One barrier, then one pass splices the new rows in and converts K and V to f16 rows (sm_90 has no native FP8
//      mma.sync: ptxas would upcast both operands at every FP8 MMA).
//   4. Per tile: S = Q K^T and O += P V on f16 mma.sync m16n8k16 (ldmatrix / ldmatrix.trans), the causal and window
//      masks only on edge tiles, an online softmax in registers (exp2 with the scale folded into one FFMA).
//   5. Each warp half pushes its partial rows (row max in log2 units, row sum, unnormalized O as f16) into the shared memory
//      of the CTA that finishes them (row R -> CTA R % C) with remote stores; one cluster barrier; each CTA finishes its
//      rows from local shared memory (a warp per row: merge the 2 C partials, normalize, RMS norm x sigmoid(gate), bf16
//      stores). No global workspace, atomics, tickets or zeroing, and no second barrier (nothing is read remotely).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace okc_cv {

constexpr int D = 64;                 // head dim
constexpr int G = 8;                  // query heads per KV head
constexpr int L = 8;                  // tokens per verify block
constexpr int ROWS = G * L;           // 64 query rows per KV head: row = head_in_group * 8 + token
constexpr int TILE = 64;              // keys per tile
constexpr int KT = TILE * D;          // bytes of one FP8 K or V tile (64-byte rows)
constexpr int FH = 72;                // f16 row in halves (64 + 8 pad: conflict-free ldmatrix)
constexpr int F16T = TILE * FH * 2;   // bytes of one f16 K or V tile
constexpr int PO = D + 4;             // fp32 partial row stride in floats
constexpr int NSET = 2;               // warp sets of 4 (64 rows each); set p takes the CTA's tiles p, p + NSET, ...
constexpr int NWARPS = 4 * NSET;
constexpr int NTHREADS = 32 * NWARPS;
constexpr int NCOPY = 256;            // threads that copy and convert tiles (key tid >> 2, 16-byte chunk tid & 3)
constexpr int MAXP = 8;               // merge rows per warp (C = 1 needs 8)
constexpr int RECV = 64 + 16;         // received partial rows: C slots (one per CTA) x ceil(64 / C) owned rows
constexpr int RH = D + 8;             // received f16 partial row stride in halves
constexpr int NEWK = 4, NEWV = 5;     // the warps that build the new K and V rows (set 1: fewer tiles)
constexpr int CB = 36;                // combine buffer floats per lane: O (32), m (2), l (2)

template <int NT>
struct Smem {
    alignas(128) uint8_t k8[NT][KT];      // FP8 landing tiles
    alignas(128) uint8_t v8[NT][KT];
    alignas(128) uint8_t k16[NT][F16T];
    alignas(128) uint8_t v16[NT][F16T];
    alignas(16) __half2 ro[RECV][RH / 2]; // partials the cluster pushed here: owned row k, slot s at k * 2 C + s (O, f16)
    float rm[RECV];                       // their row max, log2 units (-inf: no key)
    float rl[RECV];                       // their row sum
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
// cluster: the barrier (release/acquire), a peer's shared address, loads from it
__device__ __forceinline__ void cluster_sync_all() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t peer_addr(uint32_t local, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local), "r"(rank));
    return r;
}
__device__ __forceinline__ float ld_peer(uint32_t a) {
    float v;
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory");
    return v;
}
__device__ __forceinline__ float2 ld_peer2(uint32_t a) {
    float2 v;
    asm volatile("ld.shared::cluster.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory");
    return v;
}
__device__ __forceinline__ void st_peer(uint32_t a, float v) {
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(a), "f"(v) : "memory");
}
__device__ __forceinline__ void st_peer_u32(uint32_t a, uint32_t v) {
    asm volatile("st.shared::cluster.b32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ long long gtimer() {
    long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint32_t cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

#ifdef OKC_CV_PROF
// phase stamps (a profiling build only): okc_cv_prof[cta][k] = clock64 at phase k, thread 0 of each CTA
__device__ long long okc_cv_prof[1024][12];
#define CV_PROF(k) do { if (threadIdx.x == 0) { const int cta_ = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z); if (cta_ < 1024) okc_cv_prof[cta_][k] = clock64(); } } while (0)
#define CV_GT(k) do { if (threadIdx.x == 0) { const int cta_ = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z); if (cta_ < 1024) okc_cv_prof[cta_][k] = gtimer(); } } while (0)
#else
#define CV_PROF(k) do {} while (0)
#define CV_GT(k) do {} while (0)
#endif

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

template <int NT>
__global__ void __launch_bounds__(NTHREADS)
cluster_verify_kernel(const uint16_t* __restrict__ qkv,          // [B * 8, stride] bf16 bits
                      const int64_t* __restrict__ cache_loc,      // [B * 8] flat cache rows of the new tokens
                      uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,   // [rows, HKV, 64] E4M3
                      const int32_t* __restrict__ page_table, const int32_t* __restrict__ seq_lens,
                      const float* __restrict__ k_scale_p, const float* __restrict__ v_scale_p,
                      const float* __restrict__ inv_freq,         // [32] fp32, the reference's RoPE frequencies
                      uint16_t* __restrict__ out,                 // [B * 8, HQ * 64] bf16 bits
                      int HKV, int page, int max_pages, int window, int stride, int rope,
                      float sc_log2,                              // qk_scale_factor * sm_scale * log2(e)
                      float eps) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    Smem<NT>& S = *reinterpret_cast<Smem<NT>*>(smem_raw);
    const int C = static_cast<int>(gridDim.x);
    const int c = static_cast<int>(cluster_rank());
    const int h = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    static_assert(NSET == 2 && 2 * NT * KT >= 4 * CB * 32 * 4, "two warp sets; the combine buffer fits the FP8 tiles");
    const int rg = warp & 3, par = warp >> 2;              // row group, warp set
    const int HQ = HKV * G, RS = HKV * D;
    const uint16_t* tok = qkv + static_cast<int64_t>(b * L + g) * stride;   // this lane's token row

    // ---- 0. seq, this CTA's tiles and their page ids first (the copies wait on them) ----
    CV_GT(10);
    CV_PROF(0);
    const int seq = __ldg(seq_lens + b);
    const int end = seq + L;
    const int kstart = window ? max(0, seq - window + 1) : 0;
    const int T = (end - kstart + TILE - 1) / TILE;
    const int t_lo = (c * T) / C, t_hi = ((c + 1) * T) / C;
    const int nt = t_hi - t_lo;                                   // <= NT (the host's choice of C)
    const int key0 = kstart + t_lo * TILE;
    const int key1 = min(kstart + t_hi * TILE, end);
    const bool has_new = key1 > seq;
    const int32_t* table_b = page_table + static_cast<int64_t>(b) * max_pages;
    const int kk = tid >> 2, ch = tid & 3;                        // copies: key tid >> 2, 16-byte chunk tid & 3
    int64_t rows[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        const int t = key0 + i * TILE + kk;
        rows[i] = 0;
        if (i < nt && t < seq && tid < NCOPY) rows[i] = (page == 1) ? static_cast<int64_t>(__ldg(table_b + t))
                                                     : static_cast<int64_t>(__ldg(table_b + t / page)) * page + (t % page);
    }

    // ---- then every load that needs nothing else: the scales, the query rows, the new K/V rows (warp 0), the RoPE
    // frequencies, the gate values this CTA will finish (merge rows c + C k, k = warp, warp + 8, ...: dims 2 lane) ----
    const float k_scale = __ldg(k_scale_p), v_scale = __ldg(v_scale_p);
    uint32_t qraw[2][8];
    load16_raw(tok + (h * G + 2 * rg) * D, q, qraw[0]);
    load16_raw(tok + (h * G + 2 * rg + 1) * D, q, qraw[1]);
    uint32_t nraw[8];   // warp NEWK: this lane's new K row dims; warp NEWV: its new V row dims
    if (warp == NEWK) load16_raw(tok + (HQ + h) * D, q, nraw);
    if (warp == NEWV) load16_raw(tok + (HQ + HKV + h) * D, q, nraw);
    float invf[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) invf[k] = rope ? __ldg(inv_freq + 8 * (k >> 1) + 4 * (k & 1) + q) : 0.f;
    const int nrows = (ROWS - c + C - 1) / C;
    uint32_t gate[MAXP];
#pragma unroll
    for (int p = 0; p < MAXP; ++p) {
        const int k = warp + NWARPS * p;
        gate[p] = 0u;
        if (k < nrows) {
            const int R = c + C * k;
            gate[p] = __ldg(reinterpret_cast<const uint32_t*>(qkv + static_cast<int64_t>(b * L + R % L) * stride +
                                                               (HQ + 2 * HKV) * D + (h * G + R / L) * D + 2 * lane));
        }
    }
    const float sc = sc_log2 * k_scale;

    // ---- 1. every tile's K and V rows at once ----
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (i >= nt || tid >= NCOPY) break;
        const int t = key0 + i * TILE + kk;
        const uint32_t kd = smem_u32(S.k8[i]) + kk * D + 16 * ch;
        const uint32_t vd = smem_u32(S.v8[i]) + kk * D + 16 * ch;
        if (t < seq) {
            cp_async_16(kd, k_cache + rows[i] * RS + h * D + 16 * ch);
            cp_async_16(vd, v_cache + rows[i] * RS + h * D + 16 * ch);
        } else {   // a new position (spliced in below) or past the block: zeros
            sts128(kd, make_uint4(0u, 0u, 0u, 0u));
            sts128(vd, make_uint4(0u, 0u, 0u, 0u));
        }
    }
    cp_async_commit();
    CV_PROF(1);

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

    // ---- 2b. query rows: lane rows g (head 2 rg, token g) and g + 8 (head 2 rg + 1, token g), f16 A fragments of the
    // E4M3-rounded values: qa[s] covers dims 16 s .. 16 s + 15 ----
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

    CV_PROF(2);
    cp_async_wait_all();
    __syncthreads();
    CV_PROF(3);

    // ---- 3. splice the new rows, K and V to f16 rows (every tile, one pass) ----
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (i >= nt || tid >= NCOPY) break;
        const int t = key0 + i * TILE + kk;
        uint4 ka, va;
        if (t >= seq && t < end) {
            ka = *reinterpret_cast<const uint4*>(S.knew[t - seq] + 16 * ch);
            va = *reinterpret_cast<const uint4*>(S.vnew[t - seq] + 16 * ch);
        } else {
            ka = lds128(smem_u32(S.k8[i]) + kk * D + 16 * ch);
            va = lds128(smem_u32(S.v8[i]) + kk * D + 16 * ch);
        }
        const uint32_t kd = smem_u32(S.k16[i]) + (kk * FH + 16 * ch) * 2;
        const uint32_t vd = smem_u32(S.v16[i]) + (kk * FH + 16 * ch) * 2;
        sts128(kd, f16x8_of_e4m3x8(ka.x, ka.y));
        sts128(kd + 16, f16x8_of_e4m3x8(ka.z, ka.w));
        sts128(vd, f16x8_of_e4m3x8(va.x, va.y));
        sts128(vd + 16, f16x8_of_e4m3x8(va.z, va.w));
    }
    __syncthreads();
    CV_PROF(4);

    // ---- 4. this warp's tiles (parity par): online softmax over its keys ----
    float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.f, 0.f};
    float acc[8][4];
#pragma unroll
    for (int jn = 0; jn < 8; ++jn) acc[jn][0] = acc[jn][1] = acc[jn][2] = acc[jn][3] = 0.f;
    const int pos_j = seq + g;
    const int lo_j = window ? pos_j - window + 1 : 0;
    const int mi = lane >> 3, r8 = lane & 7;
#pragma unroll
    for (int i0 = 0; i0 < NT; i0 += NSET) {
        const int i = i0 + par;
        if (i >= nt) break;
        const int tb = key0 + i * TILE;
        const uint32_t kt = smem_u32(S.k16[i]), vt = smem_u32(S.v16[i]);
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
                    const int t = tb + 8 * jn + 2 * q + e;
                    if (t > pos_j || t < lo_j) { s[jn][e] = -INFINITY; s[jn][2 + e] = -INFINITY; }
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
    CV_PROF(5);

    // ---- 5a. warps w + 4 hand their state to warps w over the dead FP8 tiles (lane-major: no bank conflicts) and a
    // 64-thread barrier; warps w combine and push the CTA's partial rows (row max in log2 units, row sum, O as f16) into
    // the shared memory of the CTA that finishes them (row R -> CTA R % C, owned row R / C, slot c) ----
    float* cb = reinterpret_cast<float*>(&S.k8[0][0]) + rg * (CB * 32) + lane;   // [rg][CB][32 lanes]
    if (par == 1) {
#pragma unroll
        for (int jn = 0; jn < 8; ++jn)
#pragma unroll
            for (int e = 0; e < 4; ++e) cb[(4 * jn + e) * 32] = acc[jn][e];
        cb[32 * 32] = m_run[0]; cb[33 * 32] = m_run[1];
        cb[34 * 32] = l_run[0]; cb[35 * 32] = l_run[1];
    }
    named_bar(1 + rg, 64);
    if (par == 0) {
        float a0[2], a1[2];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const float m1 = cb[(32 + rr) * 32], mn = fmaxf(m_run[rr], m1);
            const float of = (mn == -INFINITY) ? 0.f : mn * sc;
            a0[rr] = ex2(fmaf(m_run[rr], sc, -of));
            a1[rr] = ex2(fmaf(m1, sc, -of));
            l_run[rr] = fmaf(l_run[rr], a0[rr], cb[(34 + rr) * 32] * a1[rr]);
            m_run[rr] = mn;
        }
#pragma unroll
        for (int jn = 0; jn < 8; ++jn)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[jn][e] = fmaf(acc[jn][e], a0[e >> 1], cb[(4 * jn + e) * 32] * a1[e >> 1]);
        const int NSL = C;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int R = (2 * rg + rr) * L + g;
            const uint32_t owner = static_cast<uint32_t>(R % C);
            const int idx = (R / C) * NSL + c;
            const float l = quad_sum(l_run[rr]);
            if (q == 0) {
                st_peer(peer_addr(smem_u32(&S.rm[idx]), owner), (m_run[rr] == -INFINITY) ? -INFINITY : m_run[rr] * sc);
                st_peer(peer_addr(smem_u32(&S.rl[idx]), owner), l);
            }
            const uint32_t dst = peer_addr(smem_u32(&S.ro[idx][q]), owner);
#pragma unroll
            for (int jn = 0; jn < 8; ++jn) st_peer_u32(dst + 16 * jn, pack_f16x2(acc[jn][2 * rr], acc[jn][2 * rr + 1]));
        }
    }
    CV_PROF(6);
    cluster_sync_all();   // every push has landed; no CTA touches a peer after this, so none waits to exit
    CV_PROF(7);

    // ---- 5b. finish the owned rows from local shared memory: warp -> owned rows k = warp, warp + 8, ...; lane -> dims
    // 2 lane, 2 lane + 1 ----
#pragma unroll
    for (int p = 0; p < MAXP; ++p) {
        const int k = warp + NWARPS * p;
        if (k >= nrows) break;
        const int R = c + C * k;
        const int NS = C;
        const int base = k * NS;
        const float ma = (lane < NS) ? S.rm[base + lane] : -INFINITY;            // slots lane and lane + 32
        const float la = (lane < NS) ? S.rl[base + lane] : 0.f;
        const float mb = (lane + 32 < NS) ? S.rm[base + lane + 32] : -INFINITY;
        const float lb = (lane + 32 < NS) ? S.rl[base + lane + 32] : 0.f;
        const float M = warp_max(fmaxf(ma, mb));
        const float wa = (ma == -INFINITY) ? 0.f : ex2(ma - M);
        const float wb = (mb == -INFINITY) ? 0.f : ex2(mb - M);
        const float Ls = warp_sum(wa * la + wb * lb);
        float ox = 0.f, oy = 0.f;
#pragma unroll
        for (int s2 = 0; s2 < 64; ++s2) {
            if (s2 >= 32 && 32 >= NS) break;                       // warp-uniform
            const float ws = __shfl_sync(0xffffffffu, s2 < 32 ? wa : wb, s2 & 31);   // 0 past the slots
            const float2 v = (s2 < NS) ? __half22float2(S.ro[base + s2][lane]) : make_float2(0.f, 0.f);
            ox = fmaf(ws, v.x, ox);
            oy = fmaf(ws, v.y, oy);
        }
        const float inv = __fdividef(v_scale, Ls);
        ox *= inv;
        oy *= inv;
        const float rn = rsqrtf(warp_sum(ox * ox + oy * oy) * (1.0f / D) + eps);
        const uint32_t gt = gate[p];
        const float s0 = __fdividef(rn, 1.0f + __expf(-bf16f(gt & 0xffffu)));
        const float s1 = __fdividef(rn, 1.0f + __expf(-bf16f(gt >> 16)));
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(b * L + R % L) * (HQ * D) + (h * G + R / L) * D + 2 * lane) =
            __floats2bfloat162_rn(ox * s0, oy * s1);
    }
    CV_PROF(8);
    CV_PROF(9);
    CV_GT(11);
}

}  // namespace okc_cv

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

// C CTAs per cluster (1..16), nt = tiles per CTA the template is built for (3 or 5; the caller picks the smallest with
// nt * C >= ceil((window + 7) / 64)). Sliding-window verify steps only (q_len 8, 8 query heads per KV head).
void cluster_verify(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
                    torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale,
                    torch::Tensor inv_freq, torch::Tensor out, int64_t HKV, int64_t page, int64_t window, int64_t rope,
                    int64_t C, int64_t nt, double sc_log2, double eps) {
    using namespace okc_cv;
    const int B = static_cast<int>(seq_lens.size(0));
    const int max_pages = static_cast<int>(page_table.size(1));
    const int stride = static_cast<int>(qkv.size(-1));
    TORCH_CHECK(C >= 1 && C <= 16 && C * ((ROWS + C - 1) / C) <= RECV, "cluster_verify: cluster size");
    TORCH_CHECK(window > 0 && static_cast<int64_t>(nt) * C * TILE >= window + L - 1, "cluster_verify: tiles do not cover the window");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto kern, size_t smem) {
        TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) == cudaSuccess,
                    "cluster_verify: shared memory attribute");
        if (C > 8)
            TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess,
                        "cluster_verify: non-portable cluster attribute");
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(static_cast<unsigned>(C), static_cast<unsigned>(HKV), static_cast<unsigned>(B));
        cfg.blockDim = dim3(NTHREADS);
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = static_cast<unsigned>(C);
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        const cudaError_t err = cudaLaunchKernelEx(
            &cfg, kern, reinterpret_cast<const uint16_t*>(qkv.data_ptr()), cache_loc.data_ptr<int64_t>(),
            reinterpret_cast<uint8_t*>(k_cache.data_ptr()), reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
            page_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
            inv_freq.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), static_cast<int>(HKV),
            static_cast<int>(page), max_pages, static_cast<int>(window), stride, static_cast<int>(rope),
            static_cast<float>(sc_log2), static_cast<float>(eps));
        TORCH_CHECK(err == cudaSuccess, "cluster_verify: launch failed (C=", C, ", nt=", nt, ", smem=", smem, "): ",
                    cudaGetErrorString(err));
    };
    if (nt == 3) launch(cluster_verify_kernel<3>, sizeof(Smem<3>));
    else if (nt == 5) launch(cluster_verify_kernel<5>, sizeof(Smem<5>));
    else TORCH_CHECK(false, "cluster_verify: nt must be 3 or 5");
}

// the profiling build's phase stamps [1024, 12] (int64 clock64), empty otherwise
torch::Tensor cluster_prof() {
#ifdef OKC_CV_PROF
    auto t = torch::empty({1024, 12}, torch::dtype(torch::kInt64));
    TORCH_CHECK(cudaMemcpyFromSymbol(t.data_ptr(), okc_cv::okc_cv_prof, sizeof(okc_cv::okc_cv_prof)) == cudaSuccess, "cluster_prof");
    return t;
#else
    return torch::empty({0}, torch::dtype(torch::kInt64));
#endif
}
