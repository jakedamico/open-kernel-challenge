// okc muse_attention_decode: the full-context decode kernel (q_len 1, no window) for batch 16 and 32,
// our own sm_90a code (PLAN.md, cuda-decode; the research report's technique 7).
//
// One CTA = 256 threads: 4 consumer warps and a producer warpgroup of 4 warps. A CTA works through a
// list of segments (request b, KV-head pair pr, keys [ks, ke)); in the flat plan the batch's keys are
// concatenated (a SEGK-key gap after every request, so a boundary is charged to the CTA that crosses
// it) and CTA c takes the c-th equal share of 2 x SMs shares; in the split plan CTA (s, pr, b) takes
// keys [s kps, (s+1) kps) of one request.
//
// Producer: thread p copies 16-byte chunk (p & 7) of rows (p >> 3) + 16 j, j < 4, of each 64-key tile:
// 8 cp.async.cg per thread per tile (K and V, whole 128-byte rows of the head pair), page ids for the
// next tile loaded into registers before this tile's copies, rows at or past min(seq, ke) zero-filled,
// then cp.async.mbarrier.arrive.noinc on full[stage]; it waits empty[stage] before reusing a stage.
// Consumers: warp w owns KV head (w & 1) and keys [32 (w >> 1), +32) of the tile. QK^T is f16
// mma.sync m16n8k16 with the 8 query heads in rows 0..7 (rows 8..15 zero) and K converted from E4M3
// in registers (one 16-byte LDS per key per thread; the head's 64 dims are permuted consistently
// between Q and K so a thread's contiguous 16 bytes feed all four k16 steps). The softmax runs in the
// C layout (row max over 32 keys, exp2, running (m, l)). PV is the swapped product O^T = V^T P^T:
// A = V^T from four 8-byte LDS per 16 keys (two keys' bytes paired with prmt, then cvt to f16), B = P
// straight from the score registers, so every MMA output element is a real (head, dim) and the
// accumulator is 16 floats per thread. Queries are f16 with qk_scale x sm_scale x log2(e) x k_scale
// folded in, so scores are in log2 units.
// Merge: each warp adds O 2^m (vector atomics) and l 2^m into a workspace copy; after a consumer-only
// barrier thread 0 adds the segment's key count to the (request, pair) ticket with atom.acq_rel.gpu;
// the CTA that completes seq + 1 keys reads the copies (ld.global.cg), normalizes, applies
// RMSNorm x sigmoid(gate), stores bf16, and zeroes what it read plus the ticket, so the workspace is
// clean for the next replay. The new token's K/V rows (RMS norm, 1/scale, E4M3) are built by the
// segment that owns position seq, written to the cache, and patched into the tile in shared memory.
//
// Nothing here is sm_90a-only (mma.sync, cp.async, mbarrier, red.v4.f32), so the same source builds
// for sm_120 and runs on the RTX 5070 for correctness.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
// cuda/common (cuda-verify): the merge atomics, E4M3, ex2, mma.sync and shared-memory helpers. The line below must
// stay bare: cuda/common/build.py's embed() matches it to inline the header into the single-file submission.
#include "okc_portable.cuh"

namespace okcd {
using namespace okc;

constexpr int G = 8;                            // query heads per KV head
constexpr int D = 64;                           // head dim
constexpr int TILE = 64;                        // keys per tile
constexpr int ROWB = 128;                       // bytes per cache row per head pair (2 heads x 64 E4M3)
constexpr int TILE_BYTES = TILE * ROWB;         // one K or V tile, 8 KB
constexpr int STAGE_BYTES = 2 * TILE_BYTES;     // K tile then V tile
constexpr int NCONSUMER = 128;
constexpr int NPRODUCER = 128;
constexpr int NTHREADS = NCONSUMER + NPRODUCER;
constexpr int MAX_B = 32;                       // the flat plan scans the batch with one warp
constexpr int NEW_BYTES = 2 * ROWB;             // the new token's K row and V row (both heads)
constexpr int PLAN_BYTES = 4 * (3 * MAX_B + 8);
constexpr int MAX_STAGES = 4;

__host__ __device__ constexpr int smem_bytes(int stages) {
  return 1024 /* alignment slack */ + stages * STAGE_BYTES + 2 * MAX_STAGES * 8 + NEW_BYTES + PLAN_BYTES;
}

struct Params {
  const __nv_bfloat16* qkv;   // [B, stride]: q (HQ x 64) | k (HKV x 64) | v (HKV x 64) | gate (HQ x 64)
  const int64_t* cache_loc;   // [B]: the new token's flat cache row
  uint8_t* k_cache;           // [rows, HKV * 64] E4M3 bytes
  uint8_t* v_cache;
  const int32_t* page_table;  // [B, max_pages]
  const int32_t* seq_lens;    // [B]
  const float* k_scale;
  const float* v_scale;
  float* ws_o;                // [B * pairs][ncopy][16 heads][64]
  float* ws_l;                // [B * pairs][ncopy][16]
  int32_t* counters;          // [B * pairs]: keys merged so far
  __nv_bfloat16* out;         // [B, HQ * 64]
  int B, HKV, HQ, pairs, stride, max_pages;
  int lp, pmask;              // log2(page_size), page_size - 1
  int mode;                   // 0: grid (splits, pairs, B), kps keys per split; 1: flat, grid (nctas), equal shares
  int nctas, kps, segk, ncopy;
  int pf2;                    // 1: the producer loads page ids two tiles ahead (else one)
  float qscale;               // qk_scale_factor * sm_scale * log2(e); k_scale is applied in the kernel
  float eps;
  unsigned long long* dbg;    // optional: [2 * nctas] globaltimer at each CTA's start and end (null in production)
};

__device__ __forceinline__ unsigned long long globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// ---------------------------------------------------------------- PTX wrappers
// What okc_portable.cuh lacks: the mbarrier ring, cp.async with the mbarrier arrive, named barriers, an 8-byte
// shared load, the E4M3 pair unpack and the small packing helpers (asked of cuda-verify in Handoffs, Oct 30).
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}" ::"r"(a) : "memory");
}
__device__ __forceinline__ uint32_t mbar_try_wait(uint32_t a, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\nselp.u32 %0, 1, 0, P;\n}"
      : "=r"(ok)
      : "r"(a), "r"(parity)
      : "memory");
  return ok;
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  while (!mbar_try_wait(a, parity)) {
  }
}
__device__ __forceinline__ void cp_async_mbar_arrive_noinc(uint32_t a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
template <int ID, int N>
__device__ __forceinline__ void named_bar() {
  asm volatile("bar.sync %0, %1;" ::"n"(ID), "n"(N) : "memory");
}
// Both E4M3 pairs of a 32-bit word: a PTX unpack lets ptxas feed the high half to the conversion without
// a shift (24 fewer instructions per tile in the consumer loop).
__device__ __forceinline__ void cvt_e4m3x4_to_f16x2x2(uint32_t four, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}"
      : "=r"(lo), "=r"(hi)
      : "r"(four));
}
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {   // lo -> low byte
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ float bf16lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&b);
}

// Shared-memory swizzles (16-byte chunk c of row r). K: consumer thread (g, tig) reads chunk
// hk*4 + tig of rows ..., g, so a quarter-warp (two rows, four tig) must hit eight distinct chunk
// slots: flip bit 2 on odd rows. V: a half-warp reads 32-byte segments of rows 2 tig + const, so the
// segment index is XORed with the row's pair index.
__device__ __forceinline__ int swz_k(int r, int c) { return c ^ ((r & 1) << 2); }
__device__ __forceinline__ int swz_v(int r, int c) { return c ^ (((r >> 1) & 3) << 1); }

// ---------------------------------------------------------------- the kernel
template <int ST>
__global__ void __launch_bounds__(NTHREADS, 2) decode_kernel(const Params p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint8_t* stages = smem;                                                     // ST x [K | V]
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + ST * STAGE_BYTES);       // producer -> consumers
  uint64_t* empty = full + MAX_STAGES;                                          // consumers -> producer
  uint8_t* newkv = reinterpret_cast<uint8_t*>(empty + MAX_STAGES);             // [K row | V row] of the new token
  int32_t* plan = reinterpret_cast<int32_t*>(newkv + NEW_BYTES);
  int32_t* npre = plan;               // [MAX_B + 1] padded prefix sums (flat plan)
  int32_t* nk = npre + MAX_B + 1;     // [MAX_B] keys per request (seq + 1)
  int32_t* seqv = nk + MAX_B;         // [MAX_B] seq_lens
  int32_t* flag = seqv + MAX_B;       // the ticket's verdict

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int B = p.B, pairs = p.pairs;
  const int RS = p.HKV * D;           // bytes per cache row
  const int cta_id = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  if (p.dbg != nullptr && tid == 0) p.dbg[2 * cta_id] = globaltimer();

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mbar_init(smem_u32(full + s), NPRODUCER);   // every producer thread arrives (noinc) once per tile
      mbar_init(smem_u32(empty + s), 4);          // one arrive per consumer warp per tile
    }
  }
  if (p.mode == 1 && warp == 0) {
    int n = 0, pad = 0;
    if (lane < B) {
      n = p.seq_lens[lane] + 1;
      pad = n + p.segk;
    }
    int incl = pad;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    if (lane < B) {
      npre[lane] = incl - pad;
      nk[lane] = n;
      seqv[lane] = n - 1;
    }
    if (lane == 31) npre[B] = incl;
  }
  __syncthreads();

  // This CTA's segments: both roles walk the same list.
  int64_t lo = 0, hi = 0, Tp = 1;
  if (p.mode == 1) {
    Tp = npre[B];
    const int64_t total = Tp * pairs;
    lo = static_cast<int64_t>(blockIdx.x) * total / p.nctas;
    hi = static_cast<int64_t>(blockIdx.x + 1) * total / p.nctas;
  }
  auto walk = [&](auto&& body) {
    if (p.mode == 0) {
      const int b = blockIdx.z, pr = blockIdx.y;
      const int seq = p.seq_lens[b];
      const int n = seq + 1;
      const int ks = blockIdx.x * p.kps;
      const int ke = min(ks + p.kps, n);
      if (ks < ke) body(b, pr, ks, ke, seq, n);
      return;
    }
    for (int64_t pr = lo / Tp; pr * Tp < hi; ++pr) {
      const int64_t rlo = max(lo, pr * Tp) - pr * Tp, rhi = min(hi, (pr + 1) * Tp) - pr * Tp;
      for (int b = 0; b < B; ++b) {
        const int64_t s = max(rlo, static_cast<int64_t>(npre[b]));
        const int64_t e = min(rhi, static_cast<int64_t>(npre[b] + nk[b]));
        if (s < e) body(b, static_cast<int>(pr), static_cast<int>(s - npre[b]), static_cast<int>(e - npre[b]), seqv[b], nk[b]);
      }
    }
  };

  uint32_t x = 0;   // tiles issued or consumed by this CTA, across segments (ring position)

  if (warp >= 4) {
    // ============================================================ producer
    const int pt = tid - NCONSUMER;
    const int c = pt & 7;          // 16-byte chunk of the 128-byte row
    const int r0 = pt >> 3;        // rows r0 + 16 j
    walk([&](int b, int pr, int ks, int ke, int seq, int /*n*/) {
      const int32_t* tab = p.page_table + static_cast<int64_t>(b) * p.max_pages;
      const uint8_t* kb = p.k_cache + pr * ROWB + c * 16;
      const uint8_t* vb = p.v_cache + pr * ROWB + c * 16;
      const int cend = min(seq, ke);   // rows at or past it are zero-filled (the new token is patched in)
      const int ntiles = (ke - ks + TILE - 1) / TILE;
      const bool pf2 = p.pf2 != 0;
      int pg[4], pgn[4];               // page ids of the next tile, and of the one after when pf2
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int t = ks + r0 + 16 * j;
        pg[j] = (t < cend) ? tab[t >> p.lp] : 0;
        const int t2 = t + TILE;
        pgn[j] = (pf2 && t2 < cend) ? tab[t2 >> p.lp] : 0;
      }
      for (int i = 0; i < ntiles; ++i) {
        const int stage = x % ST;
        mbar_wait(smem_u32(empty + stage), ((x / ST) & 1) ^ 1);
        const uint32_t sk = smem_u32(stages + stage * STAGE_BYTES), sv = sk + TILE_BYTES;
        const int t0 = ks + i * TILE;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = r0 + 16 * j;
          const int t = t0 + r;
          const bool valid = t < cend;
          const int64_t row = (static_cast<int64_t>(pg[j]) << p.lp) + (t & p.pmask);
          const int64_t off = valid ? row * RS : 0;
          cp_async_16(sk + r * ROWB + (swz_k(r, c) << 4), kb + off, valid ? 16u : 0u);
          cp_async_16(sv + r * ROWB + (swz_v(r, c) << 4), vb + off, valid ? 16u : 0u);
        }
        if (pf2) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int t = t0 + 2 * TILE + r0 + 16 * j;
            pg[j] = pgn[j];
            pgn[j] = (t < cend) ? tab[t >> p.lp] : 0;
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int t = t0 + TILE + r0 + 16 * j;
            pg[j] = (t < cend) ? tab[t >> p.lp] : 0;
          }
        }
        cp_async_mbar_arrive_noinc(smem_u32(full + stage));
        ++x;
      }
    });
    return;
  }

  // ============================================================ consumers
  const int hk = warp & 1;         // KV head within the pair
  const int kh = warp >> 1;        // keys [32 kh, 32 kh + 32) of the tile
  const int g = lane >> 2, tig = lane & 3;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const uint32_t ZERO = 0u;

  walk([&](int b, int pr, int ks, int ke, int seq, int n) {
    // ---- queries: thread (g, tig) holds dims [16 tig, 16 tig + 16) of head g of KV head hk
    uint32_t qa[4], qb[4];
    {
      const int head = (2 * pr + hk) * G + g;
      const __nv_bfloat16* qrow = p.qkv + static_cast<int64_t>(b) * p.stride + head * D + 16 * tig;
      const uint4 w0 = *reinterpret_cast<const uint4*>(qrow);
      const uint4 w1 = *reinterpret_cast<const uint4*>(qrow + 8);
      const uint32_t w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
      float xq[16];
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        xq[2 * i] = bf16lo(w[i]);
        xq[2 * i + 1] = bf16hi(w[i]);
        ss += xq[2 * i] * xq[2 * i] + xq[2 * i + 1] * xq[2 * i + 1];
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / D) + p.eps) * p.qscale * kscale;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        qa[s] = pack_f16x2(xq[4 * s] * r, xq[4 * s + 1] * r);       // k = 2 tig, 2 tig + 1
        qb[s] = pack_f16x2(xq[4 * s + 2] * r, xq[4 * s + 3] * r);   // k = 2 tig + 8, 2 tig + 9
      }
    }
    // ---- the new token: the segment that reaches position seq builds, stores and later patches it
    const bool owner = ke > seq;
    if (owner) {
      const int64_t loc = p.cache_loc[b];
      const __nv_bfloat16* row = p.qkv + static_cast<int64_t>(b) * p.stride;
      const int hh = warp & 1;
      if (warp < 2) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(row + (p.HQ + 2 * pr + hh) * D + 2 * lane);
        const float k0 = bf16lo(w), k1 = bf16hi(w);
        float s2 = k0 * k0 + k1 * k1;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
        const float rk = rsqrtf(s2 * (1.f / D) + p.eps) / kscale;
        const uint16_t e = cvt_f32x2_to_e4m3x2(k0 * rk, k1 * rk);
        *reinterpret_cast<uint16_t*>(newkv + hh * 64 + 2 * lane) = e;
        *reinterpret_cast<uint16_t*>(p.k_cache + loc * RS + pr * ROWB + hh * 64 + 2 * lane) = e;
      } else {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(row + (p.HQ + p.HKV + 2 * pr + hh) * D + 2 * lane);
        const float iv = 1.f / vscale;
        const uint16_t e = cvt_f32x2_to_e4m3x2(bf16lo(w) * iv, bf16hi(w) * iv);
        *reinterpret_cast<uint16_t*>(newkv + ROWB + hh * 64 + 2 * lane) = e;
        *reinterpret_cast<uint16_t*>(p.v_cache + loc * RS + pr * ROWB + hh * 64 + 2 * lane) = e;
      }
      named_bar<1, NCONSUMER>();
    }

    float m = -INFINITY, l = 0.f;
    float O[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;
    const int ntiles = (ke - ks + TILE - 1) / TILE;
    const int kchunk = hk * 4 + tig;             // K: the thread's 16-byte chunk of its key
    const int vchunk = hk * 4 + (g >> 1);        // V: the chunk holding dims 8 g .. 8 g + 7
    const uint32_t voff = 8 * (g & 1);

    for (int i = 0; i < ntiles; ++i) {
      const int stage = x % ST;
      mbar_wait(smem_u32(full + stage), (x / ST) & 1);
      const uint32_t sk = smem_u32(stages + stage * STAGE_BYTES), sv = sk + TILE_BYTES;
      const int t0 = ks + i * TILE;
      if (owner && seq >= t0 && seq < t0 + TILE) {   // uniform across the consumer warps
        const int rr = seq - t0;
        if (tid < 16) {
          const int which = tid >> 3, cc = tid & 7;
          const uint4 v = *reinterpret_cast<const uint4*>(newkv + which * ROWB + cc * 16);
          const uint32_t dst = which ? (sv + rr * ROWB + (swz_v(rr, cc) << 4)) : (sk + rr * ROWB + (swz_k(rr, cc) << 4));
          sts_u128(dst, v);
        }
        named_bar<1, NCONSUMER>();
      }
      const int nvalid = min(TILE, ke - t0);

      // ---- QK^T: 4 n-tiles of 8 keys, 4 k16 steps each
      float sc[4][2];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int r = 32 * kh + 8 * nt + g;
        const uint4 w = lds_u128(sk + r * ROWB + (swz_k(r, kchunk) << 4));
        const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
        float cacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint32_t bb[2];
          cvt_e4m3x4_to_f16x2x2(ws[s], bb[0], bb[1]);
          const uint32_t aa[4] = {qa[s], ZERO, qb[s], ZERO};
          mma_m16n8k16_f16(cacc, aa, bb);
        }
        sc[nt][0] = cacc[0];
        sc[nt][1] = cacc[1];
      }
      if (nvalid < TILE) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            if (32 * kh + 8 * nt + 2 * tig + e >= nvalid) sc[nt][e] = -INFINITY;
          }
        }
      }
      // ---- online softmax over the warp's 32 keys (row = head g, shared by the 4 tig lanes)
      float mt = fmaxf(fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1])),
                       fmaxf(fmaxf(sc[2][0], sc[2][1]), fmaxf(sc[3][0], sc[3][1])));
      mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
      mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
      const float m_new = fmaxf(m, mt);
      const float m_safe = (m_new == -INFINITY) ? 0.f : m_new;
      const float alpha = ex2_approx(m - m_safe);
      float pv[4][2];
      float ps = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        pv[nt][0] = ex2_approx(sc[nt][0] - m_safe);
        pv[nt][1] = ex2_approx(sc[nt][1] - m_safe);
        ps += pv[nt][0] + pv[nt][1];
      }
      l = l * alpha + ps;
      m = m_new;
      if (!__all_sync(0xffffffffu, alpha == 1.f)) {
        const float aL = __shfl_sync(0xffffffffu, alpha, 8 * tig);        // head 2 tig
        const float aH = __shfl_sync(0xffffffffu, alpha, 8 * tig + 4);    // head 2 tig + 1
#pragma unroll
        for (int mt_ = 0; mt_ < 4; ++mt_) {
          O[mt_][0] *= aL;
          O[mt_][1] *= aH;
          O[mt_][2] *= aL;
          O[mt_][3] *= aH;
        }
      }
      // ---- PV, swapped: O^T[dims, heads] += V^T[dims, keys] P^T[keys, heads], two 16-key k-tiles
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const int ra = 32 * kh + 16 * kt + 2 * tig;   // rows ra, ra + 1, ra + 8, ra + 9
        const uint32_t sw = static_cast<uint32_t>(swz_v(ra, vchunk) << 4) + voff;   // same for the four rows
        const uint2 va = lds64(sv + ra * ROWB + sw);
        const uint2 vb = lds64(sv + (ra + 1) * ROWB + sw);
        const uint2 vc = lds64(sv + (ra + 8) * ROWB + sw);
        const uint2 vd = lds64(sv + (ra + 9) * ROWB + sw);
        const uint32_t b01 = pack_f16x2(pv[2 * kt][0], pv[2 * kt][1]);
        const uint32_t b23 = pack_f16x2(pv[2 * kt + 1][0], pv[2 * kt + 1][1]);
#pragma unroll
        for (int mt_ = 0; mt_ < 4; ++mt_) {
          const uint32_t sel = (mt_ & 1) ? 0x7362u : 0x5140u;
          const uint32_t wa = (mt_ < 2) ? va.x : va.y;
          const uint32_t wb = (mt_ < 2) ? vb.x : vb.y;
          const uint32_t wc = (mt_ < 2) ? vc.x : vc.y;
          const uint32_t wd = (mt_ < 2) ? vd.x : vd.y;
          const uint32_t t01 = prmt(wa, wb, sel), t45 = prmt(wc, wd, sel);
          uint32_t aa[4];
          cvt_e4m3x4_to_f16x2x2(t01, aa[0], aa[1]);
          cvt_e4m3x4_to_f16x2x2(t45, aa[2], aa[3]);
          const uint32_t bb[2] = {b01, b23};
          mma_m16n8k16_f16(O[mt_], aa, bb);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(empty + stage));
      ++x;
    }

    // ---- merge: O 2^m and l 2^m into workspace copy (blockIdx.x % ncopy) of the (request, pair) group
    const float f = (m == -INFINITY) ? 0.f : ex2_approx(fminf(m, 126.f));
    float lt = l + __shfl_xor_sync(0xffffffffu, l, 1);
    lt += __shfl_xor_sync(0xffffffffu, lt, 2);
    const int group = b * pairs + pr;
    const int copy = static_cast<int>(blockIdx.x) % p.ncopy;
    float* wsl = p.ws_l + (static_cast<int64_t>(group) * p.ncopy + copy) * 16;
    float* wso = p.ws_o + (static_cast<int64_t>(group) * p.ncopy + copy) * 1024;
    if (tig == 0) atomicAdd(wsl + hk * 8 + g, lt * f);
    const float fL = __shfl_sync(0xffffffffu, f, 8 * tig);
    const float fH = __shfl_sync(0xffffffffu, f, 8 * tig + 4);
    float* oL = wso + (hk * 8 + 2 * tig) * 64 + 8 * g;
    float* oH = oL + 64;
    red_add_f32x4(oL, O[0][0] * fL, O[0][2] * fL, O[1][0] * fL, O[1][2] * fL);
    red_add_f32x4(oL + 4, O[2][0] * fL, O[2][2] * fL, O[3][0] * fL, O[3][2] * fL);
    red_add_f32x4(oH, O[0][1] * fH, O[0][3] * fH, O[1][1] * fH, O[1][3] * fH);
    red_add_f32x4(oH + 4, O[2][1] * fH, O[2][3] * fH, O[3][1] * fH, O[3][3] * fH);
    named_bar<1, NCONSUMER>();
    if (tid == 0) {
      const int old = atom_add_acq_rel_gpu(p.counters + group, ke - ks);
      *flag = (old + (ke - ks) == n) ? 1 : 0;
    }
    named_bar<1, NCONSUMER>();
    if (*flag) {
      // ---- the last segment of this (request, pair): normalize, RMSNorm x sigmoid(gate), bf16
      fence_acq_rel_gpu();
      const int h = tid >> 3, d0 = (tid & 7) * 8;   // pair-local query head, dims d0 .. d0 + 7
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
      float lsum = 0.f;
      for (int cpy = 0; cpy < p.ncopy; ++cpy) {
        float* o = p.ws_o + (static_cast<int64_t>(group) * p.ncopy + cpy) * 1024 + h * 64 + d0;
        const float4 a = __ldcg(reinterpret_cast<const float4*>(o));
        const float4 bq = __ldcg(reinterpret_cast<const float4*>(o + 4));
        acc[0] += a.x; acc[1] += a.y; acc[2] += a.z; acc[3] += a.w;
        acc[4] += bq.x; acc[5] += bq.y; acc[6] += bq.z; acc[7] += bq.w;
        *reinterpret_cast<float4*>(o) = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(o + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        if ((tid & 7) == 0) {
          float* lp_ = p.ws_l + (static_cast<int64_t>(group) * p.ncopy + cpy) * 16 + h;
          lsum += __ldcg(lp_);
          *lp_ = 0.f;
        }
      }
      lsum = __shfl_sync(0xffffffffu, lsum, 0, 8);
      const float inv = vscale / fmaxf(lsum, 1e-30f);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[i] *= inv;
        ss += acc[i] * acc[i];
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rn = rsqrtf(ss * (1.f / D) + p.eps);
      const int qh = 16 * pr + h;
      const uint4 gw = *reinterpret_cast<const uint4*>(p.qkv + static_cast<int64_t>(b) * p.stride + (p.HQ + 2 * p.HKV) * D + qh * D + d0);
      const uint32_t gws[4] = {gw.x, gw.y, gw.z, gw.w};
      uint32_t ow[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float g0 = bf16lo(gws[i]), g1 = bf16hi(gws[i]);
        const float y0 = acc[2 * i] * rn / (1.f + __expf(-g0));
        const float y1 = acc[2 * i + 1] * rn / (1.f + __expf(-g1));
        ow[i] = pack_bf16x2(y0, y1);
      }
      *reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(b) * (p.HQ * D) + qh * D + d0) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
      if (tid == 0) p.counters[group] = 0;
    }
  });
  if (p.dbg != nullptr && tid == 0) p.dbg[2 * cta_id + 1] = globaltimer();
}

template <int ST>
void launch_st(const Params& p, dim3 grid, cudaStream_t stream) {
  const int smem = smem_bytes(ST);
  // Set every time (cheap): a per-module static flag can skip it after a different build of this module
  // registered a kernel of the same name in the same process (Oct 30: two first launches at 3 stages failed).
  cudaError_t e = cudaFuncSetAttribute(decode_kernel<ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  TORCH_CHECK(e == cudaSuccess, "decode: cudaFuncSetAttribute(", smem, " B): ", cudaGetErrorString(e));
  decode_kernel<ST><<<grid, NTHREADS, smem, stream>>>(p);
  e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "decode: launch (stages ", ST, ", ", smem, " B smem, grid ", grid.x, "x", grid.y, "x", grid.z,
              "): ", cudaGetErrorString(e));
}

}  // namespace okcd

// ---------------------------------------------------------------- host entry points (load_inline)
void decode_launch(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
                   torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale,
                   torch::Tensor ws_o, torch::Tensor ws_l, torch::Tensor counters, torch::Tensor out, int64_t B,
                   int64_t HKV, int64_t HQ, int64_t page, int64_t mode, int64_t nctas, int64_t kps, int64_t segk,
                   int64_t ncopy, double qscale, double eps, int64_t stages, int64_t pf2, int64_t dbg_ptr) {
  using namespace okcd;
  Params p;
  p.dbg = reinterpret_cast<unsigned long long*>(dbg_ptr);
  p.pf2 = static_cast<int>(pf2);
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int32_t>();
  p.seq_lens = seq_lens.data_ptr<int32_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.ws_o = ws_o.data_ptr<float>();
  p.ws_l = ws_l.data_ptr<float>();
  p.counters = counters.data_ptr<int32_t>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.B = static_cast<int>(B);
  p.HKV = static_cast<int>(HKV);
  p.HQ = static_cast<int>(HQ);
  p.pairs = static_cast<int>(HKV / 2);
  p.stride = static_cast<int>(qkv.stride(0));
  p.max_pages = static_cast<int>(page_table.size(1));
  int lp = 0;
  while ((1 << lp) < page) ++lp;
  p.lp = lp;
  p.pmask = static_cast<int>(page - 1);
  p.mode = static_cast<int>(mode);
  p.nctas = static_cast<int>(nctas);
  p.kps = static_cast<int>(kps);
  p.segk = static_cast<int>(segk);
  p.ncopy = static_cast<int>(ncopy);
  p.qscale = static_cast<float>(qscale);
  p.eps = static_cast<float>(eps);
  TORCH_CHECK(mode == 0 || B <= MAX_B, "flat plan: batch must be at most ", MAX_B);
  TORCH_CHECK((1 << lp) == page, "page size must be a power of two");
  const dim3 grid = (mode == 1) ? dim3(static_cast<unsigned>(nctas)) : dim3(static_cast<unsigned>(nctas), static_cast<unsigned>(p.pairs), static_cast<unsigned>(B));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (stages == 4) {
    launch_st<4>(p, grid, stream);
  } else if (stages == 2) {
    launch_st<2>(p, grid, stream);
  } else {
    launch_st<3>(p, grid, stream);
  }
}

int64_t decode_smem_bytes(int64_t stages) { return okcd::smem_bytes(static_cast<int>(stages)); }
