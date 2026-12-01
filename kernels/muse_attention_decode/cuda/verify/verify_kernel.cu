// okc muse_attention_decode: sm_90a verify kernel (q_len 8, full-attention layers), version 1.
//
// One CTA = 384 threads: two consumer warpgroups (one per KV head of a head pair; its 64 rows are
// 8 tokens x 8 query heads) and one producer warpgroup that gathers 64-key tiles of whole 128-byte
// K and V rows (both heads) with 16-byte cp.async into an ST-stage mbarrier ring, page ids fetched
// one tile ahead in registers. The consumers run QK^T as two FP8 wgmma (m64n64k32, Q and K read from
// shared memory through 128-byte-swizzle descriptors), a softmax with a lazy per-row offset
// (P = 2^(x - off) <= 256 in E4M3, overflow caught on the packed bytes and fixed by a rescale), a
// per-tile V^T built with ldmatrix.trans + byte permutes + stmatrix in the key order P's registers
// already have, and PV as two FP8 wgmma (m64n72k32) whose eight extra ones-rows return the row sums.
// Splits merge in an absolute frame (O 2^off, l 2^off) with vector atomics into a workspace; the
// last-arriving warpgroup per (request, KV head), by a key-counting ticket, normalizes, applies
// RMSNorm x sigmoid(gate), writes bf16 and zeroes what it read, so the workspace and counters are
// clean for the next call. The new tokens' K/V rows are computed by every segment that attends them
// (bit-identical), written to the cache by the segment that owns their positions, and patched into
// the tile in shared memory. Nothing is in flight across a tile boundary (ptxas C7515).
//
// Design: reports/H200 attention decode techniques.md, technique 6 (the public 2.6x design); this
// file is our own implementation of it. The Hopper blocks come from cuda/common/okc_hopper.cuh.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "okc_hopper.cuh"

namespace okcv {
using namespace okc;

constexpr int L = 8;            // q_len
constexpr int G = 8;            // query heads per KV head
constexpr int D = 64;           // head dim
constexpr int TILE = 64;        // keys per tile
constexpr int ROWB = 128;       // bytes per cache row per head pair (2 heads x 64 E4M3)
constexpr int STAGE_BYTES = 2 * TILE * ROWB;   // K tile then V tile
constexpr int VT_ROWS = 72;                    // 64 dims + 8 ones rows
constexpr int VT_BYTES = VT_ROWS * ROWB;       // both heads side by side, 128-byte rows
constexpr int Q_BYTES = 64 * ROWB;             // 64 rows x (head 0 | head 1)
constexpr int NEW_BYTES = 2 * 2 * L * D;       // [head][k, v][8 tokens][64 B]
constexpr int MISC_BYTES = 64;
constexpr int NCONSUMER = 256;
constexpr int NPRODUCER = 128;
constexpr int NTHREADS = NCONSUMER + NPRODUCER;
constexpr int PRODUCER_REGS = 32;
constexpr int CONSUMER_REGS = 104;   // (80 x 384 - 32 x 128) / 256 under __launch_bounds__(384, 2)

// Compile-time knobs for A/B builds (cuda_verify.py passes them from OKC_VERIFY_FLAGS):
#ifndef OKC_IDLEAD
#define OKC_IDLEAD 1      // page-id tiles kept in flight ahead of the producer's copies (2 measured equal on the box)
#endif
#ifndef OKC_LAZY_MAX
#define OKC_LAZY_MAX 0    // 1: the first tile fixes each row's offset, an overflow check on the packed bytes and a recompute
#endif                    // move it; 0: the running row max every tile (ALU pipe), one exponential pass
#ifndef OKC_S16
#define OKC_S16 0         // 1: QK^T accumulates in f16 (16 registers of f16x2); the max, the scale and the exponential run
#endif                    // on f16x2 pairs and P converts straight from f16x2 (running max only)
static_assert(!(OKC_S16 && OKC_LAZY_MAX), "OKC_S16 is written for the running-max softmax");
#ifndef OKC_EMPTY_HINT_NS
#define OKC_EMPTY_HINT_NS 1000   // the producer's wait for a free ring slot sleeps about this long between polls (its spin
#endif                           // was 20 percent of all stall samples on b32: the ring is full, the consumers are the limit)
// Measured and removed (Oct 29, 11 pm ET, box): issuing the next tile's QK^T right after this tile's PV, and issuing
// the first PV half under the second half's exponentials: correct, 149.9 / 273.4 us against 147.9 / 269.2 without.

__host__ __device__ constexpr int smem_bytes(int stages) {
  return 1024 /* alignment slack */ + stages * STAGE_BYTES + 2 * VT_BYTES + Q_BYTES + NEW_BYTES + 2 * stages * 8 + MISC_BYTES;
}

struct Params {
  const __nv_bfloat16* qkv;   // [T, stride]
  const int64_t* cache_loc;   // [T]
  uint8_t* k_cache;           // [rows, HKV * 64] E4M3 bytes
  uint8_t* v_cache;
  const int32_t* page_table;  // [B, max_pages]
  const int32_t* seq_lens;    // [B]
  const float* k_scale;
  const float* v_scale;
  float* ws_o;                // [B * HKV * 64 rows, 64]
  float* ws_l;                // [B * HKV * 64]
  int32_t* counters;          // [B * HKV]
  __nv_bfloat16* out;         // [T, HQ * 64]
  int B, HKV, HQ, stride, max_pages, page;
  int window;                 // 0: a full-attention layer; else the sliding window (2048): keys > pos - window, with RoPE
  float rope_theta;
  const float* inv_freq;      // [32] fp32, 1 / theta^(2 pair / 64) as torch computes it (sliding layers)
  int kps;                    // mode 0: keys per split (a multiple of 64)
  int mode;                   // 0: grid (splits, pairs, B); 1: flat, grid (nctas, pairs, 1), equal key shares
  int nctas;
  int ncopy;                  // workspace copies per (request, head): CTA x adds into copy x % ncopy (batch-1 contention)
  float ssc;                  // qk_scale_factor * sm_scale * log2(e); k_scale is applied in the kernel
  float eps;
};

__device__ __forceinline__ void wg_bar(int hl) {   // the 128 threads of consumer warpgroup hl (0 or 1)
  if (hl == 0) named_bar_sync<1, 128>(); else named_bar_sync<2, 128>();
}

// ---------------------------------------------------------------- segments
// A CTA's work is a list of segments (request b, keys [start, end) of that request). Mode 0 has
// exactly one; mode 1 (flat) shares all requests' keys equally among the CTAs.
// The first key a request's rows can see: 0 on a full layer, max(0, seq - (window - 1)) on a sliding one (token j
// sees keys > seq + j - window; the union over the block starts at j = 0).
// WIN is a compile-time flag: full-layer instances (WIN false) carry none of the sliding-window code.
template <bool WIN>
__device__ __forceinline__ int win_start(const Params& P, int seq) {
  return (WIN && P.window > 0) ? max(0, seq - (P.window - 1)) : 0;
}

template <bool WIN>
__device__ __forceinline__ void flat_range(const Params& P, int c, int& lo, int& hi) {
  // Total keys over the batch (each request's range, seq + L - win_start); CTA c takes [c T / n, (c + 1) T / n).
  long long T = 0;
  for (int b = 0; b < P.B; ++b) {
    const int seq = __ldg(P.seq_lens + b);
    T += seq + L - win_start<WIN>(P, seq);
  }
  lo = static_cast<int>((T * c) / P.nctas);
  hi = static_cast<int>((T * (c + 1)) / P.nctas);
}

// ---------------------------------------------------------------- producer
template <int ST, bool PAGE1>
__device__ __forceinline__ void producer_segment(const Params& P, int b, int start, int end, int seq, int pair, int p,
                                                 uint32_t s_stage, uint32_t s_full, uint32_t s_empty, int& gx) {
  const int r = p >> 3, ch = p & 7;
  const int cache_end = min(end, seq);                 // rows at or past seq are not in the cache yet
  const int32_t* table = P.page_table + static_cast<size_t>(b) * P.max_pages;
  const size_t row_bytes = static_cast<size_t>(P.HKV) * D;
  const uint8_t* kbase = P.k_cache + pair * ROWB + ch * 16;
  const uint8_t* vbase = P.v_cache + pair * ROWB + ch * 16;
  const int ntiles = (end - start + TILE - 1) / TILE;
  auto load_ids = [&](int t0, int32_t (&ids)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int key = t0 + 16 * i + r;
      ids[i] = (key < cache_end) ? __ldg(table + (PAGE1 ? key : key / P.page)) : -1;
    }
  };
  // Page ids OKC_IDLEAD tiles ahead in registers (ids[0] is this tile's, ids[k] tile x + k's); the loads for tile
  // x + OKC_IDLEAD go out before this tile's copies, so a page-id load has OKC_IDLEAD tiles of copy issue to land in.
  int32_t ids[OKC_IDLEAD + 1][4];
#pragma unroll
  for (int k = 0; k < OKC_IDLEAD; ++k) {
    if (k < ntiles) load_ids(start + k * TILE, ids[k]);
  }
  for (int x = 0; x < ntiles; ++x, ++gx) {
    const int stage = gx % ST;   // not a mask: ST may be 3
    const int t0 = start + x * TILE;
    if (x + OKC_IDLEAD < ntiles) load_ids(t0 + OKC_IDLEAD * TILE, ids[OKC_IDLEAD]);
    if (gx >= ST) mbar_wait_hint(s_empty + stage * 8, ((gx / ST) - 1) & 1, OKC_EMPTY_HINT_NS);
    const uint32_t sK = s_stage + stage * STAGE_BYTES;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int key = t0 + 16 * i + r;
      const int32_t pg = ids[0][i];
      const bool valid = pg >= 0;
      size_t row = 0;
      if (valid) row = PAGE1 ? static_cast<size_t>(pg) : static_cast<size_t>(pg) * P.page + (key % P.page);
      const size_t off = row * row_bytes;
      const uint32_t dst = sK + sw128(16 * i + r, ch);
      cp_async_16_zfill(dst, valid ? kbase + off : kbase, valid);
      cp_async_16_zfill(dst + TILE * ROWB, valid ? vbase + off : vbase, valid);
    }
    cp_async_mbar_arrive_noinc(s_full + stage * 8);
#pragma unroll
    for (int k = 0; k < OKC_IDLEAD; ++k) {
#pragma unroll
      for (int i = 0; i < 4; ++i) ids[k][i] = ids[k + 1][i];
    }
  }
}

// ---------------------------------------------------------------- consumer pieces
// The thread's two accumulator rows: r0 = 16 warp + lane / 4 (token 2 warp, query head lane / 4) and r1 = r0 + 8
// (token 2 warp + 1, the same head). Row r of the 64-row tile is token r / 8, head r % 8.

// Q rows of KV head h (hl = its index within the pair): scaleless RMS norm, E4M3, into the Q tile's half hl
// (chunks 4hl..4hl+3).
template <bool WIN>
__device__ __forceinline__ void load_q(const Params& P, int b, int h, int hl, int ct, uint32_t s_q, int seq) {
  const int row = ct >> 1, half = ct & 1;
  const int j = row >> 3, g = row & 7;
  const __nv_bfloat16* src = P.qkv + static_cast<size_t>(b * L + j) * P.stride + (h * G + g) * D + half * 32;
  float x[32];
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4 u = __ldg(s4 + i);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = __bfloat1622float2(b2[k]);
      x[8 * i + 2 * k] = f.x;
      x[8 * i + 2 * k + 1] = f.y;
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  const float rn = rsqrtf(ss * (1.f / D) + P.eps);
  if (WIN && P.window > 0) {   // sliding layer: RoPE at position seq + j on the raw pairs (the norm is a scalar, applied below)
    const int pos = seq + j;
#pragma unroll
    for (int p = 0; p < 16; ++p) {
      float c, s;
      rope_cos_sin(pos, __ldg(P.inv_freq + 16 * half + p), c, s);
      const float e = x[2 * p], o = x[2 * p + 1];
      x[2 * p] = e * c - o * s;
      x[2 * p + 1] = e * s + o * c;
    }
  }
  uint32_t w[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) w[i] = pack_e4m3x4(x[4 * i] * rn, x[4 * i + 1] * rn, x[4 * i + 2] * rn, x[4 * i + 3] * rn);
  sts_u128(s_q + sw128(row, 4 * hl + 2 * half), make_uint4(w[0], w[1], w[2], w[3]));
  sts_u128(s_q + sw128(row, 4 * hl + 2 * half + 1), make_uint4(w[4], w[5], w[6], w[7]));
}

// The block's new K/V rows of head h (positions seq .. seq + 7): RMS-normed key / k_scale, value / v_scale,
// E4M3, kept in shared memory for the tile patch; the segment owning a position writes its cache row.
template <bool WIN>
__device__ __forceinline__ void new_tokens(const Params& P, int b, int h, int hl, int ct, int start, int end, int seq,
                                           uint32_t s_new, float k_scale, float v_scale) {
  const int jn = ct >> 4, part = ct & 15;   // token, 4-dim slice
  const int tok = b * L + jn;
  const __nv_bfloat16* kp = P.qkv + static_cast<size_t>(tok) * P.stride + (P.HQ + h) * D + 4 * part;
  const __nv_bfloat16* vp = kp + P.HKV * D;
  uint2 ku = __ldg(reinterpret_cast<const uint2*>(kp));
  uint2 vu = __ldg(reinterpret_cast<const uint2*>(vp));
  const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
  const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vu);
  float2 k01 = __bfloat1622float2(k2[0]), k23 = __bfloat1622float2(k2[1]);
  float2 v01 = __bfloat1622float2(v2[0]), v23 = __bfloat1622float2(v2[1]);
  float ss = k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y;
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  const float rk = rsqrtf(ss * (1.f / D) + P.eps) / k_scale;
  const float rv = 1.f / v_scale;
  const int pos = seq + jn;
  if (WIN && P.window > 0) {   // sliding layer: RoPE on the key's two pairs (dims 4 part .. 4 part + 3) at its position
    float c0, s0, c1, s1;
    rope_cos_sin(pos, __ldg(P.inv_freq + 2 * part), c0, s0);
    rope_cos_sin(pos, __ldg(P.inv_freq + 2 * part + 1), c1, s1);
    k01 = make_float2(k01.x * c0 - k01.y * s0, k01.x * s0 + k01.y * c0);
    k23 = make_float2(k23.x * c1 - k23.y * s1, k23.x * s1 + k23.y * c1);
  }
  const uint32_t kq = pack_e4m3x4(k01.x * rk, k01.y * rk, k23.x * rk, k23.y * rk);
  const uint32_t vq = pack_e4m3x4(v01.x * rv, v01.y * rv, v23.x * rv, v23.y * rv);
  const uint32_t sk = s_new + hl * (2 * L * D) + jn * D + 4 * part;
  sts_u32(sk, kq);
  sts_u32(sk + L * D, vq);
  if (pos >= start && pos < end) {
    const size_t loc = static_cast<size_t>(__ldg(P.cache_loc + tok));
    const size_t off = loc * (static_cast<size_t>(P.HKV) * D) + h * D + 4 * part;
    *reinterpret_cast<uint32_t*>(P.k_cache + off) = kq;
    *reinterpret_cast<uint32_t*>(P.v_cache + off) = vq;
  }
}

// V^T of head hl for this tile: 64-byte key runs in P's permuted key order (k = 32 s + 16 hh + 4 c + 2 jhi + b holds
// key 8 (4 s + 2 hh + jhi) + 2 c + b), into chunks 4hl..4hl+3 of the 128-byte rows of the vt buffer. Warp w handles
// dims 16 w .. 16 w + 15. The rows are dims in a permuted order: ldmatrix.trans hands each lane group a pair of
// consecutive dims, so a stmatrix matrix holds dims of one parity (stride 2), whose rows would share swizzle slots
// (a 2-way bank conflict on every store); row n = 16 q + 8 p + r holds dim 16 q + 2 r + p instead, so a matrix's 8
// rows are consecutive and conflict-free. O's column n is therefore dim vt_dim(n); the finalize un-permutes.
__device__ __forceinline__ constexpr int vt_dim(int n) { return 16 * (n >> 4) + 2 * (n & 7) + ((n >> 3) & 1); }

// The two ldmatrix.trans loads (issued before the QK^T wgmma so their latency hides under it) and the stores.
__device__ __forceinline__ void vt_load(uint32_t sV, int hl, int warp, int lane, uint32_t (&vr)[8]) {
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int key = 32 * s + lane;
    ldsm_x4_trans(sV + sw128(key, 4 * hl + warp), vr[4 * s], vr[4 * s + 1], vr[4 * s + 2], vr[4 * s + 3]);
  }
}
__device__ __forceinline__ void vt_store(uint32_t sVT, int hl, int warp, int lane, const uint32_t (&vr)[8]) {
  const int m = lane >> 3, rr = lane & 7;
  const int row = 16 * warp + 8 * (m & 1) + rr;   // holds dim 16 warp + 2 rr + (m & 1)
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const uint32_t e0 = __byte_perm(vr[4 * s], vr[4 * s + 1], 0x6420), o0 = __byte_perm(vr[4 * s], vr[4 * s + 1], 0x7531);
    const uint32_t e1 = __byte_perm(vr[4 * s + 2], vr[4 * s + 3], 0x6420), o1 = __byte_perm(vr[4 * s + 2], vr[4 * s + 3], 0x7531);
    const int chunk = 4 * hl + 2 * s + (m >> 1);
    stsm_x4(sVT + sw128(row, chunk), e0, o0, e1, o1);
  }
}

// P = 2^(S ssc - off) packed to E4M3 in the PV A-fragment order.
__device__ __forceinline__ void pack_p(const float (&S)[32], float ssc, float off0, float off1, uint32_t (&Pk)[8]) {
  float p[32];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    p[4 * i + 0] = ex2_approx(fmaf(S[4 * i + 0], ssc, -off0));
    p[4 * i + 1] = ex2_approx(fmaf(S[4 * i + 1], ssc, -off0));
    p[4 * i + 2] = ex2_approx(fmaf(S[4 * i + 2], ssc, -off1));
    p[4 * i + 3] = ex2_approx(fmaf(S[4 * i + 3], ssc, -off1));
  }
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int i0 = 4 * s;
    Pk[4 * s + 0] = pack_e4m3x4(p[4 * i0 + 0], p[4 * i0 + 1], p[4 * (i0 + 1) + 0], p[4 * (i0 + 1) + 1]);
    Pk[4 * s + 1] = pack_e4m3x4(p[4 * i0 + 2], p[4 * i0 + 3], p[4 * (i0 + 1) + 2], p[4 * (i0 + 1) + 3]);
    Pk[4 * s + 2] = pack_e4m3x4(p[4 * (i0 + 2) + 0], p[4 * (i0 + 2) + 1], p[4 * (i0 + 3) + 0], p[4 * (i0 + 3) + 1]);
    Pk[4 * s + 3] = pack_e4m3x4(p[4 * (i0 + 2) + 2], p[4 * (i0 + 2) + 3], p[4 * (i0 + 3) + 2], p[4 * (i0 + 3) + 3]);
  }
}

// One k-step's half of pack_p: Pk[4 s .. 4 s + 3] from score groups 4 s .. 4 s + 3 (keys 32 s .. 32 s + 31).
template <int s>
__device__ __forceinline__ void pack_p_half(const float (&S)[32], float ssc, float off0, float off1, uint32_t (&Pk)[8]) {
  float p[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int g = 4 * s + i;
    p[4 * i + 0] = ex2_approx(fmaf(S[4 * g + 0], ssc, -off0));
    p[4 * i + 1] = ex2_approx(fmaf(S[4 * g + 1], ssc, -off0));
    p[4 * i + 2] = ex2_approx(fmaf(S[4 * g + 2], ssc, -off1));
    p[4 * i + 3] = ex2_approx(fmaf(S[4 * g + 3], ssc, -off1));
  }
  Pk[4 * s + 0] = pack_e4m3x4(p[0], p[1], p[4], p[5]);
  Pk[4 * s + 1] = pack_e4m3x4(p[2], p[3], p[6], p[7]);
  Pk[4 * s + 2] = pack_e4m3x4(p[8], p[9], p[12], p[13]);
  Pk[4 * s + 3] = pack_e4m3x4(p[10], p[11], p[14], p[15]);
}

// The last-arriving warpgroup of (request b, KV head h): O / l, v_scale, RMSNorm x sigmoid(gate), bf16 out,
// then zero the rows it read and the counter.
__device__ __forceinline__ void finalize(const Params& P, int b, int h, int ct, float v_scale) {
  const int row = ct >> 1, half = ct & 1;
  const int j = row >> 3, g = row & 7;
  // Sum the workspace copies of this row; each thread zeroes exactly what it read, as it reads it.
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float l = 0.f;
  const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int cc = 0; cc < P.ncopy; ++cc) {
    const size_t wrow = static_cast<size_t>(((b * P.HKV + h) * P.ncopy + cc) * 64 + row);
    float* wo = P.ws_o + wrow * 64 + half * 32;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float4 v = __ldcg(reinterpret_cast<const float4*>(wo) + i);
      o[4 * i] += v.x; o[4 * i + 1] += v.y; o[4 * i + 2] += v.z; o[4 * i + 3] += v.w;
      __stcg(reinterpret_cast<float4*>(wo) + i, z);
    }
    l += __ldcg(P.ws_l + wrow);
    if (half == 0) __stcg(P.ws_l + wrow, 0.f);
  }
  // O's columns are V^T's rows, which hold the dims in vt_dim order: un-permute into dim order (this thread's 32
  // columns map onto its own 32 dims, so the vector loads of the gate and stores of the output stay contiguous).
  {
    float od[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) od[16 * (i >> 4) + 2 * (i & 7) + ((i >> 3) & 1)] = o[i];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = od[i];
  }
  const float inv = v_scale / (l > 0.f ? l : 1.f);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) { o[i] *= inv; ss += o[i] * o[i]; }
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  const float rn = rsqrtf(ss * (1.f / D) + P.eps);
  const size_t tok = static_cast<size_t>(b * L + j);
  const int hq = h * G + g;
  const __nv_bfloat16* gp = P.qkv + tok * P.stride + (P.HQ + 2 * P.HKV) * D + hq * D + half * 32;
  __nv_bfloat16* op = P.out + tok * (static_cast<size_t>(P.HQ) * D) + hq * D + half * 32;
  const uint4* g4 = reinterpret_cast<const uint4*>(gp);
  uint4* o4 = reinterpret_cast<uint4*>(op);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4 u = __ldg(g4 + i);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    uint4 w;
    uint32_t* wp = reinterpret_cast<uint32_t*>(&w);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 gt = __bfloat1622float2(b2[k]);
      const float y0 = o[8 * i + 2 * k] * rn / (1.f + __expf(-gt.x));
      const float y1 = o[8 * i + 2 * k + 1] * rn / (1.f + __expf(-gt.y));
      __nv_bfloat162 y = __floats2bfloat162_rn(y0, y1);
      wp[k] = *reinterpret_cast<uint32_t*>(&y);
    }
    o4[i] = w;
  }
  if (ct == 0) __stcg(P.counters + b * P.HKV + h, 0);
}

template <int ST, bool WIN>
__device__ __forceinline__ void consumer_segment(const Params& P, int b, int start, int end, int seq, int kstart, int h, int hl, int ct,
                                                 int cp, uint32_t s_stage, uint32_t s_vt, uint32_t s_q, uint32_t s_new,
                                                 uint32_t s_full, uint32_t s_empty, uint32_t s_flag, int& gx, int& vbuf,
                                                 float k_scale, float v_scale) {
  const int warp = ct >> 5, lane = ct & 31, c = lane & 3;
  const int r0 = 16 * warp + (lane >> 2);
  const int j0 = 2 * warp, j1 = 2 * warp + 1;
  const float ssc = P.ssc * k_scale;
  constexpr float NEG_INF = -__builtin_huge_valf();

  load_q<WIN>(P, b, h, hl, ct, s_q, seq);
  if (end > seq) new_tokens<WIN>(P, b, h, hl, ct, start, end, seq, s_new, k_scale, v_scale);
  fence_proxy_async();
  wg_bar(hl);

  const uint64_t descQ = desc_sw128(s_q) + 4 * hl;
  float O[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) O[i] = 0.f;
#if OKC_S16
  uint32_t S16[16];   // f16x2 scores: register 2 g is row r0's columns 8 g + 2 c, +1; 2 g + 1 row r1's
#pragma unroll
  for (int i = 0; i < 16; ++i) S16[i] = 0u;
#else
  float S[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) S[i] = 0.f;   // the first k-step overwrites (scale-d 0); defined values anyway
#endif
#if OKC_LAZY_MAX
  float off0 = 0.f, off1 = 0.f;           // the row offsets (log2 units), set by the first tile
  bool first = true;
#else
  float off0 = NEG_INF, off1 = NEG_INF;   // the row offsets (log2 units), -inf until the row has seen a key
#endif
  const int ntiles = (end - start + TILE - 1) / TILE;
  const int lim_all = min(end - 1, seq);   // the smallest row limit (token 0)

  for (int x = 0; x < ntiles; ++x, ++gx) {
    const int stage = gx % ST;   // not a mask: ST may be 3
    const uint32_t sK = s_stage + stage * STAGE_BYTES;
    const uint32_t sV = sK + TILE * ROWB;
    const uint32_t sVT = s_vt + vbuf * VT_BYTES;
    const int t0 = start + x * TILE;
    mbar_wait(s_full + stage * 8, (gx / ST) & 1);
    fence_proxy_async();   // the copies landed in the generic proxy; the wgmma reads them through the async proxy

    // New rows of this tile (positions seq .. end - 1 that fall in it) from the shared copies.
    if (t0 + TILE > seq && end > seq) {
      if (ct < 32) {
        const int jn = ct >> 2, chk = ct & 3;
        const int kk = seq + jn;
        if (kk >= t0 && kk < end && kk < t0 + TILE) {
          const int row = kk - t0;
          const uint32_t src = s_new + hl * (2 * L * D) + jn * D + chk * 16;
          sts_u128(sK + sw128(row, 4 * hl + chk), lds_u128(src));
          sts_u128(sV + sw128(row, 4 * hl + chk), lds_u128(src + L * D));
        }
      }
      fence_proxy_async();
      wg_bar(hl);
    }

    // The V^T loads go out first, then QK^T on the tensor cores; the transpose's permutes and stores run under both.
    uint32_t vr[8];
    vt_load(sV, hl, warp, lane, vr);
    wgmma_fence();
    {
      const uint64_t descK = desc_sw128(sK) + 4 * hl;
#if OKC_S16
      wgmma_m64n64k32_e4m3_ss_f16(S16, descQ, descK, 0);
      wgmma_m64n64k32_e4m3_ss_f16(S16, descQ + 2, descK + 2, 1);
#else
      wgmma_m64n64k32_e4m3_ss(S, descQ, descK, 0);
      wgmma_m64n64k32_e4m3_ss(S, descQ + 2, descK + 2, 1);
#endif
    }
    wgmma_commit();
    vt_store(sVT, hl, warp, lane, vr);
    fence_proxy_async();
    wgmma_wait<0>();
#if OKC_S16
    fence_regs(S16);
#else
    fence_regs(S);
#endif
    wg_bar(hl);   // V^T complete and visible before PV; S is complete for every warp

    // Mask: tiles that reach past the smallest row limit (the tail and the new positions) or, on a sliding layer,
    // below the largest lower limit (the window's first keys: row j sees keys >= seq + j - (window - 1)).
    if ((t0 + TILE - 1 > lim_all) || (WIN && P.window > 0 && t0 < kstart + L)) {
      const int lim0 = min(end - 1, seq + j0), lim1 = min(end - 1, seq + j1);
      const int lo0 = (WIN && P.window > 0) ? seq + j0 - (P.window - 1) : 0;
      const int lo1 = (WIN && P.window > 0) ? seq + j1 - (P.window - 1) : 0;
#if OKC_S16
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int key = t0 + 8 * i + 2 * c;   // the register's low half; the high half is key + 1
        uint32_t v0 = S16[2 * i], v1 = S16[2 * i + 1];
        if (key > lim0 || (WIN && key < lo0)) v0 = (v0 & 0xFFFF0000u) | 0xFC00u;          // f16 -inf
        if (key + 1 > lim0 || (WIN && key + 1 < lo0)) v0 = (v0 & 0x0000FFFFu) | 0xFC000000u;
        if (key > lim1 || (WIN && key < lo1)) v1 = (v1 & 0xFFFF0000u) | 0xFC00u;
        if (key + 1 > lim1 || (WIN && key + 1 < lo1)) v1 = (v1 & 0x0000FFFFu) | 0xFC000000u;
        S16[2 * i] = v0;
        S16[2 * i + 1] = v1;
      }
#else
#pragma unroll
      for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int bb = 0; bb < 2; ++bb) {
          const int key = t0 + 8 * i + 2 * c + bb;
          if (key > lim0 || (WIN && key < lo0)) S[4 * i + bb] = NEG_INF;
          if (key > lim1 || (WIN && key < lo1)) S[4 * i + 2 + bb] = NEG_INF;
        }
      }
#endif
    }
#if OKC_LAZY_MAX
    // The lazy offset: the first tile fixes each row's offset at max ssc - 8 (P <= 256); later tiles compute P with it
    // and check the packed bytes for anything above 256; a warp whose rows overflowed moves the offsets to the tile's
    // max, rescales O and repacks (the recompute on the tiles with a running-max record).
    if (first) {
      float m0 = NEG_INF, m1 = NEG_INF;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        m0 = fmaxf(m0, fmaxf(S[4 * i], S[4 * i + 1]));
        m1 = fmaxf(m1, fmaxf(S[4 * i + 2], S[4 * i + 3]));
      }
      m0 = quad_max(m0);
      m1 = quad_max(m1);
      off0 = (m0 == NEG_INF) ? 0.f : fmaf(m0, ssc, -8.f);
      off1 = (m1 == NEG_INF) ? 0.f : fmaf(m1, ssc, -8.f);
      first = false;
    }
    uint32_t Pk[8];
    pack_p(S, ssc, off0, off1, Pk);
    const bool over = any_e4m3_above_256(Pk[0], Pk[1], Pk[2], Pk[3]) || any_e4m3_above_256(Pk[4], Pk[5], Pk[6], Pk[7]);
    if (__any_sync(0xffffffffu, over)) {
      float m0 = NEG_INF, m1 = NEG_INF;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        m0 = fmaxf(m0, fmaxf(S[4 * i], S[4 * i + 1]));
        m1 = fmaxf(m1, fmaxf(S[4 * i + 2], S[4 * i + 3]));
      }
      m0 = quad_max(m0);
      m1 = quad_max(m1);
      const float n0 = fmaxf(off0, fmaf(m0, ssc, -8.f));
      const float n1 = fmaxf(off1, fmaf(m1, ssc, -8.f));
      const float a0 = ex2_approx(off0 - n0), a1 = ex2_approx(off1 - n1);
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        O[4 * i] *= a0; O[4 * i + 1] *= a0;
        O[4 * i + 2] *= a1; O[4 * i + 3] *= a1;
      }
      off0 = n0;
      off1 = n1;
      pack_p(S, ssc, off0, off1, Pk);
    }
#elif OKC_S16
    // f16 scores: the row max with HMNMX2 (8 per row), x = S ssc - off with HFMA2, ex2.approx.f16x2 and a direct
    // f16x2 -> E4M3x2 convert: half the fp32 path's softmax instructions and score registers. The offset's f16 rounding
    // scales every P of the row alike and cancels in O / l; ssc's rounding (about 1e-3) is a slight temperature.
    {
      __half2 mx0 = *reinterpret_cast<const __half2*>(&S16[0]);
      __half2 mx1 = *reinterpret_cast<const __half2*>(&S16[1]);
#pragma unroll
      for (int g = 1; g < 8; ++g) {
        mx0 = __hmax2(mx0, *reinterpret_cast<const __half2*>(&S16[2 * g]));
        mx1 = __hmax2(mx1, *reinterpret_cast<const __half2*>(&S16[2 * g + 1]));
      }
      float m0 = fmaxf(__low2float(mx0), __high2float(mx0));
      float m1 = fmaxf(__low2float(mx1), __high2float(mx1));
      m0 = quad_max(m0);
      m1 = quad_max(m1);
      const float n0 = fmaxf(off0, fmaf(m0, ssc, -8.f));
      const float n1 = fmaxf(off1, fmaf(m1, ssc, -8.f));
      const bool grew = (n0 != off0) || (n1 != off1);
      if (__any_sync(0xffffffffu, grew)) {
        const float a0 = (n0 == off0) ? 1.f : ex2_approx(off0 - n0);
        const float a1 = (n1 == off1) ? 1.f : ex2_approx(off1 - n1);
#pragma unroll
        for (int i = 0; i < 9; ++i) {
          O[4 * i] *= a0; O[4 * i + 1] *= a0;
          O[4 * i + 2] *= a1; O[4 * i + 3] *= a1;
        }
        off0 = n0;
        off1 = n1;
      }
    }
    uint32_t Pk[8];
    {
      const __half2 ssc2 = __float2half2_rn(ssc);
      const __half2 noff0 = __float2half2_rn(-((off0 == NEG_INF) ? 0.f : off0));
      const __half2 noff1 = __float2half2_rn(-((off1 == NEG_INF) ? 0.f : off1));
      uint16_t e0[8], e1[8];
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const __half2 x0 = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * g]), ssc2, noff0);
        const __half2 x1 = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * g + 1]), ssc2, noff1);
        const __half2 p0 = h2exp2(x0), p1 = h2exp2(x1);
        e0[g] = pack_e4m3x2_f16x2(*reinterpret_cast<const uint32_t*>(&p0));
        e1[g] = pack_e4m3x2_f16x2(*reinterpret_cast<const uint32_t*>(&p1));
      }
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        Pk[4 * s + 0] = static_cast<uint32_t>(e0[4 * s]) | (static_cast<uint32_t>(e0[4 * s + 1]) << 16);
        Pk[4 * s + 1] = static_cast<uint32_t>(e1[4 * s]) | (static_cast<uint32_t>(e1[4 * s + 1]) << 16);
        Pk[4 * s + 2] = static_cast<uint32_t>(e0[4 * s + 2]) | (static_cast<uint32_t>(e0[4 * s + 3]) << 16);
        Pk[4 * s + 3] = static_cast<uint32_t>(e1[4 * s + 2]) | (static_cast<uint32_t>(e1[4 * s + 3]) << 16);
      }
    }
#else
    // The running row max (this tile's max, quad-reduced, on the ALU pipe): the offset is max ssc - 8, so P <= 256
    // in E4M3 with one exponential pass; when a row's max grows, O and its row sums (columns 64..71) are rescaled
    // by 2^(old - new) before this tile's PV. The max is a 4-deep tree (15 fmaxf either way; a chain is 9 deep).
    {
      float ta[8], tb[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ta[i] = fmaxf(S[4 * i], S[4 * i + 1]);
        tb[i] = fmaxf(S[4 * i + 2], S[4 * i + 3]);
      }
#pragma unroll
      for (int w = 4; w >= 1; w >>= 1) {
#pragma unroll
        for (int i = 0; i < w; ++i) {
          ta[i] = fmaxf(ta[i], ta[i + w]);
          tb[i] = fmaxf(tb[i], tb[i + w]);
        }
      }
      float m0 = quad_max(ta[0]);
      float m1 = quad_max(tb[0]);
      const float n0 = fmaxf(off0, fmaf(m0, ssc, -8.f));   // -inf stays -inf until the row sees a key
      const float n1 = fmaxf(off1, fmaf(m1, ssc, -8.f));
      const bool grew = (n0 != off0) || (n1 != off1);
      if (__any_sync(0xffffffffu, grew)) {
        const float a0 = (n0 == off0) ? 1.f : ex2_approx(off0 - n0);   // off -inf gives 0; O is 0 there anyway
        const float a1 = (n1 == off1) ? 1.f : ex2_approx(off1 - n1);
#pragma unroll
        for (int i = 0; i < 9; ++i) {
          O[4 * i] *= a0; O[4 * i + 1] *= a0;
          O[4 * i + 2] *= a1; O[4 * i + 3] *= a1;
        }
        off0 = n0;
        off1 = n1;
      }
    }
    uint32_t Pk[8];
    pack_p(S, ssc, (off0 == NEG_INF) ? 0.f : off0, (off1 == NEG_INF) ? 0.f : off1, Pk);
#endif

    // PV: both k-steps, then wait; nothing stays in flight across the tile edge.
#pragma unroll
    for (int k = 0; k < 8; ++k) fence_reg(Pk[k]);
    fence_regs(O);
    wgmma_fence();
    {
      const uint64_t descV = desc_sw128(sVT) + 4 * hl;
      const uint32_t a0[4] = {Pk[0], Pk[1], Pk[2], Pk[3]};
      const uint32_t a1[4] = {Pk[4], Pk[5], Pk[6], Pk[7]};
      wgmma_m64n72k32_e4m3_rs(O, a0, descV);
      wgmma_m64n72k32_e4m3_rs(O, a1, descV + 2);
    }
    wgmma_commit();
    wgmma_wait<0>();
    fence_regs(O);
    __syncwarp();
    if (lane == 0) mbar_arrive(s_empty + stage * 8);
    vbuf ^= 1;
  }

  // Merge: O 2^off and l 2^off into the (request, head) workspace rows; the last arriver finalizes.
  wgmma_wait<0>();   // the last tile's PV (in flight across the loop edge with OKC_QKNEXT)
  fence_regs(O);
  {
    const float f0 = ex2_approx(off0), f1 = ex2_approx(off1);   // -inf (no key seen) gives 0: O and l are 0 there
    const size_t wrow0 = static_cast<size_t>(((b * P.HKV + h) * P.ncopy + cp) * 64 + r0);
    float* wo0 = P.ws_o + wrow0 * 64 + 2 * c;
    float* wo1 = wo0 + 8 * 64;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      red_add_f32x2(wo0 + 8 * i, O[4 * i] * f0, O[4 * i + 1] * f0);
      red_add_f32x2(wo1 + 8 * i, O[4 * i + 2] * f1, O[4 * i + 3] * f1);
    }
    if (c == 0) {
      atomicAdd(P.ws_l + wrow0, O[32] * f0);
      atomicAdd(P.ws_l + wrow0 + 8, O[34] * f1);
    }
  }
  wg_bar(hl);
  if (ct == 0) {
    const int mine = end - start;
    const int old = atom_add_acq_rel_gpu(P.counters + b * P.HKV + h, mine);
    sts_u32(s_flag + 4 * hl, (old + mine == seq + L - kstart) ? 1u : 0u);   // every key of the request's range
  }
  wg_bar(hl);
  if (lds_u32(s_flag + 4 * hl)) {
    fence_acq_rel_gpu();
    finalize(P, b, h, ct, v_scale);
  }
}

// ---------------------------------------------------------------- the kernel
template <int ST, bool PAGE1, bool WIN>
__global__ void __launch_bounds__(NTHREADS, 2) verify_kernel(const Params P) {
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  const uint32_t s_stage = base;
  const uint32_t s_vt = s_stage + ST * STAGE_BYTES;
  const uint32_t s_q = s_vt + 2 * VT_BYTES;
  const uint32_t s_new = s_q + Q_BYTES;
  const uint32_t s_full = s_new + NEW_BYTES;
  const uint32_t s_empty = s_full + ST * 8;
  const uint32_t s_flag = s_empty + ST * 8;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int pair = blockIdx.y;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mbar_init(s_full + s * 8, NPRODUCER);   // one cp.async arrive per producer thread per tile
      mbar_init(s_empty + s * 8, 8);          // one arrive per consumer warp per tile
    }
  }
  // Ones rows (64..71) of both V^T buffers: E4M3 1.0 = 0x38.
  for (int i = tid; i < 2 * 8 * ROWB / 4; i += NTHREADS) {
    const int buf = i / (8 * ROWB / 4), w = i % (8 * ROWB / 4);
    sts_u32(s_vt + buf * VT_BYTES + 64 * ROWB + w * 4, 0x38383838u);
  }
  fence_proxy_async();
  __syncthreads();

  const float k_scale = __ldg(P.k_scale);
  const float v_scale = __ldg(P.v_scale);

  if (warp >= 8) {
    reg_dealloc<PRODUCER_REGS>();
    const int p = tid - NCONSUMER;
    int gx = 0;
    if (P.mode == 0) {
      const int b = blockIdx.z;
      const int seq = __ldg(P.seq_lens + b);
      const int start = win_start<WIN>(P, seq) + blockIdx.x * P.kps;
      const int end = min(start + P.kps, seq + L);
      if (start < end) producer_segment<ST, PAGE1>(P, b, start, end, seq, pair, p, s_stage, s_full, s_empty, gx);
    } else {
      int lo, hi;
      flat_range<WIN>(P, blockIdx.x, lo, hi);
      int prefix = 0;
      for (int b = 0; b < P.B && prefix < hi; ++b) {
        const int seq = __ldg(P.seq_lens + b);
        const int ks = win_start<WIN>(P, seq);
        const int n = seq + L - ks;
        if (prefix + n > lo) {
          const int start = ks + max(lo, prefix) - prefix, end = ks + min(hi, prefix + n) - prefix;
          if (start < end) producer_segment<ST, PAGE1>(P, b, start, end, seq, pair, p, s_stage, s_full, s_empty, gx);
        }
        prefix += n;
      }
    }
    return;
  }

  reg_alloc<CONSUMER_REGS>();
  const int hl = tid >> 7;               // this warpgroup's head within the pair: shared memory and barriers
  const int h = pair * 2 + hl;           // its KV head: global memory (qkv, cache, workspace, counters)
  const int ct = tid & 127;
  const int cp = static_cast<int>(blockIdx.x % P.ncopy);   // this CTA's workspace copy
  int gx = 0, vbuf = 0;
  if (P.mode == 0) {
    const int b = blockIdx.z;
    const int seq = __ldg(P.seq_lens + b);
    const int ks = win_start<WIN>(P, seq);
    const int start = ks + blockIdx.x * P.kps;
    const int end = min(start + P.kps, seq + L);
    if (start < end)
      consumer_segment<ST, WIN>(P, b, start, end, seq, ks, h, hl, ct, cp, s_stage, s_vt, s_q, s_new, s_full, s_empty, s_flag, gx,
                           vbuf, k_scale, v_scale);
  } else {
    int lo, hi;
    flat_range<WIN>(P, blockIdx.x, lo, hi);
    int prefix = 0;
    for (int b = 0; b < P.B && prefix < hi; ++b) {
      const int seq = __ldg(P.seq_lens + b);
      const int ks = win_start<WIN>(P, seq);
      const int n = seq + L - ks;
      if (prefix + n > lo) {
        const int start = ks + max(lo, prefix) - prefix, end = ks + min(hi, prefix + n) - prefix;
        if (start < end)
          consumer_segment<ST, WIN>(P, b, start, end, seq, ks, h, hl, ct, cp, s_stage, s_vt, s_q, s_new, s_full, s_empty, s_flag,
                               gx, vbuf, k_scale, v_scale);
      }
      prefix += n;
    }
  }
}

}  // namespace okcv

// ---------------------------------------------------------------- host
using namespace okcv;

template <int ST, bool PAGE1, bool WIN>
static void configure_instance() {
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(verify_kernel<ST, PAGE1, WIN>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes(ST));
    configured = true;
  }
}

template <int ST, bool PAGE1, bool WIN>
static void launch_instance(const Params& P, dim3 grid, cudaStream_t stream) {
  configure_instance<ST, PAGE1, WIN>();
  verify_kernel<ST, PAGE1, WIN><<<grid, NTHREADS, smem_bytes(ST), stream>>>(P);
}

template <int ST>
static void launch_stages(const Params& P, dim3 grid, cudaStream_t stream, bool page1, bool win) {
  if (win) {
    if (page1) launch_instance<ST, true, true>(P, grid, stream); else launch_instance<ST, false, true>(P, grid, stream);
  } else {
    if (page1) launch_instance<ST, true, false>(P, grid, stream); else launch_instance<ST, false, false>(P, grid, stream);
  }
}

// Set every instance's dynamic shared memory limit once, before any CUDA graph capture. 4 stages only by default (3
// measured 1 to 2 percent slower on the box); -DOKC_WITH_ST3 adds the 3-stage instances for A/B builds.
void verify_init() {
  configure_instance<4, true, false>();
  configure_instance<4, false, false>();
  configure_instance<4, true, true>();
  configure_instance<4, false, true>();
#ifdef OKC_WITH_ST3
  configure_instance<3, true, false>();
  configure_instance<3, false, false>();
  configure_instance<3, true, true>();
  configure_instance<3, false, true>();
#endif
}

void verify_launch(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
                   torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale,
                   torch::Tensor inv_freq, torch::Tensor ws_o, torch::Tensor ws_l, torch::Tensor counters,
                   torch::Tensor out, int64_t B, int64_t HKV, int64_t HQ, int64_t page, int64_t window, double rope_theta,
                   int64_t kps, int64_t mode, int64_t nctas, int64_t ncopy, double ssc, double eps, int64_t stages) {
  Params P;
  P.ncopy = static_cast<int>(ncopy);
  P.window = static_cast<int>(window);
  P.rope_theta = static_cast<float>(rope_theta);
  P.inv_freq = inv_freq.data_ptr<float>();   // [32] fp32 on the device; any fp32 tensor on a full layer
  P.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  P.cache_loc = cache_loc.data_ptr<int64_t>();
  P.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  P.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  P.page_table = page_table.data_ptr<int32_t>();
  P.seq_lens = seq_lens.data_ptr<int32_t>();
  P.k_scale = k_scale.data_ptr<float>();
  P.v_scale = v_scale.data_ptr<float>();
  P.ws_o = ws_o.data_ptr<float>();
  P.ws_l = ws_l.data_ptr<float>();
  P.counters = counters.data_ptr<int32_t>();
  P.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  P.B = static_cast<int>(B);
  P.HKV = static_cast<int>(HKV);
  P.HQ = static_cast<int>(HQ);
  P.stride = static_cast<int>(qkv.stride(0));
  P.max_pages = static_cast<int>(page_table.size(1));
  P.page = static_cast<int>(page);
  P.kps = static_cast<int>(kps);
  P.mode = static_cast<int>(mode);
  P.nctas = static_cast<int>(nctas);
  P.ssc = static_cast<float>(ssc);
  P.eps = static_cast<float>(eps);
  const int pairs = P.HKV / 2;
  const dim3 grid = (mode == 0) ? dim3(static_cast<unsigned>(nctas), pairs, static_cast<unsigned>(B))
                                : dim3(static_cast<unsigned>(nctas), pairs, 1);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool page1 = (page == 1);
  const bool win = P.window > 0;
#ifdef OKC_WITH_ST3
  if (stages == 3) { launch_stages<3>(P, grid, stream, page1, win); return; }
#endif
  launch_stages<4>(P, grid, stream, page1, win);
}

int64_t verify_smem_bytes(int64_t stages) { return smem_bytes(static_cast<int>(stages)); }
