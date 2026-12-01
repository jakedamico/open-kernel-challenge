// okc cuda/common/okc_portable.cuh: the architecture-independent blocks (sm_80 and up, no CUTLASS, no sm_90a
// guard), for kernels that also build for the 5070 (sm_120) or any non-Hopper part: the merge atomics and the
// acquire-release ticket, the E4M3 conversions, ex2, mma.sync m16n8k16, ldmatrix, shared-memory helpers, the
// 128-byte swizzle and the quad reductions. okc_hopper.cuh includes this and adds the Hopper-only pieces (wgmma,
// mbarrier, cp.async with the mbarrier arrive, setmaxnreg, stmatrix, named barriers). Owner: cuda-verify.
//
// Test status: every block here is exercised by cuda/common/selftest.cu on the box (both backends) and the merge
// blocks by cuda/verify's kernel on the judge's cases; ldsm_x4 (no trans) and the sub-sm_90 paths of the vector
// reds are compile-tested only.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace okc {

// ------------------------------------------------------------------ addresses and the 128-byte swizzle
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Byte position of 16-byte chunk `chunk` (0..7) of 128-byte row `row` under the 128-byte swizzle that wgmma's
// SWIZZLE_128B descriptors, cp.async placement and ldmatrix/stmatrix all share. The tile base must be 1024-byte
// aligned. [verify]
__device__ __forceinline__ uint32_t sw128(int row, int chunk) {
  return static_cast<uint32_t>(row * 128 + ((chunk ^ (row & 7)) << 4));
}

// ------------------------------------------------------------------ fences and the merge atomics
__device__ __forceinline__ void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

// The ticket: one thread per CTA (or warpgroup) after a barrier that orders every thread's partial adds before
// it; the thread that sees old + mine == total is the last arriver, fences (fence_acq_rel_gpu) and finalizes with
// L2 loads (__ldcg). Counters and workspace are zeroed by the finalizer, so nothing is reset between calls. [verify]
__device__ __forceinline__ int atom_add_acq_rel_gpu(int32_t* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}
// Vector float adds (sm_90 and up: red.global.add.v2/v4.f32 through CUDA's atomicAdd overloads; scalar adds below).
// [verify: v2; selftest: v2 and v4]
__device__ __forceinline__ void red_add_f32x2(float* p, float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  atomicAdd(reinterpret_cast<float2*>(p), make_float2(a, b));
#else
  atomicAdd(p, a);
  atomicAdd(p + 1, b);
#endif
}
__device__ __forceinline__ void red_add_f32x4(float* p, float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  atomicAdd(reinterpret_cast<float4*>(p), make_float4(a, b, c, d));
#else
  atomicAdd(p, a);
  atomicAdd(p + 1, b);
  atomicAdd(p + 2, c);
  atomicAdd(p + 3, d);
#endif
}

// ------------------------------------------------------------------ FP8 and the exponential
// Four floats to four E4M3 bytes, x0 in the lowest byte, round to nearest, saturating at 448 (cvt packs its first
// operand in the upper half, hence the swapped operands). sm_89 and up. [verify]
__device__ __forceinline__ uint32_t pack_e4m3x4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(x3), "f"(x2));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
// A packed half2 to two E4M3 bytes (the low half in the low byte), round to nearest, saturating. sm_89 and up.
// [compiled; the verify kernel's OKC_S16 path]
__device__ __forceinline__ uint16_t pack_e4m3x2_f16x2(uint32_t h2) {
  uint16_t d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h2));
  return d;
}
// Two E4M3 bytes (low byte first) to a half2, exact. [selftest: every byte value]
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t x) {
  uint32_t y;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(y) : "h"(x));
  return y;
}
// Four E4M3 bytes (one register) to two half2: bytes 0, 1 in `lo`, bytes 2, 3 in `hi`. [compiled; cuda-decode]
__device__ __forceinline__ void e4m3x4_to_f16x2x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
  lo = e4m3x2_to_f16x2(static_cast<uint16_t>(x & 0xFFFFu));
  hi = e4m3x2_to_f16x2(static_cast<uint16_t>(x >> 16));
}
// With a = (k0.d0, k0.d1) and b = (k1.d0, k1.d1) as byte pairs, __byte_perm(a, b, 0x5040) pairs the d0 bytes and
// __byte_perm(a, b, 0x7162) the d1 bytes (the decode kernels' V trick); FA3's V^T uses 0x6420 / 0x7531 on
// ldmatrix.trans results.
__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// Any byte above 0x78 (E4M3 256) in four packed E4M3 words: an overflow test for a lazy softmax offset. [verify, retired]
__device__ __forceinline__ bool any_e4m3_above_256(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
  const uint32_t k = 0x07070707u;
  return (((p0 + k) | (p1 + k) | (p2 + k) | (p3 + k)) & 0x80808080u) != 0u;
}

// ------------------------------------------------------------------ RoPE (interleaved pairs, as the reference)
// cos and sin of the angle the reference computes for position `pos` and a dim pair's inverse frequency
// (inv_freq = 1 / theta^(2 pair / 64), taken from a tensor the host computes once per theta with torch's own fp32
// formula, so it is bit-identical to the reference's): ang = float(pos) * inv_freq in fp32 (its rounding at 80K
// radians is part of the reference), then a Cody-Waite reduction of that fp32 angle by 2 pi (three constants,
// vjeux's) and the fast sincos on [-pi, pi]: within about 1e-6 of the reference's cos/sin. The rotation:
// even' = even c - odd s, odd' = even s + odd c. [verify: sliding q_len-8 steps]
__device__ __forceinline__ void rope_cos_sin(int pos, float inv_freq, float& c, float& s) {
  const float ang = static_cast<float>(pos) * inv_freq;
  const float k = rintf(ang * 0.15915494309189535f);
  float r = fmaf(-k, 6.25f, ang);
  r = fmaf(-k, 0.03318530693650246f, r);
  r = fmaf(-k, 2.430837753308879e-10f, r);
  __sincosf(r, &s, &c);
}

// ------------------------------------------------------------------ mma.sync (one warp; the decode shapes)
// D[16 x 8] (f32) += A[16 x 16] (f16, 4 regs) B[16 x 8] (f16, 2 regs). Fragments as in the PTX ISA m16n8k16:
// a0 = (row g, k 2c..2c+1), a1 = (g + 8, same), a2 = (g, 2c + 8..), a3 = (g + 8, 2c + 8..); b0 = (k 2c..2c+1,
// col g), b1 = (k 2c + 8.., col g); d0, d1 = (g, 2c..2c+1), d2, d3 = (g + 8, ...), with g = lane / 4, c = lane % 4.
// [selftest]
__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ------------------------------------------------------------------ ldmatrix (one warp; sm_75 and up)
// x4.trans: lanes 8m..8m+7 give the row addresses (16 bytes each) of 8x8 b16 matrix m; thread t receives for
// matrix m the b16 pair at (rows 2 (t % 4), 2 (t % 4) + 1; column t / 4). x4 (no trans): (row t / 4; columns
// 2 (t % 4), +1). [verify: trans]
__device__ __forceinline__ void ldsm_x4_trans(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a)
               : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a)
               : "memory");
}

// ------------------------------------------------------------------ shared-memory loads and stores by address
__device__ __forceinline__ uint32_t lds_u32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void sts_u32(uint32_t a, uint32_t v) {
  asm volatile("st.shared.b32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ uint2 lds_u64(uint32_t a) {   // [compiled; cuda-decode]
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint4 lds_u128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void sts_u128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// ------------------------------------------------------------------ warp reductions over a quad
// Lanes 4 r .. 4 r + 3 share mma/wgmma accumulator rows; these combine their partial row max / sum. [verify: max]
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}

}  // namespace okc
