// okc cuda/common/okc_hopper.cuh: the Hopper (sm_90a) building blocks shared by the CUDA kernels of
// muse_attention_decode (cuda/verify, cuda/decode, cuda/batch1). Header-only. Owner: cuda-verify (PLAN.md);
// ask there for changes. README.md beside it has the usage, the test status of every block and the pitfalls.
// The architecture-independent pieces (the merge atomics and ticket, E4M3 conversions, ex2, mma.sync, ldmatrix,
// shared-memory helpers, the swizzle, quad reductions) live in okc_portable.cuh, included here, which also builds
// for the 5070 and carries no CUTLASS.
//
// Two backends with the same PTX: with OKC_HOPPER_CUTLASS=1 (the default when the judge image's CuTe/CUTLASS
// headers are on the include path; cuda/common/build.py puts them there) the wgmma atoms and fences, the
// mbarrier, the named barriers, the register reallocation, the async-proxy fence and the cp.async mbarrier
// arrive come from CUTLASS 4.x; with 0 they are the inline-PTX versions the verify kernel was first validated
// with. The n72 FP8 wgmma (the ones-row PV) and the cp.async copy are inline PTX in both.
//
// Compile for sm_90a only (-gencode=arch=compute_90a,code=sm_90a): wgmma, setmaxnreg and stmatrix do not exist
// on plain sm_90, and CUTLASS's atoms trap at run time there instead of failing to build.
#pragma once
#include "okc_portable.cuh"

#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#error "okc_hopper.cuh: compile with -gencode=arch=compute_90a,code=sm_90a (sm_90a, not sm_90)"
#endif

#ifndef OKC_HOPPER_CUTLASS
#if defined(__has_include)
#if __has_include(<cute/arch/mma_sm90_gmma.hpp>) && __has_include(<cutlass/arch/barrier.h>)
#define OKC_HOPPER_CUTLASS 1
#else
#define OKC_HOPPER_CUTLASS 0
#endif
#else
#define OKC_HOPPER_CUTLASS 0
#endif
#endif

#if OKC_HOPPER_CUTLASS
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/arch/mma_sm90_desc.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#endif

namespace okc {

// ------------------------------------------------------------------ mbarrier
// Conventions (the ones cuda/verify runs): a barrier's phase k completes when `count` arrivals land; a waiter
// passes `mbar_wait(addr, k & 1)` once phase k is complete. For an ST-stage ring, the consumer of tile gx waits
// full[gx % ST] with parity (gx / ST) & 1, and the producer of tile gx >= ST waits empty[gx % ST] with parity
// ((gx / ST) - 1) & 1 (it skips the wait for the first ST tiles). Init before the first use, then
// fence_proxy_async() and __syncthreads(). [verify]
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}" ::"r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "WAIT_LOOP:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra WAIT_DONE;\n"
      "bra WAIT_LOOP;\n"
      "WAIT_DONE:\n"
      "}" ::"r"(a),
      "r"(parity)
      : "memory");
}
// The same wait with a suspend-time hint (nanoseconds): a thread that will wait long sleeps between polls instead of
// spinning on issue slots the other warps need. [verify: the producer's empty-slot wait]
__device__ __forceinline__ void mbar_wait_hint(uint32_t a, uint32_t parity, uint32_t hint_ns) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "WAIT_LOOP:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n"
      "@P1 bra WAIT_DONE;\n"
      "bra WAIT_LOOP;\n"
      "WAIT_DONE:\n"
      "}" ::"r"(a),
      "r"(parity), "r"(hint_ns)
      : "memory");
}
// Generic-pointer forms (CUTLASS's ClusterBarrier when available). [selftest]
__device__ __forceinline__ void mbar_init(uint64_t* p, uint32_t count) {
#if OKC_HOPPER_CUTLASS
  cutlass::arch::ClusterBarrier::init(p, count);
#else
  mbar_init(smem_u32(p), count);
#endif
}
__device__ __forceinline__ void mbar_arrive(uint64_t* p) {
#if OKC_HOPPER_CUTLASS
  cutlass::arch::ClusterBarrier::arrive(p);
#else
  mbar_arrive(smem_u32(p));
#endif
}
__device__ __forceinline__ void mbar_wait(uint64_t* p, uint32_t parity) {
#if OKC_HOPPER_CUTLASS
  cutlass::arch::ClusterBarrier::wait(p, parity);
#else
  mbar_wait(smem_u32(p), parity);
#endif
}
// The executing thread's earlier cp.async copies count as one arrival on the barrier when they complete. With
// .noinc the barrier's expected count must include these arrivals (init full[] with the producer thread count).
// [verify]
__device__ __forceinline__ void cp_async_mbar_arrive_noinc(uint32_t a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive_noinc(uint64_t* p) {
#if OKC_HOPPER_CUTLASS
  cutlass::arch::cpasync_barrier_arrive_noinc(p);
#else
  cp_async_mbar_arrive_noinc(smem_u32(p));
#endif
}

// ------------------------------------------------------------------ cp.async (16 bytes, L2 only, zero fill)
// Copies 16 bytes when `valid`, else writes 16 zero bytes (src must still be a readable address; pass any base).
// Completion: cp_async_mbar_arrive_noinc, or cp_async_commit / cp_async_wait. [verify]
__device__ __forceinline__ void cp_async_16_zfill(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid ? 16u : 0u) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// ------------------------------------------------------------------ the async-proxy fence
// Generic-proxy shared-memory writes (st.shared, stmatrix, landed cp.async data) become visible to the async
// proxy (wgmma operand reads, TMA): the writer fences, then a barrier, then the reader issues. [verify]
__device__ __forceinline__ void fence_proxy_async() {
#if OKC_HOPPER_CUTLASS
  cutlass::arch::fence_view_async_shared();
#else
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

// ------------------------------------------------------------------ named barriers
// bar.sync ID, N over N threads (a multiple of 32); id 0 is __syncthreads, 1..15 free. Threads that exited do not
// count, so role-split kernels can barrier a warpgroup alone. Both forms go through the same backend: CUTLASS's
// NamedBarrier offsets the id by its reserved count (ptxas then reports 11 barriers for ids 1..3), so a raw
// bar.sync with the same id would not meet it. [verify]
template <int ID, int N>
__device__ __forceinline__ void named_bar_sync() {
#if OKC_HOPPER_CUTLASS
  cutlass::arch::NamedBarrier::sync(N, ID);
#else
  asm volatile("bar.sync %0, %1;" ::"n"(ID), "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void named_bar_sync(int id, int n) {
#if OKC_HOPPER_CUTLASS
  cutlass::arch::NamedBarrier::sync(n, id);
#else
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
#endif
}

// ------------------------------------------------------------------ setmaxnreg (warp specialization)
// All warps of a warpgroup execute it. The pool is the launch's allocation: with __launch_bounds__(384, 2) ptxas
// gives 80 registers x 384 threads = 30,720 per CTA, so producers at 32 leave consumers (30720 - 128 x 32) / 256 =
// 104; values are multiples of 8 in [24, 256] and the inc blocks until the dec has freed them. [verify]
template <int N>
__device__ __forceinline__ void reg_dealloc() {
#if OKC_HOPPER_CUTLASS
  cutlass::arch::warpgroup_reg_dealloc<N>();
#else
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(N));
#endif
}
template <int N>
__device__ __forceinline__ void reg_alloc() {
#if OKC_HOPPER_CUTLASS
  cutlass::arch::warpgroup_reg_alloc<N>();
#else
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(N));
#endif
}

// ------------------------------------------------------------------ wgmma: fences, descriptors, atoms
// Order per MMA group: fence_reg on the accumulators (and the A registers), wgmma_fence(), the atoms, wgmma_commit(),
// wgmma_wait<0>(), fence_reg again before reading the accumulators. Keep nothing in flight across a loop edge
// (ptxas C7515 serializes the loop otherwise). [verify]
__device__ __forceinline__ void wgmma_fence() {
#if OKC_HOPPER_CUTLASS
  cute::warpgroup_arrive();
#else
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_commit() {
#if OKC_HOPPER_CUTLASS
  cute::warpgroup_commit_batch();
#else
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
#if OKC_HOPPER_CUTLASS
  cute::warpgroup_wait<N>();
#else
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ void fence_reg(float& x) { asm volatile("" : "+f"(x)::"memory"); }
__device__ __forceinline__ void fence_reg(uint32_t& x) { asm volatile("" : "+r"(x)::"memory"); }
template <int N>
__device__ __forceinline__ void fence_regs(float (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) fence_reg(x[i]);
}

// Shared-memory matrix descriptor for a K-major operand in a [rows][128 B] tile under the 128-byte swizzle: 8-row
// groups 1024 bytes apart. Advance by (bytes >> 4) to move along K (a 32-byte k-step is +2) or to another 64-byte
// half of the rows (+4). Tiles must be 1024-byte aligned (base offset 0). Fields: start address >> 4 in bits 0-13,
// leading byte offset >> 4 (unused for swizzled K-major) in 16-29, stride byte offset >> 4 in 32-45, layout type
// in 62-63 (1 = SWIZZLE_128B). [verify]
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
#if OKC_HOPPER_CUTLASS
  cute::GmmaDescriptor d;
  d.desc_ = 0;
  d.bitfield.start_address_ = (saddr & 0x3FFFFu) >> 4;
  d.bitfield.leading_byte_offset_ = 1;
  d.bitfield.stride_byte_offset_ = 1024 >> 4;
  d.bitfield.base_offset_ = 0;
  d.bitfield.layout_type_ = static_cast<uint8_t>(cute::SM90::GMMA::LayoutType::B128);
  return d.desc_;
#else
  uint64_t d = 0;
  d |= static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4);
  d |= static_cast<uint64_t>(16 >> 4) << 16;
  d |= static_cast<uint64_t>(1024 >> 4) << 32;
  d |= static_cast<uint64_t>(1) << 62;
  return d;
#endif
}
// The same for 64-byte rows (SWIZZLE_64B, 8-row groups 512 bytes apart; chunk c of row r at r*64 + ((c ^ ((r >> 1)
// & 3)) << 4), 512-byte aligned tiles). [compiled]
__device__ __forceinline__ uint64_t desc_sw64(uint32_t saddr) {
  uint64_t d = 0;
  d |= static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4);
  d |= static_cast<uint64_t>(16 >> 4) << 16;
  d |= static_cast<uint64_t>(512 >> 4) << 32;
  d |= static_cast<uint64_t>(2) << 62;
  return d;
}

// Accumulator layout of every m64nN f32 wgmma: thread (warp w of the warpgroup, lane l) holds rows r0 = 16 w + l / 4
// and r1 = r0 + 8; d[4 i + 0], d[4 i + 1] are (r0, columns 8 i + 2 (l % 4) + 0, 1) and d[4 i + 2], d[4 i + 3] the
// same columns of r1. A-from-registers layout for an 8-bit k32 step: a0 = (r0, k 4 (l % 4) .. +3) packed low byte
// first, a1 = (r1, the same k), a2 = (r0, k + 16 .. +19), a3 = (r1, k + 16 .. +19). Checked against CUTLASS's
// ALayout_64x32 and CLayout_64xN, by the self-test and by cuda/verify on the judge's cases.

// S[64 x 64] (+)= A[64 x 32] B[32 x 64], E4M3 in, fp32 out, A and B K-major in shared memory. scale_d 0 overwrites.
// [verify]
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float (&d)[32], uint64_t desc_a, uint64_t desc_b, int scale_d) {
#if OKC_HOPPER_CUTLASS
  cute::SM90::GMMA::MMA_64x64x32_F32E4M3E4M3_SS_TN<>::fma(
      desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15],
      d[16], d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25], d[26], d[27], d[28], d[29], d[30], d[31],
      scale_d ? cute::SM90::GMMA::ScaleOut::One : cute::SM90::GMMA::ScaleOut::Zero);
#else
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, p, 1, 1;\n"
      "}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d));
#endif
}

// The same with f16 accumulators: 16 registers of f16x2, register 2 g = (r0, columns 8 g + 2 c, +1) and 2 g + 1 the
// same columns of r1 (the fp32 pairs d[4 g .. 4 g + 1] and d[4 g + 2 .. 4 g + 3] packed). The tensor core rounds the
// running sum to f16 after each k-step. [compiled; the verify kernel's OKC_S16 path]
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_f16(uint32_t (&d)[16], uint64_t desc_a, uint64_t desc_b, int scale_d) {
#if OKC_HOPPER_CUTLASS
  cute::SM90::GMMA::MMA_64x64x32_F16E4M3E4M3_SS_TN<>::fma(
      desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15],
      scale_d ? cute::SM90::GMMA::ScaleOut::One : cute::SM90::GMMA::ScaleOut::Zero);
#else
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "%16, %17, p, 1, 1;\n"
      "}"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d));
#endif
}
template <int N>
__device__ __forceinline__ void fence_regs(uint32_t (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) fence_reg(x[i]);
}

// O[64 x 72] += P[64 x 32] V^T[32 x 72], P from registers (four E4M3 per register), V^T K-major in shared memory;
// with rows 64..71 of V^T set to E4M3 ones (0x38), accumulator columns 64..71 are the row sums of P. Inline PTX in
// both backends: CuTe 4.x instantiates no n72 FP8 atom. [verify]
__device__ __forceinline__ void wgmma_m64n72k32_e4m3_rs(float (&d)[36], const uint32_t (&a)[4], uint64_t desc_b) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35}, "
      "{%36,%37,%38,%39}, %40, 1, 1, 1;\n"
      "}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}

// O[64 x 64] += P[64 x 32] B[32 x 64], the n64 form of the above (no ones rows). [compiled]
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_rs(float (&d)[32], const uint32_t (&a)[4], uint64_t desc_b) {
#if OKC_HOPPER_CUTLASS
  cute::SM90::GMMA::MMA_64x64x32_F32E4M3E4M3_RS_TN<>::fma(
      a[0], a[1], a[2], a[3], desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11], d[12],
      d[13], d[14], d[15], d[16], d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25], d[26], d[27], d[28],
      d[29], d[30], d[31], cute::SM90::GMMA::ScaleOut::One);
#else
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, 1, 1, 1;\n"
      "}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
#endif
}

// ------------------------------------------------------------------ stmatrix (one warp; sm_90 and up)
// stmatrix.x4: thread t supplies for matrix m the b16 pair at (row t / 4; columns 2 (t % 4), +1), lanes 8m.. give
// the row addresses. [verify]
__device__ __forceinline__ void stsm_x4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}

}  // namespace okc
