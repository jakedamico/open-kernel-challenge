// Hardware self-test of okc_hopper.cuh: one 384-thread CTA with the real role split (a producer warpgroup
// feeding a tile through cp.async and an mbarrier, two consumer warpgroups) exercises every block and writes
// results that selftest.py checks against torch: the SS wgmma (A and B descriptors, the accumulator layout), the
// RS wgmma with ones rows (the A-fragment layout, row sums), the ldmatrix.trans + byte-permute + stmatrix
// transpose in the verify kernel's key order, mma.sync m16n8k16, the E4M3 conversions, ex2, the vector reds and
// the acquire-release ticket. Built twice by selftest.py, with the CUTLASS backend and with the PTX one.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "okc_hopper.cuh"

using namespace okc;

namespace {

constexpr int ROWB = 128;
constexpr int SMEM = 1024 + 64 * ROWB /*A*/ + 64 * ROWB /*B*/ + 72 * ROWB /*VT*/ + 72 * ROWB /*VT scratch*/ + 64;

struct Args {
  const uint8_t* a;      // [64][128] E4M3: rows x (head 0 | head 1) K-major operands
  const uint8_t* b;      // [64][128] E4M3: keys x (head 0 | head 1)
  const uint8_t* vt;     // [72][128] E4M3: dims (+ 8 ones rows) x (head 0 keys | head 1 keys)
  float pscale;          // P[row][k] = e4m3(pscale * ((row * 7 + k * 13) % 61))
  float* out_s;          // [2][64][64]
  float* out_o;          // [2][64][72]
  uint8_t* out_vt;       // [2][72][128]: the transpose of b (as V) built like the verify kernel, both heads
  float* out_mma;        // [16][8]
  float* out_cvt;        // [256]
  float* out_ex2;        // [64]
  float* out_red;        // [8]
  int32_t* out_ticket;   // [4]
  int32_t* out_flags;    // [4]: 0 = backend (1 CUTLASS), 1 = producer finished
};

__device__ __forceinline__ float pval(int row, int k, float pscale) { return pscale * static_cast<float>((row * 7 + k * 13) % 61); }

__global__ void __launch_bounds__(384, 1) selftest_kernel(const Args A) {
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  const uint32_t sA = base, sB = sA + 64 * ROWB, sVT = sB + 64 * ROWB, sVT2 = sVT + 72 * ROWB, sBar = sVT2 + 72 * ROWB;
  uint64_t* empty_bar = reinterpret_cast<uint64_t*>(smem_raw + (sBar + 8 - raw));
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    mbar_init(sBar, 128);          // full: one cp.async arrive per producer thread
    mbar_init(empty_bar, 8);       // empty: one arrive per consumer warp (generic-pointer form)
    A.out_flags[0] = OKC_HOPPER_CUTLASS;
  }
  fence_proxy_async();
  __syncthreads();

  if (warp >= 8) {
    reg_dealloc<32>();
    const int p = tid - 256, r = p >> 3, ch = p & 7;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = 16 * i + r;
      const bool valid = row < 60;   // rows 60..63 arrive as zeros
      cp_async_16_zfill(sB + sw128(row, ch), A.b + row * ROWB + ch * 16, valid);
    }
    cp_async_mbar_arrive_noinc(sBar);
    mbar_wait(empty_bar, 0);
    if (p == 0) A.out_flags[1] = 1;
    return;
  }

  reg_alloc<104>();
  const int hl = tid >> 7, ct = tid & 127, cw = ct >> 5, c = lane & 3;
  // A tile: thread ct copies 32 bytes of row ct / 2, half ct & 1, of head hl.
  {
    const int row = ct >> 1, half = ct & 1;
    const uint4* src = reinterpret_cast<const uint4*>(A.a + row * ROWB + hl * 64 + half * 32);
    sts_u128(sA + sw128(row, 4 * hl + 2 * half), src[0]);
    sts_u128(sA + sw128(row, 4 * hl + 2 * half + 1), src[1]);
  }
  // V^T tile: rows 0..71 of head hl's half.
  if (ct < 72) {
    const uint4* src = reinterpret_cast<const uint4*>(A.vt + ct * ROWB + hl * 64);
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) sts_u128(sVT + sw128(ct, 4 * hl + cc), src[cc]);
  }
  fence_proxy_async();
  named_bar_sync(1 + hl, 128);
  mbar_wait(sBar, 0u);
  fence_proxy_async();

  // SS wgmma: S = A_h B_h^T over k = 0..63.
  float S[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) S[i] = 0.f;
  wgmma_fence();
  {
    const uint64_t da = desc_sw128(sA) + 4 * hl, db = desc_sw128(sB) + 4 * hl;
    wgmma_m64n64k32_e4m3_ss(S, da, db, 0);
    wgmma_m64n64k32_e4m3_ss(S, da + 2, db + 2, 1);
  }
  wgmma_commit();
  wgmma_wait<0>();
  fence_regs(S);
  const int r0 = 16 * cw + (lane >> 2), r1 = r0 + 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
      A.out_s[(hl * 64 + r0) * 64 + 8 * i + 2 * c + bb] = S[4 * i + bb];
      A.out_s[(hl * 64 + r1) * 64 + 8 * i + 2 * c + bb] = S[4 * i + 2 + bb];
    }
  }

  // RS wgmma: O = P V^T with P in the natural A-fragment layout.
  float O[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) O[i] = 0.f;
  uint32_t a0[4], a1[4];
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    uint32_t* a = s ? a1 : a0;
    a[0] = pack_e4m3x4(pval(r0, 32 * s + 4 * c, A.pscale), pval(r0, 32 * s + 4 * c + 1, A.pscale), pval(r0, 32 * s + 4 * c + 2, A.pscale), pval(r0, 32 * s + 4 * c + 3, A.pscale));
    a[1] = pack_e4m3x4(pval(r1, 32 * s + 4 * c, A.pscale), pval(r1, 32 * s + 4 * c + 1, A.pscale), pval(r1, 32 * s + 4 * c + 2, A.pscale), pval(r1, 32 * s + 4 * c + 3, A.pscale));
    a[2] = pack_e4m3x4(pval(r0, 32 * s + 16 + 4 * c, A.pscale), pval(r0, 32 * s + 16 + 4 * c + 1, A.pscale), pval(r0, 32 * s + 16 + 4 * c + 2, A.pscale), pval(r0, 32 * s + 16 + 4 * c + 3, A.pscale));
    a[3] = pack_e4m3x4(pval(r1, 32 * s + 16 + 4 * c, A.pscale), pval(r1, 32 * s + 16 + 4 * c + 1, A.pscale), pval(r1, 32 * s + 16 + 4 * c + 2, A.pscale), pval(r1, 32 * s + 16 + 4 * c + 3, A.pscale));
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) { fence_reg(a0[i]); fence_reg(a1[i]); }
  wgmma_fence();
  {
    const uint64_t dv = desc_sw128(sVT) + 4 * hl;
    wgmma_m64n72k32_e4m3_rs(O, a0, dv);
    wgmma_m64n72k32_e4m3_rs(O, a1, dv + 2);
  }
  wgmma_commit();
  wgmma_wait<0>();
  fence_regs(O);
#pragma unroll
  for (int i = 0; i < 9; ++i) {
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
      A.out_o[(hl * 64 + r0) * 72 + 8 * i + 2 * c + bb] = O[4 * i + bb];
      A.out_o[(hl * 64 + r1) * 72 + 8 * i + 2 * c + bb] = O[4 * i + 2 + bb];
    }
  }

  // The transpose: tile B as V (keys x dims), V^T into the scratch tile in the verify kernel's key order.
  {
    const int m = lane >> 3, rr = lane & 7;
    const int dim = 16 * cw + 2 * rr + (m & 1);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int key = 32 * s + lane;
      uint32_t q0, q1, q2, q3;
      ldsm_x4_trans(sB + sw128(key, 4 * hl + cw), q0, q1, q2, q3);
      const uint32_t e0 = __byte_perm(q0, q1, 0x6420), o0 = __byte_perm(q0, q1, 0x7531);
      const uint32_t e1 = __byte_perm(q2, q3, 0x6420), o1 = __byte_perm(q2, q3, 0x7531);
      stsm_x4(sVT2 + sw128(dim, 4 * hl + 2 * s + (m >> 1)), e0, o0, e1, o1);
    }
  }
  named_bar_sync(1 + hl, 128);
  if (ct < 72) {
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      const uint4 v = (ct < 64) ? lds_u128(sVT2 + sw128(ct, 4 * hl + cc)) : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(A.out_vt + (hl * 72 + ct) * ROWB + hl * 64 + cc * 16) = v;
    }
  }

  // mma.sync m16n8k16 f16 (warp 0 of head 0): A[row][k] = (row + k) / 16, B[k][col] = (k - col) / 8.
  if (hl == 0 && cw == 0) {
    const int g = lane >> 2;
    auto h2 = [](float x, float y) { __half2 v = __floats2half2_rn(x, y); return *reinterpret_cast<uint32_t*>(&v); };
    uint32_t a[4], b[2];
    a[0] = h2((g + 2 * c) / 16.f, (g + 2 * c + 1) / 16.f);
    a[1] = h2((g + 8 + 2 * c) / 16.f, (g + 8 + 2 * c + 1) / 16.f);
    a[2] = h2((g + 2 * c + 8) / 16.f, (g + 2 * c + 9) / 16.f);
    a[3] = h2((g + 8 + 2 * c + 8) / 16.f, (g + 8 + 2 * c + 9) / 16.f);
    b[0] = h2((2 * c - g) / 8.f, (2 * c + 1 - g) / 8.f);
    b[1] = h2((2 * c + 8 - g) / 8.f, (2 * c + 9 - g) / 8.f);
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    mma_m16n8k16_f16(d, a, b);
    A.out_mma[g * 8 + 2 * c] = d[0];
    A.out_mma[g * 8 + 2 * c + 1] = d[1];
    A.out_mma[(g + 8) * 8 + 2 * c] = d[2];
    A.out_mma[(g + 8) * 8 + 2 * c + 1] = d[3];
  }
  // E4M3 -> f16 for every byte value, ex2, the vector reds.
  if (hl == 0) {
    const uint16_t pair = static_cast<uint16_t>((2 * ct) | ((2 * ct + 1) << 8));
    const uint32_t f = e4m3x2_to_f16x2(pair);
    const __half2 hv = *reinterpret_cast<const __half2*>(&f);
    const float2 fv = __half22float2(hv);
    A.out_cvt[2 * ct] = fv.x;
    A.out_cvt[2 * ct + 1] = fv.y;
    if (ct < 64) A.out_ex2[ct] = ex2_approx(ct / 8.f - 4.f);
  }
  red_add_f32x2(A.out_red, 1.f, 2.f);
  red_add_f32x4(A.out_red + 4, 1.f, 2.f, 3.f, 4.f);
  // The ticket, after a barrier over both consumer warpgroups.
  named_bar_sync<3, 256>();
  if (ct == 0) {
    const int old = atom_add_acq_rel_gpu(A.out_ticket, 1);
    A.out_ticket[1 + hl] = old;
  }
  // Release the tile to the producer.
  __syncwarp();
  if (lane == 0) mbar_arrive(empty_bar);
}

}  // namespace

void selftest(torch::Tensor a, torch::Tensor b, torch::Tensor vt, double pscale, torch::Tensor out_s, torch::Tensor out_o,
              torch::Tensor out_vt, torch::Tensor out_mma, torch::Tensor out_cvt, torch::Tensor out_ex2,
              torch::Tensor out_red, torch::Tensor out_ticket, torch::Tensor out_flags) {
  Args A;
  A.a = a.data_ptr<uint8_t>();
  A.b = b.data_ptr<uint8_t>();
  A.vt = vt.data_ptr<uint8_t>();
  A.pscale = static_cast<float>(pscale);
  A.out_s = out_s.data_ptr<float>();
  A.out_o = out_o.data_ptr<float>();
  A.out_vt = out_vt.data_ptr<uint8_t>();
  A.out_mma = out_mma.data_ptr<float>();
  A.out_cvt = out_cvt.data_ptr<float>();
  A.out_ex2 = out_ex2.data_ptr<float>();
  A.out_red = out_red.data_ptr<float>();
  A.out_ticket = out_ticket.data_ptr<int32_t>();
  A.out_flags = out_flags.data_ptr<int32_t>();
  cudaFuncSetAttribute(selftest_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  selftest_kernel<<<1, 384, SMEM, at::cuda::getCurrentCUDAStream()>>>(A);
}
