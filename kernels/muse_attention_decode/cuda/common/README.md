# cuda/common: the shared Hopper building blocks

Owner: cuda-verify (PLAN.md). cuda-decode and the lead reuse these instead of writing their own; ask in
Handoffs for additions or changes. Everything here is sm_90a only.

| file | what |
|---|---|
| `okc_portable.cuh` | the architecture-independent blocks (sm_80 and up, no CUTLASS, no sm_90a guard; also builds for the 5070): the merge atomics and the acquire-release ticket, E4M3 packing and unpacking (fp32 and f16x2 forms, the 4-byte unpack), ex2, mma.sync m16n8k16, ldmatrix, shared-memory loads and stores (32, 64, 128 bits), the 128-byte swizzle, quad reductions |
| `okc_hopper.cuh` | includes the above and adds the Hopper-only pieces: wgmma atoms (fp32 and f16 accumulators), descriptors and fences; mbarrier; cp.async with the mbarrier arrive; setmaxnreg; named barriers; the async-proxy fence; stmatrix |
| `build.py` | the load_inline recipe: `load(stem, cuda_src, cpp_decl, functions)`, `embed(src)` (inlines the header for a single-file submission), `cutlass_include()` |
| `selftest.cu`, `selftest.py` | the hardware self-test: one CTA with the real role split, every block checked against torch, built with both backends |
| `compile_offline.sh` | the CPU-only sm_90a compile of any module in the judge image, with ptxas's report and the SASS census |

## Status (Thu Oct 29 2026, about 11 pm ET by `date`; the entries below written earlier carried a wrong clock)

- The header is split: `okc_portable.cuh` (no CUTLASS, no arch guard) under `okc_hopper.cuh`; cuda-decode's kernel
  builds on the portable header (same SASS counts and registers, by its report), the verify kernel on the Hopper one.
  `build.embed()` inlines both.

- **Hardware-tested on the box (H100, judge image), both backends:** `selftest.py` passes 16 of 16 checks with the
  CUTLASS backend and with the inline-PTX backend: the SS wgmma (A and B descriptors, the accumulator layout),
  the RS wgmma with ones rows (the A-fragment layout, the V^T descriptor, row sums), the ldmatrix.trans + byte
  permute + stmatrix transpose in the verify kernel's key order, mma.sync m16n8k16, E4M3 to f16 for every byte,
  ex2, the v2/v4 float reds, the acquire-release ticket, the mbarrier ring (producer cp.async arrive, consumer
  arrive), setmaxnreg and the named barriers.
- **In production use:** cuda/verify/verify_kernel.cu is written on this header (the inline-PTX versions of these
  blocks are what it passed the judge's cases and compute-sanitizer with; the header port is re-validated on the
  box before v041).
- **Backends.** `OKC_HOPPER_CUTLASS` defaults to 1 when `<cute/arch/mma_sm90_gmma.hpp>` and
  `<cutlass/arch/barrier.h>` are on the include path (build.py adds the image's flashinfer copy, CUTLASS 4.5.0;
  deep_gemm 4.2.1 and tilelang 4.1.0 have the same names). The two backends compile to the same instructions
  (same QGMMA/LDGSTS/LDSM/STSM/SYNCS counts in the self-test's SASS). The n72 FP8 wgmma (the ones-row PV) is
  inline PTX in both: CuTe instantiates no n72 FP8 atom.

## Using it

```cpp
#include "okc_hopper.cuh"      // build.embed() inlines it; compile_offline.sh has the directory on the include path
using namespace okc;
```

```python
import sys; sys.path.insert(0, "kernels/muse_attention_decode/cuda/common"); import build
src = build.embed(open("my_kernel.cu").read())                  # one string: the submission carries this
mod = build.load("okc_mykernel", src, CPP_DECL, ["my_launch"])  # sm_90a, CUTLASS include root, hashed name
```

A submission file cannot import build.py: copy its two rules into the file (an explicit `-gencode=arch=compute_90a,
code=sm_90a` in `extra_cuda_cflags`, the include root from `importlib.util.find_spec("flashinfer")` as in
cuda/verify/make_variant.py). Never touch `os.environ`: the judge's static check rejects it (our lint does too).

Offline check of a module in the judge image on this machine (CPU only, about 40 s):

    MSYS_NO_PATHCONV=1 docker run --rm -v "<repo>:/work" -v "<outdir>:/out" -w /work \
        lmsysorg/sglang@sha256:a0ae9cefecc0fb68e74a6f3b7f338eb80a53e3e6df4637ec2f024abc5fec07af \
        bash kernels/muse_attention_decode/cuda/common/compile_offline.sh <file.cu> [-DOKC_HOPPER_CUTLASS=0]

## The blocks and their contracts (short; the header's comments have the detail)

- **Layouts.** Tiles are `[rows][128 B]`, 1024-byte aligned, chunk c of row r at `sw128(r, c)` =
  `r*128 + ((c ^ (r & 7)) << 4)`. `desc_sw128(addr)` describes such a tile for wgmma (SWIZZLE_128B, SBO 1024);
  `+ 4` moves to the other 64-byte half of the rows, `+ 2` one 32-byte k-step. cp.async placement, ldmatrix and
  stmatrix addresses and the descriptors all use the same `sw128`.
- **Fragments.** Accumulator: thread (warp w, lane l) holds rows `16w + l/4` and `+ 8`; `d[4i], d[4i+1]` are
  columns `8i + 2(l%4) + {0,1}` of the first row, `d[4i+2], d[4i+3]` of the second. A from registers (8-bit, k32):
  `a0` = first row, k `4(l%4)..+3` (low byte first); `a1` = second row; `a2`, `a3` = the same at k + 16.
- **Ring.** `mbar_init(full, producer threads)`, `mbar_init(empty, consumer warps)`; the producer issues its
  copies then `cp_async_mbar_arrive_noinc(full)`; consumers `mbar_wait(full, (gx/ST) & 1)`, then
  `fence_proxy_async()` before any wgmma reads the tile; after their last read each warp's lane 0 does
  `mbar_arrive(empty)`; the producer waits `mbar_wait(empty, ((gx/ST) - 1) & 1)` from tile ST on.
- **Writers of shared memory read by wgmma** (`st.shared`, `stmatrix`) call `fence_proxy_async()` and then
  barrier with the readers.
- **wgmma group:** `fence_regs(acc)` (and the A registers), `wgmma_fence()`, the atoms, `wgmma_commit()`,
  `wgmma_wait<0>()`, `fence_regs(acc)`; nothing in flight across a loop edge (ptxas C7515).
- **setmaxnreg:** `__launch_bounds__(384, 2)` gives 80 x 384 registers; producers `reg_dealloc<32>()`, consumers
  `reg_alloc<104>()` (exactly the pool); all warps of a warpgroup execute it.
- **Named barriers:** ids 1..15 with a thread count; exited threads do not count, so a warpgroup can barrier
  alone after the producers return.
- **E4M3:** `pack_e4m3x4(x0..x3)` (round to nearest, saturate at 448, x0 lowest byte), `e4m3x2_to_f16x2`,
  `any_e4m3_above_256(p0..p3)` for the lazy-offset overflow test (P must stay at or under 256 = 0x78).
- **Merge:** `red_add_f32x2/x4` into a zeroed workspace, a CTA or warpgroup barrier, one thread's
  `atom_add_acq_rel_gpu(counter, keys)`; the last arriver `fence_acq_rel_gpu()`, reads with `__ldcg`, and zeroes
  exactly what each thread read (the Oct 29 Triton lesson: never zero what another thread may still be reading).

## Pitfalls met so far

- Shared-memory placement and barrier ids must use a head's index within the CTA, global memory the global head
  index; mixing them was an illegal address on the dp-heads case (eight head pairs), invisible on tp8.
- The judge's static check rejects `os.environ`; set the arch through `extra_cuda_cflags` instead.
- `cvt.rn.satfinite.e4m3x2.f32 d, a, b` puts `a` in the upper byte.
- CuTe 4.x names: `cute::SM90::GMMA::MMA_64x64x32_F32E4M3E4M3_SS_TN<>::fma(...)` (class templates, so `<>`),
  `cute::SM90::GMMA::ScaleOut`, `cute::SM90::GMMA::LayoutType`, `cute::GmmaDescriptor`,
  `cutlass::arch::cpasync_barrier_arrive_noinc`.
