# Keep CUDA C++, drop the 36-second build tax

Nothing beats CUDA C++ with inline PTX for muse_attention_decode on the judge's H200. Every alternative compiles through the same PTX and ptxas path, so at best it matches CUDA's ceiling, or it cannot run in the judge image at all. Below PTX there is little to work with. No mature SASS assembler exists for sm_90. The one famous Hopper SASS patch, DeepGEMM's yield/reuse flip, was retired once nvcc 12.9 began doing the same thing itself. Nobody has published a hand-tuned Hopper control code beating ptxas. And the decode loop leaves about two-thirds of its issue slots idle, so instruction-level tuning has little to act on. In every published case where a DSL beat a hand-written Hopper kernel, the DSL kernel also had the better algorithm, tile shape or launch structure. On this board the language gap is really a feature gap. CUDA beats the best Triton by 1.18 to 1.23x on full decode and by 1.65 to 1.75x on full verify, because Triton hides warp specialization, async wgmma depth and in-shared-memory FP8 transposes. Within CUDA itself, design spreads results even further: our CUDA verify runs 1.5x slower than vjeux's CUDA verify. So the main line stays as it is. What does need to change is the build. **The "about 36 s per load_inline module" is torch's own headers, not nvcc.** In the judge image, built CPU-only, our real decode kernel compiled to **byte-identical SASS in 2.2 s instead of 36 to 44 s** using `load_inline` without torch headers and a ctypes handle. That removes the one-module-per-agent rule and speeds up every box iteration. One more correction: the record says the judge rejects `os.environ`. It does not. Our own lint does.

## Inline PTX is the lowest layer worth touching, and SASS offers no lever

Everything Hopper-specific that our kernels need is PTX, and CUDA C++ reaches it only through `asm volatile`. CCCL's `cuda::ptx` in the image's CUDA 13.0 wraps mbarriers, bulk copies and fences, but not wgmma, setmaxnreg, elect.sync or createpolicy. CUTLASS is the same thing in library form: `reg_reconfig.h` issues setmaxnreg through inline assembly, and `mma_sm90_gmma.hpp` holds 320 `wgmma.mma_async` asm strings ([below-CUDA note §1](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/below_cuda_ptx_sass.md); [header grep](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/artifacts/below_cuda_probe/out_cutlass_wrappers.txt)). So "inline PTX" is not a layer below CUTLASS. It is CUTLASS's own layer.

A probe kernel compiled for sm_90a with ptxas 13.0 shows the PTX-to-SASS mapping is direct:

| PTX | SASS on sm_90a |
|---|---|
| `cp.async…L2::128B` | `LDGSTS.E.BYPASS.LTC128B` |
| `cp.async.mbarrier.arrive.noinc` | `ARRIVES.LDGSTSBAR` |
| `setmaxnreg` | `USETMAXREG.TRY_ALLOC/DEALLOC.CTAPOOL` |
| `mbarrier.try_wait` with a time hint | `SYNCS.PHASECHK.TRANS64.TRYWAIT`, then an explicit `NANOSLEEP.SYNCS` on the miss path |

The last row is a batch-1 detail worth knowing: a large hint adds wake-up latency to a spinning consumer. ptxas 13.0, 13.3 and 13.4 emitted byte-identical SASS for this probe ([probe SASS](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/artifacts/below_cuda_probe/out_probe_ptxas.txt)).

Below PTX the tooling is thin and young. NVIDIA ships only disassemblers. CuAssembler supports **sm_60 through sm_86 and stops there**; its last commit was in April 2023 ([CuAssembler](https://github.com/cloudcores/CuAssembler)). Three projects target Hopper, and none is reviewed or ready to bet a five-day schedule on. **sass-dec**, a 2026 research codebase, has an sm_90 assembler that **passes 83 of its 123 tests on an H20** ([sass-dec port notes](https://github.com/cicuvc/nvidia-sass-document/blob/notes/consolidate-phase0-3/notes/sm90/arch/assembler_sm90_port.md)). **F2Asm** (August 2026) reports exact round-trip encoding for SM90, but its released code is a pilot with no SASS front end ([arXiv 2608.20532](https://arxiv.org/abs/2608.20532); [f2asm](https://github.com/JiadingGai/f2asm)). A CuAssembler fork has a `custom-sm90` directory of unknown coverage ([xuwd1/CuAssembler](https://github.com/xuwd1/CuAssembler/tree/master/custom-sm90)).

The one well-known Hopper SASS edit needed no assembler. DeepGEMM's script ran `cuobjdump`, found runs of 16 or more FFMAs, and XOR-ed `0x0800200000000000` into the high word of selected FFMAs in the first 9/16 of each run. That flips the yield bit and clears the operand-B reuse flag. DeepSeek reported "**10%+ in some cases**" on compute-bound FP8 GEMMs and published no table ([DeepGEMM README](https://github.com/deepseek-ai/DeepGEMM/blob/a6d97a1c1b48a7a9d7994d0e155ee6f11d0a3f07/README.md); [interleave_ffma.py](https://github.com/deepseek-ai/DeepGEMM/blob/bfe983c4c27634d5f696fd613154c965c110385e/deep_gemm/jit/interleave_ffma.py)). They then removed it, because "**NVCC 12.9 will automatically do the FFMA interleaving**" ([PR #112](https://github.com/deepseek-ai/DeepGEMM/pull/112)). Our toolchain is 13.0.

The sm_90 control word has been reverse-engineered: a six-scoreboard wait mask, read and write barriers, a stall and yield field, and reuse flags. Across about 870,000 reuse operands in cuBLAS, ptxas never emitted a read-modify-write reuse hazard ([sass-dec control codes](https://github.com/cicuvc/nvidia-sass-document/blob/notes/consolidate-phase0-3/notes/sm90/arch/control_codes.md)). The only measured wins from reordering SASS come from Ampere: CuAsmRL reports **9% on average, up to 26%**, on an A100 ([arXiv 2501.08071](https://arxiv.org/abs/2501.08071)). No one has published a hand-tuned control code beating ptxas on Hopper, for any kernel.

The workload explains why. Take b32 full decode, assuming 4 schedulers per SM at about 1.98 GHz. vjeux's 12.0 warp-instructions per (key, KV head) need about **59 µs of issue, roughly 35% of his 165.9 µs**. Our old Triton loop's 20.7 need about half of its 204 µs. Neither is issue-bound. At b16, his kernel already sits at the loads-only ceiling of the same gather: 86.4 µs against Madhavan's measured 88.4 ([below-CUDA note §7](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/below_cuda_ptx_sass.md); [Madhavan fd22fc8](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/fd22fc8)). The two measured attempts to push memory harder made it slower: L2 row prefetch cost +6 and +28%, and TMA row loads +2.7 and +6.7 µs ([Madhavan c0f3460](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/c0f3460)).

Verify is the one place where lower-level control plausibly pays. There ptxas 13.0 can still serialize wgmma conservatively (warning C7514, NVBUG 5431330; [NVIDIA forum](https://forums.developer.nvidia.com/t/ptxas-mysterious-warning-for-wgmma-mma-async-instruction-serialization/340610)). But the documented fix is PTX structure: the wait depth, and keeping accumulator reads out of the in-flight window, as vjeux's PVSPLIT does. Patching bits does not fix it.

ptxas flags barely move our code. We swept them over our CUDA decode kernel in the judge image:

| Build | Registers | SASS instructions | Spills (3 instances) |
|---|---|---|---|
| ptxas 13.0 default (`-O3`) | 128 | 11,992 | 36 B |
| `-O2`, `--allow-expensive-optimizations=false`, `--regAllocOptLevel=2` | 128 | byte-identical to default | 36 B |
| `--register-usage-level=0` | 128 | 12,136 | 28 B |
| ptxas 13.3 or 13.4 | 128 | 12,024 | 36 B |

Every build stays at 128 registers, and outside `-O1` and `-Ofc max` the instruction count moves by only −0.1 to +1.5% ([sweep](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/artifacts/below_cuda_probe/out_decode_ptxas_sweep.txt)). FA3 pins ptxas 12.8, and FlashMLA builds with `--register-usage-level=10` plus spill warnings ([FA3 setup.py](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/setup.py); [FlashMLA setup.py](https://github.com/deepseek-ai/FlashMLA/blob/main/setup.py)). Those are the real "below CUDA" dials, and they are worth a percent or so.

## Every DSL in the image shares CUDA's ceiling or sits below it

Every candidate except cuTile ends in PTX and ptxas. Its best case is therefore CUDA's ceiling minus whatever its operations cannot express, assembled by whichever ptxas its route uses. That assembler is a hidden variable between routes: Triton and Gluon assemble sm_90 with their bundled **ptxas 12.9** at PTX 8.8, load_inline and TileLang use the toolkit's **nvcc 13.0**, and CuTe DSL compiles in-process with an optional ptxas override ([DSL note §2](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/dsl_capabilities.md); [Gluon probe](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/artifacts/dsl_probe/probe_output.txt)). The table rates each language against what our verify kernel needs: FP8 wgmma with a register A operand, page-table cp.async gathers completed on mbarriers, setmaxnreg warp specialization and explicit wait depths.

| language | usable in the judge image | assembler | cold compile (CPU) | gaps for our kernel | blocker |
|---|---|---|---|---|---|
| CUDA C++ + inline PTX (load_inline) | yes | nvcc/ptxas 13.0 | 36–44 s default; 2.2 s lean (below) | none | none: the main line |
| CUTLASS/CuTe C++ headers | yes (4.2.1 in deep_gemm, others) | same | +1.5–2.5 s | FP8 GMMA atoms only K-major (`_SS_TN`, `_RS_TN`) | none; `cuda/common` already uses them |
| CuTe DSL 4.8.0 | yes | in-process; ptxas version unconfirmed | 0.43 s (trivial kernel) | none found: setmaxnreg, `cp_async_mbarrier_arrive_noinc`, 1D bulk copy, 8-bit ldmatrix/stmatrix, vote, `inline_ptx` | no OKC precedent; a new language mid-sprint |
| Gluon (Triton 3.8.0) | yes | ptxas 12.9 | 0.38–0.72 s | no m64n72 wgmma, no 1D bulk copy, no ldmatrix/stmatrix, no vote | triton#9433 RS-wgmma hazard under 12.9; #12169 setmaxnreg UB; process abort on a bad FP8 layout |
| TileLang 0.1.12 | yes (nvcc or NVRTC) | ptxas 13.0 | 3.5–4.1 s + 1–2 s import | FP8 GEMM silently falls back to mma.sync unless both operands are K-major | #3223 (1.81x slower in its repro) |
| cuTile 1.6.0rc5 | installed, cannot compile | `tileiras` (absent) | — | no warp roles, mbarriers or setmaxnreg | no compiler; Hopper needs CTK 13.3 |
| ThunderKittens 2, Mojo/MAX, Helion, Hidet, Tilus | not installed; no network | — | — | — | absent (Hidet archived) |
| Pallas Mosaic GPU | jax 0.4.38, CPU-only jaxlib | — | — | — | no GPU backend |

Sources: [DSL note §1, §3, §4](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/dsl_capabilities.md); [image inventory](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/artifacts/dsl_probe/image_inventory.txt); [tilelang#3223](https://github.com/tile-ai/tilelang/issues/3223); [cuTile release notes](https://docs.nvidia.com/cuda/cutile-python/generated/release_notes.html); [ThunderKittens](https://github.com/HazyResearch/ThunderKittens); [Pallas Mosaic GPU docs](https://docs.jax.dev/en/latest/jax.experimental.pallas.mosaic_gpu.html).

**CuTe DSL** is the only Python language with no gap on our list. It is isomorphic to CUTLASS C++, and FA4's SM90 forward ships with it in the image. That kernel splits producer and MMA warpgroups with setmaxnreg and gathers paged KV with `CopyG2SOp`. But it asserts "SplitKV not supported on SM 9.0" ([Megatron-LM #8584](https://github.com/NVIDIA/Megatron-LM/pull/8584)), and its paged path returns wrong output at some head dimensions ([flash-attention#2957](https://github.com/Dao-AILab/flash-attention/issues/2957)). So it is a library to learn from, not a kernel to call.

**Gluon** is the most interesting near-miss. In the judge image it compiled, in about 0.4 s for sm_90a, a warp-specialized kernel with a page-table cp.async producer, a 4-stage mbarrier ring with `.noinc` arrivals, `QGMMA.64x64x32` FP8 QK, register-A PV, and setmaxnreg 24/40 to 256 ([Gluon probe](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/artifacts/dsl_probe/probe_output.txt)). Its gaps are workarounds, not walls. vjeux's ones-row ΣP trick needs m64n72, which Gluon 3.8 lacks ([triton#12550](https://github.com/triton-lang/triton/issues/12550) is open), so Gluon would use N=64 plus a row sum; and its FP8 V^T lowers to 36 STS and 40 PRMT per thread per tile instead of ldmatrix.trans and stmatrix.

The risks sit exactly where our verify lives. When a warpgroup holds more than one partition, Triton 3.8.0's warp specialization emits different setmaxnreg instructions within it, which is undefined behavior, fixed only after 3.8.0 ([triton#12169](https://github.com/triton-lang/triton/issues/12169)). Its ptxas 12.9 carries the register-operand wgmma hazard: "Releases 3.5.0 through 3.8.0 fail 0/40" ([triton#9433](https://github.com/triton-lang/triton/issues/9433)). And no Hopper Gluon attention kernel exists anywhere to compare against. Gluon's own Hopper warp-specialization tutorial stops at an elementwise add ([tutorial 08](https://github.com/triton-lang/triton/blob/v3.8.0/python/tutorials/gluon/08-warp-specialization.py)).

The absent languages add nothing the image lacks. ThunderKittens could enter only as pasted MIT header source, which is a reuse decision for Jake, and its Hopper primitives are the same wgmma, TMA and mbarrier wrappers the image's CUTLASS headers already provide ([DSL note §3](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/dsl_capabilities.md)). Modular keeps a warp-specialized SM90 MHA in Mojo ([mha.mojo](https://github.com/modular/modular/blob/main/max/kernels/src/nn/attention/gpu/nvidia/sm90/mha.mojo)), but with no network it cannot be installed.

## Measured DSL wins over CUDA are design wins

Every documented case of a DSL beating hand-written CUDA or CUTLASS on Hopper credits something other than the language:

| case | margin | what the authors credit |
|---|---|---|
| TileLang over FA3 at short sequences | 1.36x | FA3's "fixed tile sizes" ([TileLang paper](https://arxiv.org/html/2504.17577)) |
| ThunderMLA (ThunderKittens) over FlashMLA | 20–35% | launch teardown, tail effects, a makespan scheduler ([ThunderMLA](https://hazyresearch.stanford.edu/blog/2025-03-04-thundermla)) |
| ThunderKittens over FA3 backward | 10–40% | FA3's "9.6-way bank conflicts" ([TK paper](https://arxiv.org/html/2410.20399)) |
| vLLM's Triton backend vs FA3 | 98.6–105.9% | GQA packing, split-KV, a static grid; it started at 19.7% in the same language ([arXiv 2511.11581](https://arxiv.org/html/2511.11581v1)) |

When the design is held roughly fixed, the DSLs at best match FA3. A third-party Pallas Mosaic GPU FA3-style kernel measures **0.90 to 0.92x FA3** forward ([jax-linear-attention](https://github.com/jla-org/jax-linear-attention)). Tawa, an automatic-warp-specialization compiler for Triton, "matches" CUTLASS FA3 ([arXiv 2510.14719](https://arxiv.org/abs/2510.14719)). FA4's CuTe DSL rewrite credits its Blackwell gains to algorithm and pipeline co-design. The advantage it does attribute to CuTe DSL is compile time: **2.5 s against 55 s** for FA3's C++ templates ([FA4](https://arxiv.org/html/2603.05451v1)). No published Hopper decode measurement exists for CuTe DSL, Gluon, Pallas, Mojo or cuTile ([measured note Q1](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/measured_comparisons.md)).

Our own board shows the same pattern. Language moves the result less than design does:

| kernel | language | b32 full decode (µs) | b32 full verify (µs) |
|---|---|---|---|
| SGLang (FA3 + four small kernels) | CUTLASS C++ + Triton + JIT CUDA | 383–387 | 388–392 |
| ours v030 | Triton | 203.5 | 324.6 |
| best public Triton (infraax / tommyyliu) | Triton | 194.95 | 321.82 |
| ours v065 | CUDA C++ + PTX | 187.4 | 275.5 |
| vjeux v298 | CUDA C++ + PTX | 165.9 | 183.8 |

Sources: [CLAUDE.md](../CLAUDE.md); [status log, v040 and v065 entries](../data/status_log.md); [techniques report](H200%20attention%20decode%20techniques.md); [Madhavan c543af5](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/c543af5).

CUDA C++ spans 2.3x on b32 full decode: FA3, a CUTLASS kernel, reaches about 1.7 TB/s at page size 1 (an upper bound, since four small kernels share its time), and vjeux's hand-written CUDA about 3.95 TB/s. Our own CUDA verify runs **1.50x slower than vjeux's CUDA verify** and only 1.18x faster than our Triton.

The language matters only where it hides a Hopper feature the design needs. FA3's ablation credits warp specialization plus pingpong scheduling with +16% (570 → 661 TFLOPS; [FA3](https://arxiv.org/html/2407.08608v2)). Plain Triton loses three such features on this problem. It waits on every wgmma at once (`pendings = 0`), so there is no async depth to overlap softmax with. It transposes FP8 V in registers to meet wgmma's K-major rule, which made our Triton FP8-PV verify slower, 487 against 352 µs. And its 3.8 pipeliner drops indirect loads from the schedule unless page ids are carried as plain registers. Those features stack into the **1.65 to 1.75x CUDA-over-Triton gap on full verify**. On full decode, where the consumer stays on f16 mma.sync and Triton can be coaxed to pipeline, the gap is only 1.18 to 1.23x ([measured note Q3](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/measured_comparisons.md)). No public entrant has submitted CuTe DSL, Gluon or TileLang for attention, and every public attention entry at 2.2x or above is CUDA with inline PTX built at run time ([rules note §5](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/rules_and_image.md)).

## The judge polices behavior, not compilers

The kernel rules name no forbidden language or toolchain. A submission "can import and build on anything in the image, including PyTorch, Triton, FlashInfer, DeepGEMM, TileLang, CuTe DSL and CUTLASS". Native CUDA goes through "`load_inline` (which uses nvcc)" ([llms.txt](https://openkernelchallenge.dev/llms.txt)). Before running, the judge rejects a fixed list of behaviors: patching timing, reading harness frames, touching harness I/O or secrets, editing loaded modules, importing the reference, starting processes, using the network ([TASK.md](../problems/muse_attention_decode/TASK.md)). The rules say nothing about inline PTX, cubins, NVRTC, SASS patching, compile flags or environment variables. The only binary ban is in the serving track's patch rules. Everything else falls under the spirit clause, "real speedups that can be upstreamed", with human review of the top entries ([llms.txt](https://openkernelchallenge.dev/llms.txt)).

"Starts processes" has to mean the submission's own code. load_inline runs ninja and nvcc through `subprocess`, and Triton runs ptxas the same way, and both pass every judged run we have. Our 46 finished judge jobs all came back with empty `flagged` and `rejected` lists ([rules note §2](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/rules_and_image.md)). The judge's worker also runs SGLang's baseline "in a process of its own so a submission can't reach it" ([judge worker.py, hash-identical to our records'](https://github.com/msaroufim/openkernelchallenge-audit/blob/0a68efe/evaluator/worker.py)). That matters for the next question: nothing a submission sets in its own process reaches the baseline's FusedQKNorm Triton kernel ([baseline.py](../problems/muse_attention_decode/baseline.py)).

Judged precedent sorts the options:

| status | technique | basis |
|---|---|---|
| **allowed** | inline PTX with sm_90a-only features | vjeux, zhebrak, our v040 and v065 |
| **allowed** | `-Xptxas` and other nvcc flags | alygg77's judged `-Xptxas=-v` |
| **allowed** | an nvcc build loaded with ctypes | zhebrak's scored 2.2418x |
| **allowed** | Gluon's Hopper TMA, mbarrier, warpgroup_mma and warp_specialize | tommyyliu's checked bf16_proj |
| **allowed** | CuTe DSL, TileLang, CUTLASS | named in the rules; no attention precedent |
| **allowed in practice** | zlib-compressed CUDA source | alygg77; it costs reviewers readability |
| **gray, low risk** | NVRTC at run time | in-process, compiles readable source; not the named route, no precedent |
| **gray, high review risk** | an embedded precompiled cubin, or SASS bytes patched into one | reviewers who "read and rerun the top entries" cannot read or rebuild it |
| **banned** | calling nvcc, ptxas or cuobjdump yourself | "starts processes" |

Sources: [rules note §6](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/rules_and_image.md); [zhebrak submission](https://github.com/zhebrak/muse-spark-kernels/blob/ff4d55a/winners/muse_attention_decode/submission.py); [tommyyliu Gluon source](https://github.com/tommyyliu/okc/blob/f134725/muse_bf16_proj/results/round7_selected_source.py). An embedded PTX blob would also have to stay at PTX ISA 9.0 or below for the judge's R580 driver to JIT it (our inference from the driver branch).

### Environment variables: the judge accepts them, our lint does not

The two notes disagree because they describe different checkers. The DSL note says `TRITON_PTXAS_PATH` is unavailable because "the lint rejects `os.environ`". It took that from our project memory, which calls the lint "the judge's rejection list". The rules note tested the judge's behavior directly and found the opposite. The records side with the rules note:

| construct | judge | our lint ([harness/lint.py](../harness/lint.py)) |
|---|---|---|
| `_os.environ.setdefault('TRITON_PTXAS_PATH', …)` at import (b012, v023p) | accepted: `{"ok": true, "flagged": [], "rejected": []}`; b012's PV_FP8=3 passed 24/24 under ptxas 13.3 ([b012](../kernels/muse_attention_decode/b012_ptxas133.py), [status log](../data/status_log.md)) | passed: it matches only the literal chain `os.environ`, not an alias |
| literal `os.environ.get("OKC_…")`, about 20 reads (zhebrak, scored 2.2418x) | accepted, no flags | 19 "touches secrets" errors |
| literal `os.environ.get("SK2_DELAY_ESC")` (alygg77, bf16_proj on the board) | accepted | error |
| `open(…, "w")` into torch's build directory (zhebrak) | accepted | error, "harness I/O" |
| `import ctypes` | accepted (zhebrak, alygg77) | warning |
| a literal `os.environ[...] = …` write | untested by anyone | error |

So environment variables, `TRITON_PTXAS_PATH` included, are available to a submission as far as the judge is concerned, and b012 proved the ptxas 13.3 swap works on the judge's H200. **The `os.environ` error is our own lint's stricter rule.** It is also inconsistent, since it misses aliases. Three places attribute it to the judge and should be corrected: PLAN.md's handoff ("never `os.environ` in a submission (the judge's static check)", [PLAN.md](../PLAN.md)), the docstring of `cuda/common/build.py` ([build.py](../kernels/muse_attention_decode/cuda/common/build.py)), and the project memory note.

Two residual uncertainties remain. The judge's `static_checks.py` and its daily screening are private, so "touches secrets" plausibly targets reads of credential-like names, and those should stay off-limits. And `triton.knobs.nvidia.ptxas`, the programmatic route, itself writes `TRITON_PTXAS_PATH` into `os.environ` and must be set before the first Triton compile ([rules note §6](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/rules_and_image.md)). For the CUDA modules none of this matters: the architecture goes in through `-gencode`, and load_inline's nvcc is the toolkit's 13.0 either way.

## The 36-second module tax is torch's headers, and load_inline can skip it

The judge rebuilds every module on every run. The same v040 bytes printed "built in 39.8 s" in their check and "40.1 s" in their scored run, and v065's verify module built in 39.0 s ([check record](../runs/20261029-223701-check-attention_decode/job.json); [v065 scored record](../runs/20261029-231957-submit-attention_decode/job.json); [rules note §4](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/rules_and_image.md)). Default load_inline compiles a `main.cpp` with `torch/extension.h` plus pybind bindings, and our `.cu` files also include `torch/extension.h`. A trivial kernel took **38.3 s** that way. Through `cpp_extension.load(is_python_module=False)` the same kernel took 1.99 s, and through NVRTC via `cuda.core.Program` it took 0.16 s ([rules note §4](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/rules_and_image.md)).

For this report we checked the obvious next step in the judge image, CPU-only. Calling load_inline itself with `functions=None, is_python_module=False, no_implicit_headers=True` builds a plain shared library and returns its path, which `ctypes.CDLL` opens. Then we built **our real decode kernel** (`cuda/decode/decode_kernel.cu`, three template instances) both ways in a cold container. The default route took **44.2 s and 36.3 s** in two runs. The lean route, with the torch launcher swapped for an `extern "C"` entry point taking a params pointer, a grid and a stream, took **2.2 s** both times. Both `.so` files hold the same three kernels with **byte-identical SASS**: 11,992 instructions and one md5 ([lean-build probe](../research_notes/Kernel%20languages%20beyond%20CUDA%20on%20H200/artifacts/lean_build_probe/out.txt)).

The lean route uses only the named API, and our code writes no files and calls no private helpers. Its one new piece, a ctypes-loaded nvcc library, has judged precedent in zhebrak's scored run ([submission](https://github.com/zhebrak/muse-spark-kernels/blob/ff4d55a/winners/muse_attention_decode/submission.py)). Our lint only warns on ctypes.

We did not test a GPU launch, CUDA-graph capture of the ctypes call, or a judge submission of this exact form. One box gate and one bundled check settle those.

The win is iteration speed more than the judge's budget. Fifteen minutes holds several 40-second modules, and v065 already carries two. But every source change on the box currently pays about 40 s before a `try` can time it. The lean route makes that 2 s. It also makes per-shape template instances and a separate module per agent nearly free. NVRTC loses its only advantage, compile speed, so it stays a gray route with nothing to recommend it.

## What changes in the plan

The plan's direction is right. The research changes its housekeeping, not its main line.

| change | why | owner, cost |
|---|---|---|
| Keep CUDA C++ with inline PTX via load_inline as the main line, Triton as shell and fallback; no DSL rewrite, no SASS editing, no shipped cubins | equal or better ceiling than any alternative; no evidence that SASS-level work helps a memory-bound Hopper loop; binaries carry review risk | all; none |
| Retire "one load_inline module per agent" and adopt the lean build: no torch headers in the `.cu`, an `extern "C"` launcher taking raw pointers and `torch.cuda.current_stream().cuda_stream`, `load_inline(..., functions=None, is_python_module=False, no_implicit_headers=True)`, `ctypes.CDLL(path)` | identical SASS in 2.2 s instead of 36–44 s on our decode kernel; box iterations and judge compiles both shrink | cuda-verify in `cuda/common/build.py`; one box gate with graphs, then a bundled check |
| Correct the `os.environ` record in PLAN.md, `build.py` and the memory note; Jake decides whether the lint keeps the error or narrows it to credential-like names | the judge accepted aliased writes (b012, v023p) and literal reads (zhebrak, alygg77); only our lint rejects them | docs agent; minutes |
| Add `-Xptxas --warn-on-spills,--warn-on-local-memory-usage` to every module; read C7510–C7515 on the verify build; A/B `--register-usage-level=0` once on the box | the decode kernel spills 12 B per instance; wgmma serialization is the one PTX-level verify risk ptxas reports | cuda agents; one box run |
| Keep Gluon as a contingency for full verify only, not a parallel effort; skip CuTe DSL and TileLang until after the close | Gluon expresses the producer ring but carries #9433 and #12169 in exactly 3.8.0, with compile-only evidence; CuTe DSL adds a language without adding a ceiling | lead; none now |

None of these changes touches the headroom, which sits in design, inside CUDA:

| shape | ours (v065) | vjeux | gap |
|---|---|---|---|
| full verify, b16 / b32 | 159.9 / 275.5 µs | 100.4 / 183.8 µs | 1.5 to 1.6x |
| full decode, b16 / b32 | 98.8 / 187.4 µs | 86.4 / 165.9 µs | 1.13 to 1.14x |

The batch-1 and sliding shapes, which carry the most score per microsecond, are the other front. On verify, cuda-verify's profile points at the XU pipe (exp2 and FP8 converts at 47%), producer spin on the ring and bank-conflicted transposes ([PLAN.md handoffs](../PLAN.md)). Each of those is a design fix in CUDA C++ and PTX that no other language would make easier.

## Conclusion

The question "is there anything faster than CUDA?" has two answers. For the kernel, no. On sm_90a every route ends in ptxas, the SASS layer has no mature tooling and no Hopper evidence of gains, and the measured gaps between kernels are gaps in design: a 2.3x spread inside CUDA C++ on one shape, and 1.5x between two CUDA verify kernels. For the work, yes. The slowest thing in our CUDA loop was torch's header compile, a 36-to-44-second tax per module that bought nothing in the binary. The record also carried a rule the judge never enforced. Both errors came from attributing a local habit (pybind bindings, a strict lint) to the platform.

The broader lesson matches the one the [earlier techniques report](H200%20attention%20decode%20techniques.md) drew from the drained Triton loop: check the constraint before designing around it. The cheapest wins left before Nov 4 come from removing friction around the CUDA line, not from leaving it. Those wins are faster rebuilds, accurate rules and ptxas warnings read on every build, and they leave the remaining days for the design work that separates 275 µs from 184 µs on full verify.
