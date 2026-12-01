# Fuse the step, unclog the loops

Two changes do most of the work from 1.37x to 2x, and both have judged public precedent. The first makes each step one launch: the owning split writes the new tokens, and the last split to finish merges the others and applies the norm·gate. The second rebuilds the full-context loops so they stop waiting on every outstanding copy at the top of each iteration. Against the judge's own records, the best public Triton time on each of the 12 scored shapes adds up to **1.83x**. Matching that everywhere is the realistic five-day Triton target. Beyond it, 2.0x needs one of two things: batch-1 latency beyond the public Triton entries (both batch-1 loads near 2.7x, against the public best of 2.61x on decode and 2.12x on verify), or a CUDA verify loop at vjeux's judged 100/184 µs (**2.09x** on top of the Triton level). The scoring rule sets the order. A microsecond off batch-1 sliding decode is worth **0.79% of the geomean, 14 times a microsecond off b32 full decode**. So launch fusion and batch-1 latency come first (×1.16 to ×1.39, estimated). The bandwidth work follows: ×1.06 for full decode, anchored on judged Triton times, and ×1.04 to ×1.08 for full verify, modeled. Several conclusions recorded in CLAUDE.md are wrong:

- **The full-decode loop is not at the memory path's limit.** Three other kernels run the same 655 MB at 3.3 to 3.95 TB/s on the judge.
- **Dual-head reads, deeper pipelines and the page prefetch were never really tested.** All were measured inside a loop whose SASS drains every cp.async each iteration.
- **FP8 PV is dead only in Triton.** vjeux's judged 2.6x kernel uses it on verify.
- **The decode "FP8 QK" is an f16 HMMA on the H200.**

vjeux's Apache-2.0 single-file CUDA kernel, judged at 2.56 to 2.61x and documented line by line in a public memo, is the shortest road past 2x. Whether to build on it is Jake's decision; the facts are in the first section. The plan spends the budget that opens at tonight's reset on correctness batches for ptxas 13.3 and the single-launch switches. Oct 30 and 31 go to the Triton route. A CUDA verify kernel is the Nov 1 to 3 stretch, gated on Modal, because a variant that faults wipes a whole check.

## The judge's records put public Triton at 1.83x and CUDA at 2.6x

Our own judge record of v019 reproduces the score to four digits. Each shape's measured replay overhead is subtracted (3.6 to 4.1 µs in that run; 3.65 to 4.61 µs across the records the notes parsed). Within each load, sliding is weighted 46 and full 16; SGLang's weighted time is divided by ours; the six loads are geomeaned. The subtracted medians give **1.370 against the judged 1.3696** ([judge record](../runs/20261029-155106-check-attention_decode/job.json); [TASK.md](../problems/muse_attention_decode/TASK.md); arithmetic in [score2.py](../research_notes/H200%20attention%20decode%20techniques/artifacts/report_calc/score2.py)).

Two consequences drive every ranking below. First, the overhead is subtracted once per graph, not per node. The judge's replay fields show a two-node graph costing **1.09 µs more** than a one-node graph after the subtraction (6,432 against 5,344 ns), so every launch we remove counts almost in full ([Madhavan judge JSON](https://github.com/Madhavan113/ParadigmKernelChallenge/blob/main/muse_attention_decode/profiles/submission.ebfbc78dbedb4e57.json)). Second, because each load's ratio is a ratio of weighted sums, a microsecond is worth very different amounts on different shapes:

| load | 1 µs off the sliding shape | 1 µs off the full shape |
|---|---|---|
| decode b1 | **0.79%** | 0.27% |
| decode b16 | 0.27% | 0.095% |
| decode b32 | 0.16% | 0.055% |
| verify b1 | **0.63%** | 0.22% |
| verify b16 | 0.19% | 0.064% |
| verify b32 | 0.11% | 0.038% |

These are geomean gains per microsecond at today's times, from our arithmetic on the judge rule. One microsecond off every shape is worth 2.9%.

The measured landscape is below. All numbers are overhead-subtracted medians in µs. The vjeux columns need a caveat. vjeux's full-shape times are firm: a judge check of the default kernel matched the code-comment numbers within about 3% ([Madhavan c543af5](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/c543af5)). The batch-1 and sliding times are not: the comments mix pod and judge measurements and never say raw or subtracted ([public_kernels.md §3](../research_notes/H200%20attention%20decode%20techniques/public_kernels.md)).

| shape (weight) | judge floor | SGLang | **ours v019** | tommyyliu 1.72x check | infraax 1.77x board | vjeux judged | vjeux code notes (basis unclear) |
|---|---|---|---|---|---|---|---|
| decode b1 sliding (46) | 0.11 | 21.17 | **10.23** | 6.94 | 8.00 | — | 6.5 |
| decode b1 full (16) | 4.27 | 31.65 | **31.56** | 16.25 | 15.53 | — | 12.0 |
| decode b16 sliding (46) | 1.65 | 27.23 | **14.37** | 10.69 | 12.93 | — | 9.2 |
| decode b16 full (16) | 63.18 | 201.73 | **134.75** | 109.32 | 106.52 | 86.4 | 88.7 |
| decode b32 sliding (46) | 3.29 | 31.74 | **19.53** | 16.80 | 16.77 | — | 13.1 |
| decode b32 full (16) | 126.35 | 386.70 | **244.74** | 199.86 | 194.95 | 165.9 | 166.1 |
| verify b1 sliding (46) | 0.12 | 23.09 | **11.83** | 10.94 | 9.54 | — | 9.6 |
| verify b1 full (16) | 4.28 | 36.77 | **42.19** | 29.29 | 21.14 | — | 19.75 |
| verify b16 sliding (46) | 1.86 | 29.95 | **20.82** | 20.98 | 17.25 | — | 15.85 |
| verify b16 full (16) | 63.39 | 206.53 | **199.11** | 165.64 | 165.66 | 100.4 | 103 |
| verify b32 sliding (46) | 3.72 | 35.07 | **29.84** | 24.89 | 25.76 | — | 15.50 |
| verify b32 full (16) | 126.78 | 392.06 | **352.07** | 321.82 | 325.76 | 183.8 | 184 |

Sources: [our judge record](../runs/20261029-155106-check-attention_decode/job.json), [tommyyliu check JSON](https://github.com/tommyyliu/okc/blob/f134725/muse_attention_decode/results/runs/check_bench12_1.72x.json), [infraax judge JSON](https://github.com/infraax/okc-kernel-challenge/blob/896b816/data/judge-runs/profiles/muse_attention_decode.1f0a0c8f29bb4a7b.json), [vjeux judged via Madhavan c543af5](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/c543af5) (raw or subtracted not stated, ±4 µs), and [vjeux v298 comments](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L4969-L5059).

Converting these to per-load ratios against our run's SGLang times shows where each kernel earns its score. Cross-run comparisons carry about 1% of baseline noise: tommyyliu's check reads 1.733 here and 1.717 against its own run.

| kernel | decode 1 | decode 16 | decode 32 | verify 1 | verify 16 | verify 32 | geomean |
|---|---|---|---|---|---|---|---|
| ours v019 (judged 1.3696) | 1.52 | 1.59 | 1.59 | 1.35 | 1.13 | 1.13 | **1.370** |
| tommyyliu 1.72x check | 2.56 | 2.00 | 1.93 | 1.70 | 1.30 | 1.25 | 1.733 |
| infraax 1.77x board | 2.40 | 1.95 | 1.97 | 2.12 | 1.36 | 1.23 | 1.789 |
| best public Triton time per shape | 2.61 | 2.04 | 1.97 | 2.12 | 1.36 | 1.25 | **1.832** |
| vjeux notes read as subtracted | 3.01 | 2.43 | 2.35 | 2.18 | 1.97 | 2.16 | 2.328 |
| vjeux notes minus 2.1 µs | 4.10 | 2.62 | 2.44 | 2.63 | 2.08 | 2.24 | **2.617** (judged 2.56 to 2.61) |

The next table is not measured. It stacks the public kernels' judged per-shape times onto ours, one technique group at a time, plus two modeled steps. Treat it as an estimate with the uncertainty of each row's weakest input.

| scenario (estimate) | what it assumes | geomean |
|---|---|---|
| S1 | one launch: batch-1 and sliding shapes at the best public Triton times | 1.660 |
| S2 | S1 + full decode b16/b32 at public Triton (106.5 / 195.0) | 1.767 |
| S3 | S2 + full verify b16/b32 at public Triton (165.6 / 321.8) | 1.832 |
| S4 | S3 + Triton verify trims at −15% (model) | 1.911 |
| S5 | S4 + batch-1 times halfway to vjeux's notes (model) | 2.010 |
| S6 | S4 + batch-1 at vjeux's notes minus 2.1 µs | 2.136 |
| C1 | S3 + vjeux's judged full verify (100.4 / 183.8), CUDA | 2.091 |
| C2 | C1 + vjeux's judged full decode (86.4 / 165.9), CUDA | 2.193 |
| C3 | S5 + vjeux's judged full verify, CUDA | 2.199 |

What 2.0x requires follows from the table. With the big loads at S4's level (2.04, 1.97, 1.54, 1.43), **2.0x needs both batch-1 loads near 2.70x**; at S3's level, 3.06x each. Decode-1 at 2.70x is only slightly better than the best public Triton (2.61x). Verify-1 at 2.70x needs its weighted time cut from the public best of about 777 µs to about 611 µs, which is vjeux territory (vjeux's notes imply 2.63x). Two routes follow.

**The Triton route** stacks the public Triton techniques and adds batch-1 work beyond them. Its realistic band is 1.75 to 2.0 (estimate). It builds on a kernel that already passes the judge, and every step can be validated offline in SASS and on the 5070 for logic.

**The CUDA route** runs to vjeux's judged 2.6x by re-implementing or building on that design. Its blocker is not ideas but testability: sm_90a code cannot run on the 5070 (no wgmma, setmaxnreg or bulk copies on sm_120), Modal is not installed on this machine, and a check whose variant faults loses all its output ([CLAUDE.md](../CLAUDE.md)).

A hybrid is available. The Triton kernel carries every shape, and one CUDA kernel handles only full verify at batch 16 and 32, where Triton evidence tops out at 1.25 to 1.36x.

### Facts for the reuse decision (not a recommendation)

**vjeux's licence and notices.** vjeux/okc-2026 ships the standard Apache License 2.0. It has no NOTICE file and no copyright header in `muse_attention_decode.py`. Apache §4 asks a redistributor of a derived file to include the licence, mark modified files and keep upstream notices; here there are none to carry ([LICENSE](https://github.com/vjeux/okc-2026/blob/f35a41e/LICENSE)).

**What the challenge says.** Every submission is licensed under Apache-2.0, and the submitter confirms "you have the right to" ([llms.txt](https://openkernelchallenge.dev/llms.txt)). The Official Rules license "the original code ... they own", "subject to applicable third-party rights and licenses". They allow disqualification for conduct "inconsistent with the spirit or intended operation of the Contest" ([terms.pdf](https://openkernelchallenge.dev/terms.pdf)). No document explicitly permits or forbids building on another participant's public code.

**The precedent.** Madhavan113 turned their entry into an attributed derived work of vjeux's v298, with a header naming the base repo and licence plus a NOTICE file. The commit landed ten seconds before the run that now sits at #118 with 2.5883x; that run was unscreened as of Oct 29 ([commit 5c08f5b](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/5c08f5b); [NOTICE](https://github.com/Madhavan113/ParadigmKernelChallenge/blob/721c627/NOTICE)).

**Duplicates.** Identical bytes return their earlier result ("the same code again returns its earlier result"). Whether that applies across teams is undocumented ([llms.txt](https://openkernelchallenge.dev/llms.txt)).

**Final placement and nearby shapes.** Positions come from medians of post-close reruns on the scored shapes and on nearby and held-out ones, and "an entry that's much slower on the nearby shapes gets a closer look" ([llms.txt](https://openkernelchallenge.dev/llms.txt)). vjeux's file has two such exposures:

- **SPEC misses.** Its seq_len speculation misses whenever a batch-1 page table is wider than seq + q_len. The result stays correct but costs an estimated 1 to 2 µs.
- **PyTorch fallback.** Several shape families fall back to a per-request PyTorch loop: q_len outside {1, 8}, Hq ≠ 8·Hkv, odd KV-head counts, more than 512 requests, or non-power-of-two pages ([L5129-5195](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L5129-L5195)).

**Build cost.** The file builds for sm_90a only. Its 20 template instances take about 38 s of nvcc, plus about 36 s of torch host build for any load_inline module ([public_kernels.md §7](../research_notes/H200%20attention%20decode%20techniques/public_kernels.md); [toolchain.md §6](../research_notes/H200%20attention%20decode%20techniques/toolchain.md)).

**The other public entries.** tommyyliu/okc has no LICENSE file, so its code carries no licence grant. infraax/okc-kernel-challenge is Apache-2.0 ([public_kernels.md §10](../research_notes/H200%20attention%20decode%20techniques/public_kernels.md)).

## Ten techniques ranked by what they add to the geomean

The ranking weighs the score effect under the exact rule against the chance of shipping by Nov 4, and prefers techniques with working public code. "Anchored" means the figure comes from judged per-shape times of a public kernel that uses the technique. "Model" means an estimate from SASS counts, latencies or emulation in the notes. The P column is our judgment, not a measurement.

| # | technique | shapes it moves | score effect alone | basis | P by Nov 4 | public code (licence) | effort |
|---|---|---|---|---|---|---|---|
| 1 | One launch per step: owner-split new tokens, last-arriving merge, fused norm·gate | b1 ×4, b16/b32 sliding, one node off every shape | ×1.16 to ×1.39; ×1.21 at public Triton b1/sliding times | model, anchored | 0.8 | XQA (TensorRT-LLM); vjeux (Apache-2.0); tommyyliu (no LICENSE file) | 1 to 1.5 days |
| 2 | A pipeline that keeps tiles in flight (no per-iteration drain) | all full shapes | ×1.06 together with #3 | anchored | 0.75 | infraax (Apache-2.0) | 0.5 to 1 day |
| 3 | Whole-row programs with a block-diagonal 16-row tile | full decode, b1 full | inside #2's figure | anchored | 0.75 | infraax, tommyyliu | 0.5 to 1 day |
| 4 | Batch-1 latency engineering | b1 ×4 | ×1.05 to ×1.12 on top of #1 | model on vjeux notes | 0.5 | vjeux, Madhavan (Apache-2.0) | 1 to 2 days |
| 5 | Verify trims in Triton, built with ptxas 13.3 | full verify | ×1.04 to ×1.08 | anchored to model | 0.6 | FA3, FA4, XQA (ideas) | 1 to 1.5 days |
| 6 | Warp-specialized FP8-PV verify kernel (CUDA or Gluon) | full verify b16/b32 | ×1.17 alone, ×1.14 on top of #1 to #3 | anchored | 0.3 if re-implemented | vjeux (Apache-2.0) | 3 to 4 days |
| 7 | Producer-fed flat decode kernel (CUDA) | full decode b16/b32 | ×1.11 alone, ×1.05 on top of #2 and #3 | anchored | 0.2 | vjeux | 2 to 3 days |
| 8 | PDL on any boundary that remains | all, mostly b1 | ×1.03 to ×1.06 interim, 0 after #1 | model | 0.9 | Triton tutorial 11, XQA, FA3 | hours |
| 9 | FFMA-fused scale and f16 decode queries | accuracy on all shapes | no speed; decode error 0.35 → 0.03 of the bound | emulation | 0.9 | vjeux q1 path | hours |
| 10 | seq_len speculation at batch 1 (SPEC) | b1 sliding mostly | about ×1.01 | model | Jake's call | vjeux | hours |

### 1. One launch per step: owner-split new tokens, last-arriving merge, fused norm·gate

**Mechanism.** Whenever a step has more than one split, v021 launches three kernels:

1. `_new_tokens` normalizes and RoPEs the new rows and stores them as FP8.
2. `_attn` runs the split-KV loop.
3. `_combine` reads up to 256 partials per query head with one warp, in chunks of 16 over two serial passes, then applies RMSnorm·sigmoid(gate) ([v021](../kernels/muse_attention_decode/v021_fastpath.py)).

The fused step works like this. The program whose key range [start, end) contains a new position computes that row for its KV head, stores it to the cache, issues a CTA barrier, and then attends it through the normal loop like any cached key. Every split stores its (acc, m, l) partials, issues a CTA barrier, and takes a ticket on a per-(request, head) counter with an acq_rel atomic. The program that draws the last ticket merges all partials, applies the epilogue, writes bf16 and stores zero to the counter. No program ever waits, so the pattern needs no residency guarantee and cannot deadlock.

**Evidence.** TensorRT-LLM's XQA does exactly this in production on Hopper. One thread per CTA runs `atom.acq_rel.gpu.global.inc.u32`, which wraps to zero by itself, and the CTA that sees `nbSubSeq-1` reduces. Its `USE_INPUT_KV` mode writes RoPE'd new K/V inside the attention kernel ([mha_sm90.cu](https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/kernels/xqa/mha_sm90.cu)).

tommyyliu's judged 1.717x check is one Triton launch. It uses `tl.debug_barrier()` then `tl.atomic_add(..., sem="acq_rel")` and a two-level last-arriver tree, and passed 16/16 on the H200 with Triton 3.8's bundled ptxas ([submission.py L315-351](https://github.com/tommyyliu/okc/blob/f134725/muse_attention_decode/submission.py#L315-L351)). vjeux's 2.6x kernel is one launch with no memset; its counters and workspace reset themselves ([L3896-3945](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L3896-L3945)).

A PTX probe compiled in the judge image shows that **Triton emits no barrier before a scalar atomic**, so the explicit `tl.debug_barrier()` is mandatory. The pattern then matches CUTLASS's `arrive_inc` ([batch1_latency.md §1](../research_notes/H200%20attention%20decode%20techniques/batch1_latency.md); [barrier.h](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/barrier.h)).

The batch-1 full shapes show that launch count is not the whole story. infraax reaches 15.5 µs on b1 full decode with two launches and a one-pass reducer over up to 256 partials, against our 31.6 µs, so the merge path itself is the larger cost ([infraax judge JSON](https://github.com/infraax/okc-kernel-challenge/blob/896b816/data/judge-runs/profiles/muse_attention_decode.1f0a0c8f29bb4a7b.json)).

**Fit under our rules and toolchain.** Every primitive exists in Triton 3.8 in the image: `tl.atomic_add` with `sem` and `scope`, `tl.debug_barrier`, `.cg` loads, and a uniform scalar branch. The counters are allocated once at import. They carry no data, so the fresh-inputs rule holds, and they reset themselves, so no memset node enters the graph.

**Sketch** (a new v022 from v021; start and end move above the prologue):

```python
_CNT = torch.zeros(4096, dtype=torch.int32, device="cuda")   # module level, once

# _attn, NEW_MODE 2: each new row has exactly one writer per KV head
jn = tl.arange(0, KNEW); tpos = seq + jn
own = (jn < L) & (tpos >= start) & (tpos < end)
#   NEW_MODE 1's RMS / RoPE / 1/scale / E4M3 math for head h0, both stores masked by own
tl.debug_barrier()                      # the loop reloads these rows; never feed registers to tl.dot

# _attn tail when num_splits > 1
tl.store(acc_ptr + ..., acc * v_scale, mask=row_ok[:, None]); tl.store(m_ptr + ..., m_i); tl.store(l_ptr + ..., l_i)
tl.debug_barrier()
old = tl.atomic_add(cnt_ptr + b * heads + hp, 1, sem="acq_rel", scope="gpu")
if old == n_active - 1:                 # uniform: Triton broadcasts old through shared memory
    # .cg loads: m and l as one [S_PAD, M] tile, acc in tl.static_range chunks of [SC, M, D],
    # the gate row in the same round trip; max-rescaled merge; RMSnorm * sigmoid(gate); bf16 store
    tl.store(cnt_ptr + b * heads + hp, 0)
```

Here `n_active = cdiv(seq + L - kstart, keys_per_split)` is computed in-kernel, and splits with `s >= n_active` return before the loop without a ticket. That matters because `_splits` sizes the grid from the page-table width, not the real length.

**Merge options.** Keep v021's max-rescaled merge as the robust default. vjeux's faster tail adds o·2^m and l·2^m with fp32 atomics into 8 workspace copies, under a ticket that counts keys rather than CTAs ([L3643-3755](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L3643-L3755)). Its precondition is that the logits stay bounded: QK norm holds them near 63 log2 units for unit-RMS keys and about 90 for the generator's unnormalized cached keys, under a guard at 126 ([verify_softmax.md Q3](../research_notes/H200%20attention%20decode%20techniques/verify_softmax.md)), and Triton's fp32 `tl.atomic_add` is per element, without vjeux's v4. Full verify at batch 1 has 16 KB of partials per split, so it needs either the two-level tree (tommyyliu uses groups of 16) or f16 normalized partials.

**Risk.** Medium:

- **Ordering.** A missing barrier gives intermittent stale partials, so run each variant twice and compare bytes.
- **The reload path is unproven on the H200.** NEW_MODE 1 is in tonight's b011.
- **Registers.** The reducer adds register pressure.

**Gain (estimate).** The notes' per-shape savings put this alone at **×1.163 (conservative) to ×1.391 (optimistic)**. Moving the b1 and sliding shapes to the best public Triton times gives ×1.212 (1.660), anchored on judged numbers.

### 2. A pipeline that keeps tiles in flight

**Mechanism.** In v021's compiled decode loop, the next tile's K/V cp.async go out at the end of iteration i. The loop then waits for every group (`DEPBAR.LE SB0, 0x0`) at the top of iteration i+1, so each CTA holds one 8 KB tile in flight and pays the page-table-to-gather latency on every tile. At 3 stages the page id itself becomes a 4-byte cp.async that is waited on together with V.

The cause is in Triton 3.8. Its `AssignLatencies` pass discards indirect loads at distance ≥ numStages−1 ([AssignLatencies.cpp](https://github.com/triton-lang/triton/blob/v3.8.0/lib/Dialect/TritonGPU/Transforms/Pipeliner/AssignLatencies.cpp)). As a result, stages 2, 3 and 4 compile to the same single-buffered K/V schedule, and only stages 5 and up allocate two buffers ([gather_bandwidth.md](../research_notes/H200%20attention%20decode%20techniques/gather_bandwidth.md)).

The fix: load page ids as ordinary registers one tile ahead, masked by the table width rather than seq, and issue K and V for a tile next to each other. Triton then pipelines only the K/V copies and keeps S−1 tiles pending.

**Evidence.** infraax found this pathology in SASS ("there is ONE tile ... in flight per program and the page-id -> row-gather latency is paid every tile (~4 us per tile per program measured: 159 us / 37 tiles at batch 16)") and fixed it as described ([sonnet_v5.py L13-21](https://github.com/infraax/okc-kernel-challenge/blob/896b816/kernels/muse_attention_decode/sonnet_v5.py#L13-L21), [L284-287](https://github.com/infraax/okc-kernel-challenge/blob/896b816/kernels/muse_attention_decode/sonnet_v5.py#L284-L287), [L406-413](https://github.com/infraax/okc-kernel-challenge/blob/896b816/kernels/muse_attention_decode/sonnet_v5.py#L406-L413)). Combined with whole-row tiles and 1,056 two-warp programs, that took judged full decode at b16 and b32 from **164/321 µs to 106.5/195.0 µs**. infraax does not split out the page-id fix's own share.

Our builds carry the same drain: decode at 2 stages (0x27c0) and 3 stages (0x2850), and verify (0x2560) ([decode_s2.sass](../research_notes/H200%20attention%20decode%20techniques/artifacts/compile_out/out/decode_s2.sass), [verify_s2.sass](../research_notes/H200%20attention%20decode%20techniques/artifacts/compile_out/out/verify_s2.sass)). FlashInfer's decode keeps `2*num_stages-1` copy groups outstanding ([decode.cuh](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/include/flashinfer/attention/decode.cuh)).

The counter-evidence is about depth, not direction. On vjeux's kernel, deeper rings and an L2 prefetch of rows made things slower ("random gathers are best kept to 2 tiles in flight per CTA"; PFL2 +6% at b16, +28% at b32) ([Madhavan fd22fc8](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/fd22fc8)). Aim for two or three tiles in flight, not the maximum.

**Fit.** Triton 3.8. It can be validated with no GPU by a CPU-only compile in the judge image with `GPUTarget("cuda", 90, 32)` and a read of the TTGIR and SASS, using the recipe in [compile_check.py](../research_notes/H200%20attention%20decode%20techniques/artifacts/compile_tool/compile_check.py).

**Sketch:**

```python
cap = max_pages * PAGE                                    # known without seq
# dd = tl.arange(0, 2 * D) for whole rows (#3), or h0 * D + d for one KV head
tn = start + offs
pg = tl.load(table_ptr + b * max_pages + tn // PAGE, mask=tn < cap, other=0)
for n0 in range(start, end, BLOCK):
    t = n0 + offs; tmask = t < end
    crow = pg.to(tl.int64) * PAGE + t % PAGE
    kT = tl.load(k_cache_ptr + crow[None, :] * RS + dd[:, None], mask=tmask[None, :], other=0.0)
    v  = tl.load(v_cache_ptr + crow[:, None] * RS + dd[None, :], mask=tmask[:, None], other=0.0)  # with K
    tn = t + BLOCK
    pg = tl.load(table_ptr + b * max_pages + tn // PAGE, mask=tn < cap, other=0)  # plain register load
    sc = tl.dot(q, kT)
    # softmax and PV as today
```

Accept a build only if its main-loop SASS shows `DEPBAR.LE SB0, N` with N > 0 and no `DEPBAR.LE SB0, 0x0`. Then sweep three knobs:

- **num_stages** in {2, 3, 4, 5}.
- **maxnreg** of 80 or none. 80 registers give 12 CTAs per SM against 10 at today's 96.
- **Split count sized to real residency**, `S = floor(R·132/(B·heads))`. Today's 16-per-SM target is 1.6 waves at the residency 96 registers allow.

**Risk.** Low to medium:

- **Load grouping.** Triton may still group loads differently, so check the SASS first.
- **Residency.** Register growth costs residency (124 registers allow only 8 CTAs per SM).
- **Re-proving correctness.** Every new stage count must pass the judge's 16 tests again.

**Gain.** Anchored jointly with #3: full decode b16/b32 at the public Triton level gives **×1.061**. The same no-drain loop is the shared ingredient of the public Triton verify times (×1.036). Stage 5 with maxnreg 80 alone is modeled at 0 to 12% on full decode.

### 3. Whole-row programs with a block-diagonal 16-row tile

**Mechanism.** Give each (request, KV-head pair, split) one program:

1. **Query tile.** It is [16, 128]: rows 0 to 7 hold head 2p's eight query heads in columns 0 to 63, rows 8 to 15 hold head 2p+1's in columns 64 to 127, and every other entry is zero.
2. **K and V tiles.** They are whole 128-byte rows, [BN, 128].
3. **Dots.** One QK dot and one PV dot per block.

Every row of the 16-row MMA tile is now a real query head. Today, half of v021's 32 HMMA and about 150 softmax instructions per warp per block go to the eight padding rows; that waste disappears. Page-table loads halve, and each DRAM access is a full 128-byte line. At the end, row r keeps the 64 columns of its own head.

**Evidence.** Two judged Triton kernels do this:

- **infraax ("cat" decode):** BN 64, 3 stages, 2 warps, 1,056 programs ([FULL_CFG L57-62](https://github.com/infraax/okc-kernel-challenge/blob/896b816/kernels/muse_attention_decode/sonnet_v5.py#L57-L62)).
- **tommyyliu (pack=2):** `blk = (cp[None, :] == rp[:, None])`; at b≥8, BN 128, 4 warps, 5 stages, `nsplit = 256 // batch` ([L218-227](https://github.com/tommyyliu/okc/blob/f134725/muse_attention_decode/submission.py#L218-L227), [L409-439](https://github.com/tommyyliu/okc/blob/f134725/muse_attention_decode/submission.py#L409-L439)).

Both run b32 full decode at 195 to 200 µs, and vjeux's CTA per KV pair runs it at 165.9. tommyyliu reports "Random 64-byte reads top out at ~2 TB/s on H200; 128-byte reads reach ~3.0–3.3 TB/s" (an entrant's measurement, method unstated) ([README](https://github.com/tommyyliu/okc/blob/f134725/muse_attention_decode/README.md#L26-L28)). NVIDIA reports uniform-random 128 B rows "can achieve near peak HBM throughput" on H100 ([cuEmbed](https://developer.nvidia.com/blog/accelerating-embedding-lookups-with-cuembed)).

Our v016 dual-head failed for a structural reason, not a physical one. It ran two QK dots, a `tl.where` select and two PV dots per block inside the drained loop, so it changed neither instructions per key-head nor tiles in flight ([v021 L283-326](../kernels/muse_attention_decode/v021_fastpath.py)).

**Fit.** Triton, replacing the DUAL path. It keeps heads in the MMA's M dimension, the geometry every judged fast kernel uses (see the disagreements section on swap-AB).

**Sketch:**

```python
dd = tl.arange(0, 2 * D); rows = tl.arange(0, 16); hsel = rows // G     # rows 8-15: kv head 2p+1
own_col = (dd[None, :] // D) == hsel[:, None]                          # block-diagonal mask
x = tl.load(qrow[:, None] + (dd % D)[None, :], mask=own_col, other=0.0)
r = tl.rsqrt(tl.sum(x * x, 1) / D + eps)      # divide by D, not 2D: the zeros are padding
q_bd = (x * r[:, None]).to(tl.float16)        # f16: the decode dot is an HMMA on sm_90 anyway
sc = tl.dot(q_bd, kT)                         # [16, 128] x [128, BLOCK], kT = whole rows
acc = tl.dot(p, v.to(tl.float16), acc * alpha[:, None])   # [16, BLOCK] x [BLOCK, 128]
# epilogue: store acc masked by own_col to (head 2p + hsel, dd % D)
```

**Risk.** Low to medium. The [16, 128] fp32 accumulator costs about 32 registers per thread at 2 warps. QK MMAs per key pair double in K-width, but MMA is not the binding unit.

**Gain.** Counted in #2's anchor. It also halves the CTA count on the batch-1 full shapes.

### 4. Batch-1 latency engineering

**Mechanism.** After #1, a batch-1 step is a chain of dependent memory trips: seq_lens and qkv, then the page table, then K/V, compute, the partial store and ticket, the reducer's L2 loads, and the output. Each DRAM trip costs about 0.3 to 0.6 µs and each L2 trip about 0.15 to 0.3 µs (estimates; [batch1_latency.md §5](../research_notes/H200%20attention%20decode%20techniques/batch1_latency.md)). Four moves shorten the chain:

1. **On full layers**, issue the split's page-table slice at kernel entry, masked by the table width. Split starts do not depend on seq there.
2. **Load the gate early.** Load it with the partials, or prefetch it to L2 from split 0.
3. **On b1 sliding**, use one 64-key tile per split and straight-line code.
4. **On b1 full**, keep about 250 key ranges of five tiles each, but use a merge whose cost does not grow serially with the split count: atomics into several workspace copies with a last-CTA or cooperative finalize, or a two-level tree.

On sliding layers the window start depends on seq, so that address chain remains unless #10 is adopted.

**Evidence.** vjeux's batch-1 plans:

- **b1 full:** 252 CTAs per KV pair with 8 workspace copies ("coop with 1/2/4 copies +26/+16/+4%: same-address red serialization of 250 splits"), noted as 12.30 to 12.00 µs ([L4969-4976](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L4969-L4976)).
- **b1 sliding:** 32 one-tile CTAs ([L4990-5059](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L4990-L5059)).
- **Prologue:** IDXFIRST issues K/V once the index group lands, and the prologue loops are fully unrolled because "a taken branch costs 60-100 cycles cold" ([L1044-1053](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L1044-L1053)).

Madhavan's bulk-reduction merge cut vjeux's ticket tail from 1.37 to 0.86 µs ([c0f3460](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/c0f3460)).

**Fit.** All of it is Triton-expressible except bulk reductions. A cooperative finalize needs guaranteed residency, and Triton has a cooperative launch option but no occupancy query, so prefer the last-arriver or the tree.

**Sketch.** Give `_splits` per-shape plans. Then sweep, in one measure build after #1 lands:

- **b1 full:** {64, 128, 250} ranges per KV pair × merge form (one-pass, two-level with groups of 16, atomic copies at 4 or 8) × stages {2, 3}.
- **b1 sliding:** 16 or 32 splits per pair.

Write the reducer's loads as `tl.static_range` chunks of [SC, M, D]. A runtime loop of serial round trips, which is today's `_combine`, is plausibly 5 to 10 µs of the b1 full shape (a hypothesis worth one ablation).

**Risk.** Medium. Most of the risk is in tuning; vjeux's batch-1 targets have an unknown basis.

**Gain (estimate).** From the public Triton batch-1 level: halfway to vjeux's notes gives ×1.052 (S4 to S5), all the way ×1.118.

### 5. Verify trims in Triton, built with ptxas 13.3

**Mechanism.** The verify loop works on a 64-row by 128-key tile with 4 warps. Its 151 registers and 45 KB of shared memory leave 3 CTAs per SM. It runs the S → max → exp → P → PV chain serially per block, and Triton waits on each wgmma at once (`pendings = 0`), on top of the same per-iteration drain ([toolchain.md §2](../research_notes/H200%20attention%20decode%20techniques/toolchain.md)). Triton can express five cuts:

1. **The no-drain loop** from #2.
2. **A lazy rescale.** Rescale acc and l only when some row's max grows by more than τ = 8 log2 units. It is exact for f16 P, and in emulation only 4.9% of b16/b32 verify blocks need it.
3. **Row sums on the tensor core.** `tl.dot(p, ONES[BLOCK, 16], l_acc)` is exact and removes the f16-to-f32 unpack and the FADD per element.
4. **f16 scores** from `tl.dot(q, kT, out_dtype=tl.float16)`, with max, subtract and `ex2.approx.f16x2` in f16. The emulated error is unchanged at 0.331 of the bound.
5. **The FFMA-fused scale** of #9.

Build all of these with `TRITON_PTXAS_PATH` pointing at a 13.x ptxas. Triton 3.8 assembles sm_90 with its bundled ptxas 12.9.86, and triton#9433 is a register-operand wgmma hazard: "Releases 3.5.0 through 3.8.0 fail 0/40", and ptxas 13.3.33 gives 40/40. It matches our PV-mode-3 verify NaN, and any restructure that keeps a register-A wgmma in flight walks into it ([triton#9433](https://github.com/triton-lang/triton/issues/9433)).

**Evidence.** vjeux's verify loop executes only about 20% fewer warp-instructions per key than ours (15.9 against 19.2 to 24.2), yet runs full verify in 183.8 against our 352 µs. Verify is stall-bound, not issue-bound ([public_kernels.md §2](../research_notes/H200%20attention%20decode%20techniques/public_kernels.md)). infraax measured "exp2 is 7 % and the FP8 convert 1-4 % of the verify-full kernel, the rest is per-tile bookkeeping" ([sonnet_v5.py L3-5](https://github.com/infraax/okc-kernel-challenge/blob/896b816/kernels/muse_attention_decode/sonnet_v5.py#L3-L5)). The public Triton verify times, 165.6 and 321.8 µs, are only 17% and 9% better than ours. The lazy rescale follows FA4's `rescale_threshold = 8.0` for 16-bit P ([softmax.py](https://github.com/Dao-AILab/flash-attention/blob/98c1cee0ed59307833841cdbf567fe336ceec13a/flash_attn/cute/softmax.py#L332-L462)) and XQA's warp-uniform skip. Our EXP16 left verify unchanged (356 against 351 µs), so the SFU does not bind.

**Sketch:**

```python
sc = tl.dot(q, kT, out_dtype=tl.float16)                  # raw scores; q rounded as the reference rounds it
m_blk = tl.max(sc, 1).to(tl.float32)
if tl.max(m_blk - m_i, 0) * c > 8.0:                       # rare after the first block; keep v021's -inf guards
    m_new = tl.maximum(m_i, m_blk); alpha = tl.exp2((m_i - m_new) * c)
    acc = acc * alpha[:, None]; l_acc = l_acc * alpha[:, None]; m_i = m_new
p = ex2_f16x2(sc * c16 - (m_i * c).to(tl.float16)[:, None])   # P <= 2^8, safe in f16
l_acc = tl.dot(p, ONES, l_acc)                              # l_i = tl.max(l_acc, 1) after the loop
acc = tl.dot(p, v.to(tl.float16), acc)
```

**Risk.** Medium:

- **Layout conversions.** Triton may insert them around the `pack=2` inline asm.
- **f16 accumulator.** An f16 accumulator for an FP8 wgmma is accepted by the frontend but unverified on hardware.
- **The uniform branch.** It needs a CTA-wide reduction and barrier that may cancel the lazy rescale's saving.
- **The cubin load.** The judge reports driver 580.178.04, so whether a 13.x ptxas cubin loads there needs one correctness batch ([tommyyliu check JSON](https://github.com/tommyyliu/okc/blob/f134725/muse_attention_decode/results/runs/check_bench12_1.72x.json)).

**Gain.** The notes' models disagree: −20 to −35% on full verify from the f16 softmax alone in [verify_softmax.md](../research_notes/H200%20attention%20decode%20techniques/verify_softmax.md), against −10 to −25% for the trims together in [precision_tricks.md](../research_notes/H200%20attention%20decode%20techniques/precision_tricks.md). The judged Triton level argues for the low end: **×1.036 anchored to ×1.076 modeled**.

### 6. A warp-specialized FP8-PV verify kernel in CUDA (or Gluon)

**Mechanism.** vjeux's flat verify kernel launches 264 CTAs, two per SM, with equal key shares across requests and a 600-key penalty per request boundary ([L4318-4322](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L4318-L4322)). Each CTA holds two consumer warpgroups, one per KV head, whose 64 rows are 8 tokens × 8 heads. Alongside them, a 128-thread producer warpgroup (setmaxnreg 32 against 104) issues 16-byte cp.async per row chunk into a 4-stage mbarrier full/empty ring, with page indices fetched by `__ldg` one tile ahead ([L1744-1943](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L1744-L1943)). The consumer loop has six parts:

1. **QK.** Two `wgmma m64n64k32 e4m3`, reading the K stage in place through a 128-byte swizzle ([L2954-2980](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L2954-L2980)).
2. **LAZYMAX.** The first tile fixes each row's offset, P may reach 256 (under E4M3's 448), and a packed-byte check plus a warp vote handle the rare overflow ([L3102-3237](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L3102-L3237)).
3. **V^T per tile.** The consumers build it with 2 `ldmatrix.x4.trans`, byte permutes and 2 `stmatrix`, ordering keys to match P's register layout ([L3012-3033](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L3012-L3033)).
4. **PV.** A `wgmma m64n72k32 e4m3` whose 8 extra rows of E4M3 ones return ΣP for free ([L3002-3009](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L3002-L3009)).
5. **No wgmma across the loop edge** (PVSPLIT, which avoids ptxas C7515 serialization) ([L309-312](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L309-L312)).
6. **A grid-wide finalize** ([L3956-4074](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L3956-L4074)).

**Evidence.**

- **Judged times.** **100.4 and 183.8 µs**, against our 199.1 and 352.1 and SGLang's 206.5 and 392.1 ([Madhavan c543af5](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/c543af5)).
- **Compiled build.** The offline sm_90a build shows `QGMMA.64x64x32` and `QGMMA.64x72x32` with 0 spill bytes at 80 registers ([MMA census](../research_notes/H200%20attention%20decode%20techniques/artifacts/pubk/vj_out/attn_v298_mma_census.txt), [resource usage](../research_notes/H200%20attention%20decode%20techniques/artifacts/pubk/vj_out/attn_v298.res.txt)).
- **Other Hopper templates.** FA3's FP8 path subtracts 8 from the max so P lies in [0, 256] and transposes V with LDSM.T, byte permutes and STSM ([softmax.h](https://github.com/Dao-AILab/flash-attention/blob/98c1cee0ed59307833841cdbf567fe336ceec13a/hopper/softmax.h); [flash_fwd_kernel_sm90.h L416](https://github.com/Dao-AILab/flash-attention/blob/98c1cee0ed59307833841cdbf567fe336ceec13a/hopper/flash_fwd_kernel_sm90.h#L416)). XQA's speculative-decode layout (a QK+softmax warpgroup, a PV warpgroup, IO warps, P×448) is the other public template ([mha_sm90.cu](https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/kernels/xqa/mha_sm90.cu)).
- **Accuracy.** Emulation puts offset FP8 P at 0.346 of the bound over one 80K-key split, equal to f16 P ([precision_tricks.md §1](../research_notes/H200%20attention%20decode%20techniques/precision_tricks.md)).

**Fit.** CUDA through `load_inline`, which must target sm_90a (wgmma does not assemble for plain sm_90). The cost is about 36 s of host build plus seconds of nvcc, well inside 15 minutes. The design is fully device-side with a self-resetting workspace, so it meets the no-host-sync and fresh-input rules.

Gluon in Triton 3.8 has `warpgroup_mma(is_async=True)`, `warpgroup_mma_wait`, mbarriers, cp.async gathers and `gl.warp_specialize`. But it ships no Hopper attention example and has open sm_90 bugs ([toolchain.md §1, §7](../research_notes/H200%20attention%20decode%20techniques/toolchain.md)), and FP8 PV still needs a byte-level V^T transpose that CUDA expresses more directly. Neither runs on the 5070.

**Sketch.** One load_inline module with a single kernel for q_len 8 on full layers, at b16 and b32 first and b1 full verify second. `kernel_fn` dispatches it in place of `_attn` for those shapes; every other shape stays on the Triton kernel. The fused tail stays in the kernel: atomics into copies plus a last-CTA finalize with the norm·gate. The development loop:

1. Compile offline in the judge image (nvcc 13.0, CPU only).
2. Run the judge's 16 tests and compute-sanitizer's memcheck on a Modal H200.
3. Send a correctness-only judge batch whose judged `kernel_fn` is a proven Triton kernel, only after a clean Modal run.

**Risk.** High for five days. The kernel is hand-written wgmma, mbarrier and setmaxnreg code whose bugs show up as hangs or illegal addresses, testable only on Modal or the judge.

**Gain.** Anchored on judged times: **×1.174 alone**, ×1.141 on top of the Triton route (1.832 to 2.091), and 2.199 on top of the batch-1 work.

### 7. A producer-fed flat decode kernel in CUDA

**Mechanism.** vjeux's flat decode kernel launches 264 CTAs. In each, a producer warpgroup bulk-copies a tile's 64 page indices three tiles ahead and issues eight 16-byte cp.async per 128-byte row into a 3-stage ring with `cp.async.mbarrier.arrive.noinc` ([L1759-1803](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L1759-L1803)). The consumers run f16 `mma.sync m16n8k16` on K bytes converted in registers from one 16-byte LDS per key, and they skip softmax work on padding through "unpadded quads": two MMAs whose real halves are summed ([L2606-2622](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L2606-L2622)). Queries stay in f16, prescaled to log2 units.

**Evidence.**

- **Judged times.** 86.4 and 165.9 µs, which is 3.95 TB/s on b32.
- **SASS counts.** 12.0 warp-instructions per (key, KV head), 7.9 in the consumers and 4.1 in the producers, against our 20.7, and 8× fewer LDS ([public_kernels.md §2](../research_notes/H200%20attention%20decode%20techniques/public_kernels.md)).
- **The ceiling.** Madhavan found "q1 flat loads-only 88.4 us = 3.7 TB/s is the ceiling" at b16, so vjeux's b16 already sits at the gather ceiling ([fd22fc8](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/fd22fc8)).

**Gain and risk.** ×1.110 alone, but only ×1.049 over the Triton level of #2 and #3 (2.091 to 2.193). Risk is high, and it pays less per day than #6.

### 8. PDL on any boundary that remains

Triton 3.8 in the image launches with `launch_pdl=True`. On the device side, `tl.extra.cuda.gdc_wait()` and `gdc_launch_dependents()` lower to `griddepcontrol`, and graph capture maps the launch to a programmatic edge ([PDL guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html); [Triton tutorial 11](https://github.com/triton-lang/triton/blob/main/python/tutorials/11-programmatic-dependent-launch.py)). Place `gdc_wait` before the loop, never inside it, because the pipeliner can hoist next-iteration loads above an in-loop wait ([batch1_latency.md §2](../research_notes/H200%20attention%20decode%20techniques/batch1_latency.md)). Published overlaps are about 0.25 to 1 µs per boundary, which would be ×1.03 to ×1.06 at 1 to 2 µs per shape (estimate). It is an interim step while #1 is unproven, and worth nothing afterwards; vjeux leaves PDL off for a standalone kernel ([L4980](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L4980)).

### 9. Accuracy-margin changes that cost nothing

The reference rounds the unit-RMS query to E4M3 before multiplying by 5.473 ([reference.py](../problems/muse_attention_decode/reference.py)). FOLD_SCALE folds the scale in before rounding, which turns our rounding error into a draw independent of the reference's. In emulation it moved coherent decode from **0.348 to 0.417 of the bound** (worst row 0.22 to 0.34). With `k_scale = 1/64` it pushes the query into E4M3's subnormals, which is exactly why vjeux scales the scores rather than the E4M3 query ([L2431-2433](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L2431-L2433)). Two zero-cost fixes follow:

- **FFMA-fused scale.** Take the max on raw S and compute `x = S·c − m·c` as one FFMA. Our error then equals the reference's own by construction, under 0.4 of the bound on every case.
- **f16 queries on decode.** The decode QK runs as an f16 HMMA on sm_90 regardless, so E4M3 rounding buys nothing there, and f16 queries drop the emulated decode error to **0.026 of the bound**. vjeux's decode path does the same ([L2344-2345](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L2344-L2345); [precision_tricks.md §6](../research_notes/H200%20attention%20decode%20techniques/precision_tricks.md)).

Neither is a speed lever. Both buy room to stack f16 scores and the lazy rescale, and margin for held-out shapes. Today's worst passing judge test already sits at 0.684 of its bound.

### 10. seq_len speculation at batch 1 (SPEC): facts for Jake

vjeux guesses `seq = page_table width − q_len` at batch 1 with page size 1. That issues the page-index loads in the same round trip as the seq_lens load, and the kernel checks the guess on device and reruns on a miss ([L4096-4158](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py#L4096-L4158)). On every scored batch-1 shape the guess hits, because those cases carry no length spread ([reference.py L89-95, L179-184](../problems/muse_attention_decode/reference.py)), and it mirrors SGLang's FA3 backend. It saves one dependent DRAM trip, which matters only on the sliding layers, where the window start depends on seq: about 0.5 µs, or roughly ×1.007 to ×1.01 (estimate). The exposure is the nearby-shape rerun. A miss stays correct but runs slower, and the organizers give slower nearby shapes "a closer look" ([llms.txt](https://openkernelchallenge.dev/llms.txt)).

### Below the line, with reasons

**Calling FlashInfer.** Every attention wrapper needs a host-side `plan()` from the call's lengths. That is either a host sync inside the captured call or a plan cached from earlier data, and both are banned ([flashinfer_design.md §4](../research_notes/H200%20attention%20decode%20techniques/flashinfer_design.md)).

**Calling XQA.** It accepts only page sizes 16 to 128 ([jit/xqa.py](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/jit/xqa.py)).

**FA4's CuTe SM90 forward.** It asserts "SplitKV not supported on SM 9.0" ([Megatron-LM #8584](https://github.com/NVIDIA/Megatron-LM/pull/8584)).

**TileLang.** Its FP8 `T.gemm` silently falls back to emulated mma.sync unless both operands are K-major ([tilelang#3223](https://github.com/tile-ai/tilelang/issues/3223)).

**Polynomial exp2.** FA4's emulation is cheap only with sm_100's packed f32x2 FMA; on sm_90 each emulated exponential costs about 9 to 10 scalar instructions against half an SFU slot ([verify_softmax.md Q2](../research_notes/H200%20attention%20decode%20techniques/verify_softmax.md)). Madhavan's memo on vjeux's kernel also lists "EXPPOLY (slower: issue-bound)" and FMA-pipe exponentials among the losers ([memo](https://github.com/Madhavan113/ParadigmKernelChallenge/blob/721c627/notes/pub_attention_design.md)).

**TMA row loads.** Madhavan measured them at +2.7 and +6.7 µs on vjeux's kernel ([c0f3460](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/c0f3460)). gather4 is Blackwell-only.

**FP8 PV in Triton.** Measured at 487 against 352 µs on verify, because Triton transposes V in registers to meet FP8 wgmma's K-major rule ([AccelerateMatmul.cpp](https://github.com/triton-lang/triton/blob/main/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp)).

**Eight verify warps.** Measured at twice the time.

**Decode padded to 64 rows.** Only 8 of the 64 rows would be real.

**Persistent `grid.sync()` kernels.** They need guaranteed residency and wait for the slowest CTA.

**DSMEM cluster reductions.** CUDA or CuTe only, worth at most about 1.5 µs on b1 sliding (estimate).

## Thirteen recorded findings the evidence overturns or narrows

Each row quotes or paraphrases CLAUDE.md, states what the evidence shows, and grades it. Judge records and compiled SASS outrank estimates.

| recorded finding | what the evidence shows | evidence class | verdict |
|---|---|---|---|
| Full decode: "the loop is at the memory path's limit for this access pattern and concurrency, not on compute" | vjeux runs b32 full decode in 165.9 µs on the judge (3.95 TB/s), infraax in 195.0 (3.36), tommyyliu in 199.9 (3.28). Our loop issues 20.7 warp-instructions per (key, KV head) against vjeux's 12.0 and drains every cp.async each iteration ([public_kernels.md §2, §6](../research_notes/H200%20attention%20decode%20techniques/public_kernels.md)) | judged, SASS | **Wrong.** The ceiling is our loop |
| "more programs per SM and deeper pipelines were already flat"; "3 and 4 stages equal" | Stages 2 to 4 compile to one single-buffered K/V schedule, and only stages 5 and up double-buffer, never measured. 96 registers cap residency at 10 CTAs per SM (8 at 124), so targets of 16 to 64 programs per SM never added resident work ([gather_bandwidth.md](../research_notes/H200%20attention%20decode%20techniques/gather_bandwidth.md)) | compiled TTGIR and SASS | **The tables measured the drain**, not depth or concurrency |
| "the page prefetch (neutral)" | PREFETCH_PAGE carried page ids ahead but kept the wait-for-all. The working form loads them as plain registers masked by table width, with K and V issued together ([sonnet_v5.py L18-21](https://github.com/infraax/okc-kernel-challenge/blob/896b816/kernels/muse_attention_decode/sonnet_v5.py#L18-L21)) | SASS; judged as part of a combined change | **Tested in a form that could not work** |
| "dual-head programs" dead; "the whole-row theory is dead" | Every public kernel at 1.7x or more reads whole 128-byte rows on full decode. v016 used two dots plus a select in the drained loop. tommyyliu reports 2 TB/s for random 64 B reads against 3.0 to 3.3 TB/s for 128 B | judged; entrant measurement | **Reopen** as one block-diagonal dot (#3) |
| "PV in fp8 (any variant)" dead; "E4M3's floor near 2^-9 ... flushes most of 80K keys' weights" | An offset lifts P to [0, 256] (FA3, XQA ×448, vjeux), moving the flush point from 2^-10 to about 2^-18: emulated one-split error 1.355 → 0.346 of the bound. The 5070 failures came from ~28.7K-key splits, and vjeux's judged kernel uses FP8 PV on verify. In Triton it stays slower (487 against 352 µs) | judged, code, emulation | **Dead in Triton only**; the stated mechanism is fixable |
| "v005 FP8 QK dot, 1.10x v004" (decode) | On sm_90, Triton lowers the 16-row FP8 dot to F2FP upcasts plus f16 HMMA. Native FP8 on Hopper is wgmma with M ≥ 64. The 1.10x came from the 5070's native QMMA ([toolchain.md §2](../research_notes/H200%20attention%20decode%20techniques/toolchain.md)) | compiled probe, ptxas | **Decode QK is f16 on the H200** |
| Verify "issue-bound in the softmax's elementwise and reduction work ... about ten operations per element" | At 7.5 to 10 instructions per element the issue floor is 73 to 110 µs of 352. vjeux issues only ~20% fewer per key yet takes 183.8 µs. Our verify loop drains too, at 3 CTAs per SM | judged, SASS, arithmetic | **Stall-bound**, not issue-bound |
| "MAX_SPLITS 128 beats 256 by 10 percent on b1 full decode" (read as: fewer splits) | vjeux uses 252 key ranges per KV pair with 8 merge copies; tommyyliu uses 256 // batch. The 5070 result came with the serial combine kernel | H200-tuned public code | **The combine is the cost**, not the split count |
| "about 4 µs of graph overhead subtracted"; "the 3.8 us overhead subtraction" | Measured per shape (3.6 to 4.1 µs in v019's record). A second graph node costs 1.09 µs more after subtraction | judge records | **Refine:** each node removed is worth ~1.1 µs on every shape |
| "geomean of 6, 6, 2, 2, 2, 2 is 2.9"; 3x on the big loads "would need full-context times under the judge's own bandwidth floor"; "For 2.0x overall every load needs 2.0x" | (6, 6, 2, 2, 2, 2) gives 2.88. 3.05x needs the big loads at 2.4 to 2.7x (b32 full decode near 157 µs, 80% of the floor; vjeux is at 165.9). 2.0x is reachable with batch-1 loads near 2.7x and big loads at 1.43 to 2.04 | arithmetic on the judge rule | **The big loads can and must pass 2x for the top**; 2.0x can be uneven |
| "block 128 for decode" dead end | Measured inside the drained loop. tommyyliu's judged kernel runs b ≥ 8 full decode at BN 128 with 5 stages | judged | **Retest after #2** |
| FOLD_SCALE: "the fold nothing" | Speed, yes. Accuracy: folding decorrelates our rounding from the reference's (emulated 0.348 → 0.417 of the bound) and pushes q into E4M3 subnormals at k_scale 1/64 | emulation, code | **Replace** with the FFMA-fused scale |
| The H200 failures attributed to "Hopper codegen" | H200 builds use ptxas 12.9.86 at PTX 8.8, the 5070's use 13.3 at PTX 9.3. triton#9433 matches the PV-mode-3 NaN. Both public Triton kernels pass with 12.9 using in-register new-key dots, so the new-token failure is our code shape ([toolchain.md §3](../research_notes/H200%20attention%20decode%20techniques/toolchain.md)) | ptxas probe, upstream issue, judged | **Two causes**; one cheap batch separates them |

### Where the notes disagree, and which evidence wins

**What bounds full decode.** Four notes, [toolchain.md](../research_notes/H200%20attention%20decode%20techniques/toolchain.md), [flashinfer_design.md](../research_notes/H200%20attention%20decode%20techniques/flashinfer_design.md), [verify_softmax.md](../research_notes/H200%20attention%20decode%20techniques/verify_softmax.md) and [precision_tricks.md](../research_notes/H200%20attention%20decode%20techniques/precision_tricks.md), repeat CLAUDE.md's memory-path verdict. [gather_bandwidth.md](../research_notes/H200%20attention%20decode%20techniques/gather_bandwidth.md) argues issue-bound from SASS: 662 instructions per warp per 64-key block, with one 1.55-IPC rate reproducing the full, K-only and no-gather times. It also shows why our ablations misled: each one changed bytes and instructions in proportion (K-only: bytes 0.50, SASS 0.53, time 0.527). public_kernels.md, written last, adds the per-iteration drain and the judged speeds of three other kernels on the same shape. The judge records settle the direction: the same H200 moves the same 655 MB at 3.28 to 3.95 TB/s in other kernels, so the memory path is not our limit. Which of our two SASS faults dominates, instructions or one tile in flight, is unknown until an Nsight Compute stall profile on Modal. The rewrite in #2 and #3 removes both.

**Whether keys belong in the MMA's M dimension.** gather_bandwidth.md ranks swap-AB decode first: Sᵀ = K·Q_bdᵀ on wgmma with native FP8 QK and both heads supplying N = 16. verify_softmax.md and flashinfer_design.md call swap-AB inexpressible in `tl.dot` (N ≥ 16) or low-value, which overlooks that two heads make N = 16. public_kernels.md notes that no public entry for this challenge puts keys in M, and the fastest judged decode keeps heads in M on f16 mma.sync while removing padding work another way. XQA uses swap-AB in production, but at page sizes of 16 or more with TMA ([mha_sm90.cu](https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/kernels/xqa/mha_sm90.cu)). Judged evidence favours the heads-in-M block-diagonal tile, judged twice in Triton and once in CUDA. Swap-AB in Triton is an unmeasured model that needs a cross-warp column max and a transposed A operand. Keep it as a CUDA-side idea.

**How many splits batch 1 wants.** [batch1_latency.md](../research_notes/H200%20attention%20decode%20techniques/batch1_latency.md) and flashinfer_design.md cite production heuristics: XQA about 50 per head, FA3 about 57, FlashInfer at least 128 tokens per chunk. public_kernels.md shows the H200-tuned 2.6x kernel at 252 ranges per KV pair on b1 full and 32 or 33 one-tile CTAs on b1 sliding, and tommyyliu at 256 // batch. Production heuristics optimize throughput across many concurrent requests. vjeux's plans were tuned on graph timings of exactly these shapes, though with mixed pod and judge provenance. The weight goes to many splits with a merge that does not scale serially, confirmed by one sweep after #1.

**What bounds full verify.** CLAUDE.md says issue-bound. verify_softmax.md models XU-class work (exp2 plus conversions at 16 per clock per SM) plus MMA-softmax serialization. precision_tricks.md calls it a stalled serial chain at low occupancy. public_kernels.md shows vjeux 2x faster with only 20% fewer instructions. The judged comparison favours the stall reading. verify_softmax.md's explanation of SGLang's near-equal decode and verify times rests on two unverified assumptions: that the vendored FA3 uses upstream's 192-row FP8 tiles, and that FP8 packing runs at the MUFU rate. Treat it as a hypothesis.

**The assembler.** toolchain.md makes ptxas 13.3 the first step. public_kernels.md shows both public Triton kernels passing on 12.9 with in-register new-key dots. Both hold. The switch is a cheap correctness test and a prerequisite for register-operand wgmma restructuring (#5, #6 in Gluon). It is not a prerequisite for the single launch via the reload path.

**FP8 PV.** precision_tricks.md, verify_softmax.md and flashinfer_design.md find the accuracy fix real but no speed path in Triton. challenge_intel.md and public_kernels.md show vjeux's judged verify using it. They are consistent: the speed comes from the CUDA structure (producer ring, ones-row sums, lazy offset), where V^T has to be built anyway.

**The f16-native softmax.** verify_softmax.md ranks it first for verify (−20 to −35%) and precision_tricks.md second (−5 to −15%). The supporting evidence is a model plus Madhavan's EXH8 probe on vjeux's kernel ("the exponentials dominate the q8 consumer ... full 104.8 -> 98.2") from a build that dropped the PV under PVSPLIT ([6db1090](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/6db1090)). Our EXP16 was neutral on verify. Confidence is moderate, and a batch can test it cheaply.

**One factual error in a note.** flashinfer_design.md says our kernel does "the QK dot in FP8 directly". On sm_90 our decode QK is an f16 HMMA after F2FP upcasts (toolchain.md probe; [decode_s2.sass](../research_notes/H200%20attention%20decode%20techniques/artifacts/compile_out/out/decode_s2.sass)), and only the verify QK is an FP8 wgmma.

## What the 3x entries most likely run

The top of the board has not moved in three days. pjmullin3 posted 2.91x on two attempts by Oct 25 and has held about 3.03x since Oct 26. The top five (3.054 to 2.997) sit inside one ±1.5% interval, so ranks 1 to 5 are a statistical tie ([leaderboard API](https://openkernelchallenge.dev/api/v1/leaderboard/muse_attention_decode); [Ranoobaba snapshot](https://github.com/Ranoobaba/okc-campaign/blob/master/spec/lb_muse_attention_decode.json)). Twelve entries stand at or above 2.80x, and **2.0x is about rank 300** (2.051 at rank 300 on Oct 29). The 2.5 to 2.7x plateau of 136 entries formed after vjeux's repo appeared on Oct 27: 82 of the 118 best runs between 2.55 and 2.70 came after 22:03 ET that day ([challenge_intel.md §2](../research_notes/H200%20attention%20decode%20techniques/challenge_intel.md)). No top-10 entry has published code, a write-up or per-load numbers, and the API exposes only each row's overall speedup.

The best-supported picture of a 3x entry is vjeux's design pushed further:

- **One fused kernel per call.** A single sm_90a kernel built by load_inline, with inline PTX for wgmma, mbarriers, setmaxnreg and vector reductions.
- **Whole-row CTAs.**
- **Producer-fed flat loops** on the full shapes.
- **FP8 wgmma with a lifted P** on verify.
- **Hand-tuned batch-1 latency.**

All public evidence at 2.5x and above is CUDA, and the best Triton entry is tommyyliu's 2.07x, whose file is not public ([challenge_intel.md §6](../research_notes/H200%20attention%20decode%20techniques/challenge_intel.md)). The arithmetic also constrains where a 3.05x entry's margin lies. Loads of (5.0, 3.8, 2.6, 2.6, 2.6, 2.6) give 3.09, while (6, 6, 2, 2, 2, 2) give only 2.88. The big loads therefore run near 2.6x, which means b32 full decode near 157 µs and b32 full verify near 153 µs. vjeux is at 165.9 and 183.8.

The few-attempt leaders point to offline development on their own Hopper machines. LeshengJin reached 3.054 in two attempts, and taroigarashi2001 2.82 in one ([challenge_intel.md §4](../research_notes/H200%20attention%20decode%20techniques/challenge_intel.md)). LeshengJin's one verifiable kernel link is FlashInfer's Triton cascade and variable-length merge-state kernels from 2024 ([flashinfer#396](https://github.com/flashinfer-ai/flashinfer/pull/396)). That hints at fluency with fused split-KV merges, nothing more. zzz0906, a Together AI research scientist, also reports #1 on the prefill problem ([zhongzhuzhou.org](https://www.zhongzhuzhou.org/recent-news/)). The practical reading: the top's 3.05x sits about 17% above vjeux's public 2.61x, most plausibly in batch-1 latency and the last 10 to 20% of the full loops (inference).

## A five-day plan that spends checks on batches

Five rules govern every step:

1. **Offline SASS before any judge time.** Every new loop structure gets a CPU-only sm_90 compile in the judge image first. Reject loops with `DEPBAR.LE SB0, 0x0`, and record warp-instructions per (key, KV head) plus registers, which give CTAs per SM. The recipe is kept with the notes ([compile_tool](../research_notes/H200%20attention%20decode%20techniques/artifacts/compile_tool/), [pubk/tool](../research_notes/H200%20attention%20decode%20techniques/artifacts/pubk/tool/)); promote it into `tools/` when offline SASS inspection becomes a rung.
2. **Correctness before timing.** A `--no-timing` correctness batch precedes any timing batch of a new structure.
3. **CUDA after Modal.** CUDA code enters a judge bundle only after a clean Modal run, since a fault wipes the check.
4. **Clean check before scoring.** Score only bytes with a finished clean check whose low end clears the best scored high end (today 1.374).
5. **Predictions on record.** Every check carries `--why` and `--expect`.

On budget: a bundle holds 30 to 40 variants. The 20 daily checks reset at 00:00 UTC, which is 8 pm ET until Nov 1 and 7 pm ET after US daylight time ends that day. The track closes 2026-11-05T00:00-08:00 ([problem API](https://openkernelchallenge.dev/api/v1/problems/muse_attention_decode)), so the final reset opens a fresh 20 checks and 10 scored runs for the last eight hours.

| budget day (ET window) | build and verify off-judge | judge spend | exit test |
|---|---|---|---|
| Oct 30 (Oct 29 8 pm to Oct 30 8 pm) | Copy the compile tools into the repo. Build v022: NEW_MODE 2, the fused tail (#1), the no-drain loop (#2) and the block-diagonal decode tile (#3) as switches. Gate 28/28 with graph tests on the 5070; offline SASS clean | Keep the queued v021 clean check and b011 (NEW_MODE 1 on the H200 is on the single-launch path). Drop v021_measure_b1, whose combine #1 replaces. Add a ptxas-13.3 correctness batch of the known-bad variants with v021 as control (1 check); a correctness-only matrix of v022 (1); timing of the passers (1) | One-launch variants pass 32/32 with byte-identical reruns; no new loop drains |
| Oct 31 (to 8 pm) | v023 from the winners; batch-1 plans and merge forms (#4); verify trims (#5) and accuracy fixes (#9) as switches | correctness matrix (1), timing table (1 or 2), clean check of v023 (1), scored run if the gate clears (1) | Judged about 1.66 to 1.77 (S1 to S2, estimate) |
| Nov 1 (to 7 pm) | Jake decides the reuse question and the CUDA route. If Modal is up: compile the verify kernel (#6) offline, then run tests and compute-sanitizer on a Modal H200. Triton: stages, maxnreg, residency-sized grid; SPEC only if approved | one correctness and one timing batch for Triton; clean check; scored run | Triton judged about 1.75 or more |
| Nov 2 | CUDA verify correct on Modal, dispatched for q_len 8 on full layers. Nearby-shape sweep locally: batch 1 to 64, q_len 1 to 8, table widths above seq + q_len, window edges | the CUDA verify kernel's first judge appearance, correctness only, with a Triton kernel as the judged kernel_fn | CUDA verify 32/32 on the judge |
| Nov 3 | Tune the CUDA plan (stages, CTAs per SM, request-boundary penalty); freeze two candidates | timing batch; clean checks of both; scored runs | best scored run improves |
| Nov 4 (to 7 pm) and the final window (7 pm Nov 4 to 3 am Nov 5 ET) | frozen code; fixes only | clean checks and scored runs of frozen bytes; final scored runs in the fresh last-window budget | close |

This uses five to eight checks a day out of 20, which leaves room for failed batches and repeats. The plan's weak point is Modal. Without it, the CUDA rows collapse into judge-only debugging, where one illegal address costs a whole check. In that case, the Triton route and its batch-1 work deserve all five days.

## Code to read, by repository and file

| repository and file (commit) | lines | read it for | licence |
|---|---|---|---|
| [vjeux/okc-2026](https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py) `muse_attention_decode.py` @3fa2f6b (v298, keeps the measurement comments) | L511-542 config; L1744-1943 flat producers; L2563-2716 decode consumer (L2606-2622 unpadded quads); L2954-3258 verify loop (L3002-3009 ones rows, L3012-3033 V^T, L3102-3237 lazy offset and overflow check); L3643-3945 merge, cooperative and last-CTA finalize; L3956-4074 flat finalize; L2456-2531 new tokens; L4096-4158 SPEC; L4969-5059 plans; L5129-5195 fallback | the judged 2.6x design | Apache-2.0, no NOTICE |
| vjeux/okc-2026 [@f35a41e](https://github.com/vjeux/okc-2026/blob/f35a41e/muse_attention_decode.py) and [README@3fa2f6b](https://github.com/vjeux/okc-2026/blob/3fa2f6b/README.md) | whole file | the clean build, board history | Apache-2.0 |
| [Madhavan113/ParadigmKernelChallenge](https://github.com/Madhavan113/ParadigmKernelChallenge/blob/721c627/notes/pub_attention_design.md) `notes/pub_attention_design.md` @721c627; commits [c543af5](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/c543af5), [fd22fc8](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/fd22fc8), [c0f3460](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/c0f3460), [6db1090](https://github.com/Madhavan113/ParadigmKernelChallenge/commit/6db1090) | memo; commit messages | line-referenced reading of v298; H200 probes of its knobs | no root LICENSE; NOTICE and file headers mark the Apache-2.0 derived work |
| [infraax/okc-kernel-challenge](https://github.com/infraax/okc-kernel-challenge/blob/896b816/kernels/muse_attention_decode/sonnet_v5.py) `kernels/muse_attention_decode/sonnet_v5.py` @896b816 | L3-5, L13-21, L57-62, L284-305, L326-357, L387-394, L406-413, L468-525, L715-750; `data/judge-runs/profiles/*.json` | the no-drain fix, "cat" decode, judged per-shape records | Apache-2.0 |
| [tommyyliu/okc](https://github.com/tommyyliu/okc/blob/f134725/muse_attention_decode/submission.py) `muse_attention_decode/submission.py` @f134725 | L74-83, L136-150, L199-206, L218-227, L243-250, L315-351, L409-439; README L26-50 | single-launch Triton, tree merge, plans | no LICENSE file |
| [NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/kernels/xqa/mha_sm90.cu) `cpp/kernels/xqa/mha_sm90.cu`, `mha.cu`, `utils.cuh`, `defines.h` | ticket, SWAP_AB, USE_INPUT_KV, P×448, lazy-rescale ballot, split heuristic | production single-launch Hopper decode | not checked |
| [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention/blob/98c1cee0ed59307833841cdbf567fe336ceec13a/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L1138-L1236) @98c1cee: `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`, `hopper/paged_kv.h`, `hopper/softmax.h`, `flash_attn/cute/softmax.py` | L1138-1236 intra-warpgroup overlap; L17-45 paged cp.async producer; Max_offset 8; L332-462 lazy rescale | SGLang's own baseline internals; overlap template | not checked |
| [triton-lang/triton](https://github.com/triton-lang/triton/blob/v3.8.0/lib/Dialect/TritonGPU/Transforms/Pipeliner/WGMMAPipeline.cpp#L393-L440) v3.8.0: `AssignLatencies.cpp`, `WGMMAPipeline.cpp`, `lib/Analysis/Utility.cpp`, `python/tutorials/gluon/05-wgmma.py` and `08-warp-specialization.py`, tutorial 11 (PDL); [#9433](https://github.com/triton-lang/triton/issues/9433) | L393-440 async-wgmma rules; L144-195 packed reductions | why our loop drains; what Gluon adds | not checked |
| [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/include/flashinfer/attention/decode.cuh) @946200d (the image's 0.7.0.post1) | `decode.cuh` L288-358, L493-507; `cp_async.cuh` L77; `csrc/xqa/mha_sm90.cu` L1421-1440, L2958-2982 | staged page offsets, `.L2::128B`, XQA copy | not checked |
| [pytorch/pytorch](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/runtime/triton_helpers.py) `torch/_inductor/runtime/triton_helpers.py`; [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/barrier.h) `include/cutlass/barrier.h` | L958-987; `arrive_inc` | the barrier-then-atomic idiom | not checked |
| Local: [reference.py](../problems/muse_attention_decode/reference.py), [checks.py](../problems/muse_attention_decode/checks.py); our and vjeux's sm_90a SASS ([compile_out/out](../research_notes/H200%20attention%20decode%20techniques/artifacts/compile_out/out/), [pubk/vj_out](../research_notes/H200%20attention%20decode%20techniques/artifacts/pubk/vj_out/)); [emulation](../research_notes/H200%20attention%20decode%20techniques/artifacts/fp8p_sim.py) | reference.py L89-95, L179-192 (batch-1 tables, random-permutation page table) | generator facts; instruction census | kept in the notes' `artifacts/` (vjeux's 14 MB SASS is not; rebuild it with `pubk/tool/compile_vj.sh`) |

The clone folder also holds GiulianoIntelligence/Muse-FlashSpeed-Kernel, theluckystrike's and lee101's repos, none of which any note read (they were cloned into the session scratchpad and are not kept).

## Conclusion

Our H200 measurements were sound; their interpretation was not. Every "flat" knob table ran inside a loop that keeps one tile in flight, and every ablation moved bytes and instructions in the same proportion. A plateau therefore read as a bandwidth wall when it was the shape of our own code. The lesson for the ladder is structural, not kernel-specific. The 5070 can no longer validate the paths that decide the score: wgmma, the FP8 upcast and ptxas 12.9 exist only in the H200 build. Offline sm_90 SASS inspection and a Modal H200 need to become rungs between the gate and the check, with "no full drain in the main loop" and "instructions per key-head" as pass criteria next to correctness.

The score is a latency contest more than a bandwidth contest. The two batch-1 loads hold 37 to 43% of the log-gap to vjeux (depending on how vjeux's notes are read) and the cheapest microseconds on the board, while the bandwidth floor governs only the last fifth of the big loads. That inverts the intuitive order of work. Fusing the step and shortening the batch-1 chain come before any heroic loop rewrite, and they are what a Triton kernel needs to touch 2x. Past that, the remaining question is less technical than it looks. The CUDA design that reaches 2.6x is public, line-referenced and judged; what stands between it and us is Jake's call on reuse, and an H200 we can run on outside the judge.
