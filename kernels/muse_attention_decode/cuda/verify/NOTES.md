# cuda/verify: the sm_90a verify kernel (q_len 8, full-attention layers)

Owner: the cuda-verify agent. Variant numbers v040 to v049 are claimed for its integration variants
(PLAN.md Handoffs). Nothing here reaches the judge before it has passed the judge's cases and
compute-sanitizer on the box.

## Resumed Fri Oct 30, 3:20 pm ET (from `date`)

- The judge record since: v040 checked 1.7776x and scored 1.7725x; v065 = v040 + cuda-decode's full decode kernel
  scored 1.8214x and is current.py. The lead built v070 = v065 with v042's verify kernel.
- Done offline: the window is a compile-time template flag (full-layer instances are the 445-instruction loop again,
  sliding instances carry RoPE and the lower limit); 4 stages only by default (-DOKC_WITH_ST3 for A/B builds), so 4
  instances; make_variant.py swaps the verify block inside a shell that already has one and takes `--set KNOB=value`;
  cuda/verify/import_check.py builds and imports a variant's embedded modules CPU-only in the judge image (it
  reproduces v043's failure). New files: v045_cudaverify_v065.py (v065 + the current kernel on full verify) and
  v044_cudaverify_b32sliding.py (v045 + b32 sliding verify on CUDA); both lint clean and import clean.
- Box results, Fri Oct 30 3:30 to 3:35 pm ET: v045 and v044 gate 28/28 with graphs, "[cuda verify] built" in both logs,
  memcheck clean on the judge's tests (v045), memcheck and synccheck clean on the sliding path incl. b32. One bench, one
  process, 30 reps (ledger 20261030-153245): b16 full verify v065 158.0 / v070 149.0 / v045 145.7 / v044 145.3 us; b32
  full 274.1 / 274.0 / 270.4 / 271.3; b32 sliding verify 31.8 / 31.7 / 31.7 / 28.6. Projected on v065's judged
  per-shape times: v070 +0.7 percent, v045 +1.2, v044 +1.6. Posted to the lead: send v045 instead of v070, and v044
  as a second check.
- Next levers, unchanged: batch-1 verify (sliding 19.8 vs Triton 11.6 us, full 32 vs 26.5) needs a cooperative or
  tree finalize instead of the single-copy last-arriver; full verify wants fewer per-tile fixed costs (128-key tiles
  with a one-warp producer).

## Where this stopped (Thu Oct 29, about 11:50 pm ET; paused for the night at Jake's request)

- **Judge candidate: v042_cudaverify_runmax.py.** Box gate 28/28 with all graph tests (ledger 20261029-231111); bench
  1.7283x over the 6 loads (20261029-231252); full verify b16 147.9 us and b32 268.9 us against v030's 198.6 / 368.2.
  The lead sent v040 as a check earlier; read its result with `python -m harness history muse_attention_decode`.
- **Do not send v043_cudaverify_vtrows.py.** Its embedded module failed to import (a stale launcher declaration), so its
  gate and bench ran v030's Triton path. Both builders now derive the declaration from the kernel source.
- **verify_kernel.cu on disk is ahead of v042:** conflict-free V^T rows, the producer's hinted ring wait and the hoisted
  ldmatrix (box A/B 143.8 / 264.2 us against v042's 147.6 / 269.8 in the same session), plus a sliding-window path
  (RoPE from a host-built inv_freq table, the window's lower key limit, window-start key ranges). cuda_verify.py serves
  sliding q_len-8 steps by default; make_variant.py only with CUDA_VERIFY_SLIDING = 1.
- **The sliding path's first box run (Oct 29, 11:41 pm ET):** all six sliding verify cases pass the judge's check with
  both seeds (mixed spread, kv_scale 1/64, soft, and the three scored shapes; relative L2 0.064 to 0.083), and every
  full-layer case still passes. Speed against Triton on the box: b1 19.8 us vs 11.6, b16 24.6 vs 21.7, b32 28.7 vs
  32.0, a win only at b32. The full shapes read 147.6 / 269.5 in that run, slower than the 143.8 / 264.2 of the build
  without the sliding code; the window test in the tile loop's mask condition (ISETP 75 against 40) may cost that.
  The racecheck of the sliding case printed no summary; rerun it and read its whole output.
- **Next, in order:** (1) the window as a template parameter so full-layer instances carry none of the sliding code,
  then an A/B of the full shapes against the 143.8 / 264.2 build; (2) regenerate v043 from that source with sliding
  off, box gate, confirm "[cuda verify] built" in runs/<id>/log.txt, bench; (3) v044 = v043 with CUDA sliding verify
  at batch >= 32 only (CUDA_VERIFY_SLIDING = 1, CUDA_VERIFY_SLIDING_MIN_BATCH = 32), worth about 0.4 percent overall;
  (4) ask the lead in Handoffs for checks at the 8 pm ET reset; (5) batch 1, sliding and full, loses on the one-tile
  CTAs' setup and the 33- or 251-way single-copy merge; a cooperative finalize is the lever there.
- Logs of the night's box runs: box_chain1.log to box_chain9.log (local, not published).

## Status (Thu Oct 29 2026, about 11 pm ET by `date`; the "Oct 30" times below were a wrong clock, about 5 hours fast)

- **Box A/B verdicts (H100, b1 / b16 / b32 full verify, us, copies 1):** lazy offset + lead 1 (v040's kernel)
  32.0 / 159.4 / 276.1; running max + lead 1: 30.4 / 146.4 / 266.7 (the win: -8 percent at b16, -4 at b32);
  running max + lead 2: 31.7 / 145.7 / 265.2 (the page-id lead changes nothing); 8 workspace copies: +8 to +38 us
  (the serial finalize read; copies stay 1). The f16-score build (OKC_S16) compiles to more instructions, not
  fewer (the packed exponential expands to two MUFUs plus packing), so it is parked. The in-warpgroup overlap
  (OKC_QKNEXT: the next tile's QK^T issued right after this tile's PV; OKC_PVSPLIT: the first PV half under the
  second half's exponentials) is correct (all cases, racecheck, memcheck) but not faster: 149.9 / 273.4 us against
  147.9 / 269.2 without; both knobs default to 0. **v042_cudaverify_runmax.py** = v030 + the running-max kernel on
  the shared header (lead 1, copies 1, no overlap): the candidate after v040; its box gate and 12-shape bench are
  the next entries.

- **Correct on the box (H100, judge image):** all 10 of its judge cases x 2 seeds pass the judge's own check
  (tp8 and dp heads, page 1 and 64, kv_scale 1/64, the 1M context, mixed and agentic spreads, edges);
  reruns on the same inputs are identical or differ in the last bits (fp32 atomic order) and pass;
  compute-sanitizer memcheck 0 errors, racecheck 0 hazards, synccheck 0 errors. The error equals the
  reference's own FP8-query error on every case (0.34 of the bound on the coherent scored shapes).
- **Box bench (H100, net of 1.3 us replay overhead, 20 reps), full verify:** b1 30.0 us (v030 26.5, SGLang 38.3),
  b16 156.6 (v030 198.6, SGLang 216.8), b32 270.8 (v030 368.2, SGLang 422.9). That is 2.6 TB/s at b32 on a
  3.35 TB/s part; the H200 (4.8 TB/s) decides whether the loop is bandwidth- or issue-bound there.
- **v040_cudaverify.py** = v030 + this module embedded (make_variant.py), routing full q_len-8 steps with
  batch >= 2 to it on sm_90 devices; box gate PASS 28/28 with all graph tests; box bench 1.7498x over the 6
  loads (verify-16 load 1.38x, verify-32 1.56x; the rest v030's). Its clean check is requested from the lead.
- **The kernel builds on cuda/common/okc_hopper.cuh** (CUTLASS backend when the image's CuTe headers are on the
  include path, inline PTX otherwise); re-validated on the box after the port (all cases, both seeds).
- **Knobs:** OKC_VERIFY_STAGES (3/4), OKC_VERIFY_MODE (0 per-request splits, 1 flat), OKC_VERIFY_TARGET,
  OKC_VERIFY_NCOPY (workspace copies), OKC_VERIFY_FLAGS (compile-time: -DOKC_IDLEAD=1|2|3 page-id tiles ahead,
  -DOKC_LAZY_MAX=0|1 softmax offset scheme). Box A/B so far (H100, b1 / b16 / b32 full verify, us): per-request
  splits 30.0 / 156.6 / 270.8 (v040's kernel: lead 1, lazy max, 1 copy); flat partition 164.3 / 291.9 (slower);
  3 stages 159.2 / 276.9 (slower); running max + 8 copies 38.3 / 194.5 / 287.7 (the copies' serial finalize read is
  the regression; copies are back to 1). The 3-stage ring hung before Oct 30 8 am: the stage index was a
  power-of-two mask (gx & 2); fixed to `gx % ST`.
- **Per-instruction profile (ncu source page, b32, the running-max build):** 20 percent of all stall samples sit on
  the producer's spin at its empty-barrier wait (the ring is full: the consumers are the limit; the consumers'
  own full-barrier waits are about 6 percent); the stmatrix stores carry every excess shared-memory wavefront
  (2.6M of 21M: the 2-way bank conflict of a matrix whose rows are dims of one parity); the 32 MUFU.EX2 per tile sum
  to about 15 percent (MIO/XU throughput); LDSM-to-PRMT and the max's shuffles show as short-scoreboard stalls;
  wgmma waits 3 percent, named barriers 2. Three fixes in the Oct 29 11:30 pm build: V^T rows in a permuted dim
  order (row 16q + 8p + r holds dim 16q + 2r + p, so a stmatrix matrix's rows are consecutive and conflict-free;
  the finalize un-permutes O's columns), a 1 us suspend hint on the producer's wait (idle producers stop taking
  issue slots), and the ldmatrix loads hoisted above the QK^T issue. Tile loop 445 instructions.
- **Profile (ncu, b32, H100, SM clock locked at 1.45 GHz):** DRAM 59 percent, L2 hit 7 percent, issue slots 50
  percent used with 24 warps per SM (5.1 active, 0.96 eligible per scheduler), XU pipe 47 percent (39 after the
  running max), tensor pipe 20 percent, FMA 10, LSU 15; stalls: long scoreboard 29 percent, wait 16, not selected
  12, selected 11, math pipe 7, short scoreboard 6, barrier 5, MIO 5. Issued instructions: about 260 per consumer
  warp per tile. The kernel is latency- and issue-bound in the consumers' per-tile chain, not bandwidth-bound: on
  the H200 expect the box's times. Levers, in order: the page-id lead (the long-scoreboard share, if it is the
  producer's), fewer instructions per tile and a second S buffer (f16 QK accumulation: HFMA2, ex2.f16x2,
  cvt.e4m3x2.f16x2 halve the softmax's instructions and registers, which lets QK of tile x+1 overlap softmax of
  tile x within a warpgroup), then the merge tail.

## Files

| file | what |
|---|---|
| `verify_kernel.cu` | the kernel and its host launcher (one load_inline module; `verify_launch`, `verify_init`, `verify_smem_bytes`) |
| `cuda_verify.py` | Python side: `build()` (cuda/common/build.py: sm_90a, CUTLASS include, header embedded), `supported(data)`, `plan()`, `run(data)` |
| `standalone.py` (+ `_mode1`, `_st3`) | kernel files for the harness: CUDA on full q_len-8 steps, the PyTorch starter elsewhere; the two variants set a knob (do not bench them in one process: the knobs are process-wide) |
| `make_variant.py` | builds an integration variant from the lead's shell (v030): header + kernel embedded, dispatch at the marked point |
| `check_box.py` | the judge's reference on this kernel's cases (two seeds), rerun check, graph timing |
| `profile_box.py`, `ncu_box.sh` | Nsight Compute on one scored shape, under the harness's GPU lock |
| `compile.sh`, `sass_census.py`, `layout_check.py` | the offline CPU-only sm_90a build (via cuda/common/compile_offline.sh) and its census; the index-level check of the fragment and swizzle maps |

## Design (the report's technique 6, written from scratch)

- **Work unit.** A CTA is 384 threads: consumer warpgroup 0 (warps 0-3) owns KV head 2p, warpgroup 1
  (warps 4-7) KV head 2p+1 of head pair p, and warpgroup 2 (warps 8-11) is the producer. Registers:
  `__launch_bounds__(384, 2)` gives 80 per thread (30,720 per CTA); the producers `setmaxnreg.dec 32`,
  the consumers `setmaxnreg.inc 104` (exactly the pool). Two CTAs per SM, 93 KB of dynamic shared
  memory each at 4 stages (79 KB at 3).
- **Partition.** Mode 0: grid (splits, pairs, B); CTA (s, p, b) takes keys [s kps, min((s+1) kps, seq+8))
  of request b, kps a multiple of 64 chosen so B x pairs x splits is about 264. Mode 1 (flat): grid
  (264, pairs); CTA c takes [c T/264, (c+1) T/264) of the batch's concatenated keys and runs one segment
  per request it overlaps. Both roles compute the same segment list; the ring's tile counter runs across
  segments.
- **Producer.** Thread p: row r = p/8 of each 16-row group, 16-byte chunk c = p%8. Per tile: 4 keys x
  (K, V) = 8 `cp.async.cg` of 16 B, rows at or past `seq` or `end` zero-filled (src-size 0), page ids of
  the next tile loaded into registers before this tile's copies, `cp.async.mbarrier.arrive.noinc` on
  full[stage] (count 128). It waits empty[stage] (count 8: one arrive per consumer warp) from tile ST on.
- **Shared layouts.** Every tile is [rows][128 B] with the 128-byte swizzle (16-B chunk c of row r at
  `r*128 + ((c ^ (r & 7)) << 4)`), 1024-B aligned, so one descriptor form serves all: start address,
  LBO 16 (unused), SBO 1024, layout type 1 (SWIZZLE_128B); the pair's second head is +64 B (+4 in the
  field), a 32-byte k-step +32 B (+2). K and V stage tiles: 64 keys x 128 B (head 0 | head 1). Q tile: 64
  rows (row = token*8 + head) x 128 B, written by the consumers from qkv: scaleless RMS norm, E4M3 (the
  reference's rounding; the 5.473/8 log2e scale and k_scale go on the scores, so our error equals the
  reference's own by construction). V^T: 72 rows (64 dims + 8 rows of E4M3 ones = 0x38) x 128 B, two
  buffers, each head's 64 keys in its own half. Shared-memory placement and the named-barrier ids use the
  head's index within the pair; global memory uses the global head (the dp-heads bug of Oct 30, 2 am).
- **Consumer tile.** wait full; proxy fence; patch any new rows (positions >= seq) from the per-head
  shared copies, proxy fence, warpgroup barrier (named barrier 1 or 2, 128 threads); QK^T = 2 x
  `wgmma m64n64k32 e4m3` SS (Q desc, K desc), commit; build V^T for this tile (per warp: 2 x
  `ldmatrix.x4.trans` of 32 keys x 16 dims, `prmt 0x6420/0x7531`, 2 x `stmatrix.x4`), proxy fence; wait
  wgmma; barrier; mask only when the tile reaches past min(end-1, seq); first tile: row max -> off =
  max*ssc - 8; P = ex2(fma(S, ssc, -off)) packed with `cvt.rn.satfinite.e4m3x2`; overflow check on the
  packed bytes (`(p + 0x07070707) & 0x80808080`, a warp vote) -> rescale O by 2^(off-off') and repack
  (rare); PV = 2 x `wgmma m64n72k32 e4m3` RS (P registers, V^T desc), commit, wait 0; arrive empty.
  Nothing is in flight across the tile edge.
- **Fragments.** Accumulator: thread (warp w, lane l) holds rows r0 = 16w + l/4 (token 2w, head l/4)
  and r1 = r0 + 8 (token 2w+1); d[4i], d[4i+1] = (r0, cols 8i+2c, 8i+2c+1), d[4i+2], d[4i+3] = r1,
  c = l%4. P as the A operand of k-step s: a0 = (r0, k 32s+4c..+3), a1 = (r1, same), a2 = (r0,
  k+16), a3 = (r1, k+16), where PV column k holds key 8(4s + 2hh + jhi) + 2c + b for
  k = 32s + 16hh + 4c + 2jhi + b, so P needs no shuffle and V^T's key order carries the permutation
  (layout_check.py; the hardware self-test in cuda/common). Row sums: O columns 64..71 (d[32], d[34]).
- **Merge.** Per segment, each row adds O 2^off (float2 atomics) and l 2^off into
  ws_o[(b*HKV + h)*64 + row][64], ws_l[...]; warpgroup barrier; thread 0 adds the segment's key count to
  counters[b*HKV + h] with `atom.acq_rel.gpu`; the warpgroup that completes seq+8 keys finalizes its
  head: `fence.acq_rel.gpu`, `__ldcg` reads, o = O v_scale / l, RMSNorm x sigmoid(gate), bf16 stores,
  then zeroes exactly what each thread read and the counter. The absolute frame is safe because
  |logit| <= 64 x 5.473/8 x log2e in log2 units (QK norm).
- **New tokens.** A segment with end > seq computes the block's 8 K rows (RMS norm, / k_scale, E4M3) and
  V rows (/ v_scale) of its head into shared memory; the segment owning position seq+j writes that row
  to the cache (one writer per row); tiles containing those positions get them patched in after the
  copy lands (the producer zero-fills them).

## Offline build (this machine, CPU only, the judge image)

    MSYS_NO_PATHCONV=1 docker run --rm -v "<repo>:/work" -v "<outdir>:/out" -w /work \
        lmsysorg/sglang@sha256:a0ae9cefecc0fb68e74a6f3b7f338eb80a53e3e6df4637ec2f024abc5fec07af \
        bash kernels/muse_attention_decode/cuda/verify/compile.sh [-DOKC_HOPPER_CUTLASS=0]

About 45 s; 4 instances (3/4 stages x page 1/other), 80 registers, 32 B of spills outside the tile loops, no
C7515; the consumer tile loop is about 590 static instructions per thread (the first-tile max, the tail mask
and the overflow fix are in that count), the page-1 producer loop 137.

## On the box

Private copy for correctness runs (not the harness mirror): `~/cuda-verify` on the box, run in a fresh container
(see the commands in the Oct 30 session); the harness rungs: `python -m harness gate|bench muse_attention_decode
<kernel> --where box` (timing under the GPU lock). ncu: `python -m harness box sync`, then
`python -m harness box ssh -- docker exec okc bash /work/kernels/muse_attention_decode/cuda/verify/ncu_box.sh b32`.

## Next

1. **Sliding-window verify** (proposed to the lead, Oct 29 about 11:35 pm ET): the same kernel with RoPE in the
   prologue (Q rows and the new keys: ang = pos x inv_freq in fp32 as the reference computes it, a Cody-Waite
   reduction by 2 pi, then the fast sincos), a per-row lower key limit on the window's first tile (key >= pos - 2047),
   the segment range [max(0, seq - 2047), seq + 8) per request, and the plan over the 2,055-key window. Python side
   (cuda_verify.py, make_variant.py's CUDA_VERIFY_SLIDING knob, check_box.py's cases 10 to 15) is in; the kernel
   change follows v043's generation. Worth about +8 percent on each of the verify-16 and verify-32 loads if it
   lands at 10 to 12 us against Triton's 21.9 / 31.8.
2. The remaining full-verify levers are structural and worth 5 to 10 percent: 128-key tiles (per-tile fixed costs
   are about 20 percent of stall samples) need about 120 consumer registers, i.e. a one-warp producer
   (288-thread CTAs, 112 x 288 pool); or f16 scores to free registers (the packed exponential does not help on
   sm_90: ptxas expands ex2.approx.f16x2 to two MUFUs).
3. b1 full verify stays on Triton (26 us against our 30 to 32): the 251-way merge wants a cooperative finalize
   (every CTA sums a slice), not more copies with a last-arriver.
4. Measured and closed: flat partition (slower), 3 stages (slower), page-id lead (no effect), 8 workspace copies
   (much slower), f16 scores (more instructions), QK/PV overlap across the tile edge (no gain), lazy offset (slower
   than the running max).
