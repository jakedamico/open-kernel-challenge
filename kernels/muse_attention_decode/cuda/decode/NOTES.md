# cuda/decode: the full-context decode kernel (q_len 1, batch 16 and 32)

Owner: the cuda-decode agent (PLAN.md). Variant numbers v050 to v059 are claimed for its integration
variants. Nothing here reaches the judge before it has passed the judge's 16 cases and compute-sanitizer
on the box; the lead sends the check.

## Files

| file | what |
|---|---|
| `decode_kernel.cu` | the kernel and its host launcher (one load_inline module; `decode_launch`, `decode_smem_bytes`) |
| `cuda_decode.py` | Python side: `build()` (load_inline, sm_90a on Hopper, sm_120 on the 5070), `supported(data)`, `plan()`, `run(data)`; knobs by env var |
| `standalone.py` | a kernel file for the harness: CUDA on full q_len-1 steps at batch 2 to 32, the PyTorch starter elsewhere |
| `check_box.py` | the judge's reference on this kernel's cases (two seeds), a byte-identical rerun check, workspace-clean check, graph timing with bandwidth |
| `compile.sh` | the offline CPU-only build in the judge image (sm_90a or sm_120) with the ptxas report and a SASS census |

## Design (the report's technique 7, written from scratch)

- **Work unit.** A CTA is 256 threads: 4 consumer warps and a 4-warp producer group. Consumer warp w owns
  KV head (w & 1) of the head pair and keys [32 (w >> 1), +32) of each 64-key tile. `__launch_bounds__(256, 2)`:
  128 registers per thread, no setmaxnreg (the consumer needs about 100). Two CTAs per SM at 49 KB of
  dynamic shared memory (3 stages x 16 KB).
- **Partition.** Flat (mode 1): the batch's keys are concatenated per head pair with a SEGK-key gap after every
  request; CTA c of 2 x SMs takes the c-th equal share and runs one segment per (request, pair) it overlaps,
  so a request boundary is charged to the CTA that crosses it. The prefix sums come from one warp's scan of
  seq_lens at kernel start (batch <= 32). Mode 0: grid (splits, pairs, B), CTA (s, p, b) takes keys
  [s kps, (s+1) kps) of request b. Both roles walk the same segment list; the ring's tile counter runs across
  segments.
- **Producer.** Thread p: 16-byte chunk (p & 7) of rows (p >> 3) + 16 j, j < 4, of each tile: 8 `cp.async.cg` per
  tile (K and V, whole 128-byte rows), rows at or past min(seq, end) zero-filled (src-size 0), page ids of the
  next tile loaded into registers before this tile's copies, `cp.async.mbarrier.arrive.noinc` on full[stage]
  (count 128). It waits empty[stage] (count 4: one arrive per consumer warp) before reusing a stage.
- **Shared layouts.** K tile [64 rows][128 B], chunk c of row r at `r*128 + ((c ^ ((r & 1) << 2)) << 4)`: a
  quarter-warp's four tig lanes x two rows hit eight distinct chunk slots. V tile [64][128 B], chunk c at
  `r*128 + ((c ^ (((r >> 1) & 3) << 1)) << 4)`: a half-warp's 8-byte reads of rows 2 tig + const land in four
  distinct 32-byte segments.
- **QK^T.** f16 `mma.sync m16n8k16`, A = the 8 query heads (rows 8..15 zero), B = K from one 16-byte LDS per key
  per thread converted with `cvt.rn.f16x2.e4m3x2`. Thread (g, tig) holds dims [16 tig, +16) of both Q and its
  key, so k-step s of the MMA uses dims 16 tig + 4 s + {0, 1} (k = 2 tig, 2 tig + 1) and + {2, 3} (k = 2 tig + 8,
  + 9): a consistent permutation of the 64 dims, no ldmatrix. Queries are f16 with qk_scale x sm_scale x log2(e)
  x k_scale folded in (the sm_90 decode dot is an f16 HMMA anyway; the report's accuracy fix).
- **Softmax.** Scores land in the C layout (head g, keys 2 tig, 2 tig + 1 of each n-tile). Row max over the warp's
  32 keys (8 values, two xor shuffles), running (m, l) per head, P = ex2(s - m); the O rescale by alpha is skipped
  when no head's max moved (a warp vote). Masking only on a tile that reaches past the segment end.
- **PV, swapped.** O^T[dims, heads] += V^T[dims, keys] P^T[keys, heads]: A = V^T from four 8-byte LDS per 16 keys
  (keys 2 tig, +1, +8, +9; dims 8 g .. 8 g + 7), two keys' bytes paired with `prmt 0x5140 / 0x7362`, then cvt;
  B = P straight from the score registers (keys 2 tig, 2 tig + 1, + 8, + 9 of the k-tile are exactly the C
  columns the thread holds). Every output element is real: thread (g, tig) ends with heads 2 tig and 2 tig + 1 x
  dims 8 g .. 8 g + 7 (16 floats). 8 HMMA per 32 keys instead of 16.
- **Merge.** Per segment, each warp adds O 2^m (`red.global.add.v4.f32`) and l 2^m into workspace copy
  (blockIdx.x % ncopy) of the (request, pair) group; consumer-only barrier; thread 0 adds the segment's key count
  to the group's ticket with `atom.acq_rel.gpu`; the CTA that completes seq + 1 keys finalizes: `fence.acq_rel.gpu`,
  `__ldcg` reads, o = O v_scale / l, RMSNorm x sigmoid(gate), 16-byte bf16 stores, then zeroes exactly what each
  thread read and the ticket. The absolute frame is safe because QK-norm bounds the scores (about 63 log2 units;
  guard at 126).
- **New token.** The segment whose range reaches position seq builds the pair's K row (RMS, 1/k_scale, E4M3) and V
  row (1/v_scale, E4M3) with two warps each, stores them to cache_loc's row, and patches them into the tile in
  shared memory after the producer's zero-fill landed (16 threads x 16 B, then a consumer barrier).

## Status

- Oct 30 2026, about 3 am ET: first version written.
- Oct 30 2026, about 4 am ET: sm_90a build 128 registers (launch bounds 256 x 2), 8 to 16 B of spill outside the
  tile loop, 49 KB smem, 32 s of nvcc. The judge's reference passes every case here (check_box.py: 10 cases x 2
  seeds) on the 5070 and the box; compute-sanitizer memcheck and synccheck clean; racecheck flags only the
  producer's cp.async writes against the consumers' LDS (ordered by the mbarriers, which it does not model).
  v050_cuda_decode.py (make_variant.py from v030) gate 28/28 with graph tests on the 5070.
- Oct 30 2026, 4:40 am ET, FIRST BOX TIMING (H100, `try --judge`, 30 paired replays, overhead subtracted):
  b16 full decode 127.3 us vs SGLang 217.7 (1.708x), b32 239.0 vs 415.3 (1.741x); tests 32/32. That is 2.6 to
  2.7 TB/s of the H100's 3.35; vjeux's public kernel on the same box reads 120.0 / 230.3 (1.82x / 1.80x) and
  86.4 / 165.9 on the judge's H200, so the H200 estimate is about 92 / 172 us.
- Oct 30 2026, 4:50 am ET: E4M3 pairs converted through a PTX mov.b32 unpack (no shift for the high half):
  consumer tile loop 273 -> 251 instructions; correctness unchanged on the 5070. Knob sweep (stages 2/4, SEGK
  0/768, 1 CTA per SM) running on the box.
- Oct 30 2026, 5:30 am ET, box sweep (`try --judge`, b16 / b32 full decode, us): stages 2 124.3 / 237.6, 3 127.3 /
  239.0, 4 128.0 / 240.4; SEGK 0 127.0 / 238.6, 384 127.3 / 239.0, 768 127.4 / 240.1; 1 CTA per SM 134.9 / 256.6.
  Defaults now 2 stages (v050); v051 is the 3-stage alternative for the judge's H200 (1.4x the bandwidth per SM).
  v050 at 2 stages: 125.2 / 237.0 (1.744x / 1.751x), tests 32/32.
- Oct 30 2026, 5:40 am ET, ncu on b32 full decode (ncu_box.sh; the harness's `profile` cannot render this kernel
  yet): 236.6 us, DRAM 83.8 percent of peak (661.7 MB, 2.80 TB/s), L2 hit rate 5.8 percent, shared-memory load
  bank conflicts 0 (store 77), issue active 33 percent, achieved occupancy 24.6 of 25 percent (2 CTAs per SM by
  registers; shared memory would allow 3), stalls per issue: long_scoreboard 7.6, wait 2.0, short_scoreboard 0.4.
  Reading: at the H100's random-gather ceiling (vjeux's kernel: 85 percent); the knobs that remain matter on the
  H200 (bytes in flight), not here.
- Open: one `try` of v050 (unpack build, 3 stages) failed its first CUDA test on a worker that had the previous
  build of the module loaded in the same process (an exception inside the harness's collect, text truncated;
  the worker was retired as unhealthy); the same build passed 32/32 in six later tries, two full box gates and
  memcheck on that exact test and seed. stress_box.py repeats the calls hundreds of times to find it.
- Oct 30 2026, 6:00 am ET: READY FOR THE JUDGE (PLAN.md Handoffs). v050 (2 stages), v051 (3), v052 (4): lint clean;
  v050 gate 28/28 with graphs on the 5070 and twice on the box; stress_box.py 6,640 calls clean. Asked the lead for
  v050's clean check at the 8 pm ET reset, v051 second (the stage count is the one knob the H100 cannot settle for
  the H200), v052 only if they differ. Expected on the H200: b16/b32 full decode about 90 to 95 / 170 to 175 us
  (v030's Triton: 112 / 203), about +0.07 on the score at the shell's other shapes.
- Oct 30 2026, 6:20 am ET, the tail: a per-CTA globaltimer timeline (timeline_box.py) on the box shows every CTA
  starting within 0.3 us and the ends spread 223 to 242 us on b32 (116 to 130 on b16): an 8 to 11 percent
  finish-time spread from uneven DRAM service, 3 to 4 percent of elapsed time as idle SMs. More, smaller CTAs
  (waves) lose: 3 per SM 140.0 / 263.7, 4 per SM 131.6 / 244.0, 8 per SM 143.9 / 255.0 against 2 per SM's
  125.2 / 237.0, so the single wave stays. A dynamic tail pool (chunks by atomic) is the only fix and is parked.
- v051 (3 stages) 127.5 / 239.6 and v052 (4 stages) 127.8 / 241.9 confirmed on their exact bytes, tests 32/32.
- Oct 30 2026, 10:15 am ET: the kernel builds on cuda/common/okc_portable.cuh (build.embed inlines it into the
  variants; the include line must stay bare for embed's pattern). v050/v051/v052 regenerated and re-validated
  (5070 check, box gate 28/28 with graphs, stress clean, try 127.7 / 242.7 us). The worker anomaly struck twice
  (both: the first 3-stage launch in a worker that had run other builds of the module) and does not reproduce
  in fresh processes (repro_box.py, repro2_box.py); the launcher now checks the attribute call and the launch.
  Page-id prefetch two tiles ahead: no change. Waiting on the lead's judge checks at the 8 pm ET reset.

