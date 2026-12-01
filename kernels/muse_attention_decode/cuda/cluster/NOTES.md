# cuda/cluster: a single-launch CLUSTER sliding verify kernel (lead, Oct 30 2026) -- PARKED

Owner: the lead (PLAN.md Handoffs, Oct 30 4:32 pm ET). Never sent to the judge; no vNNN in kernels/ uses it.

## What it is

`cluster_verify.cu`: sliding-window q_len-8 steps in one launch. Grid (C, HKV, B) in clusters of (C, 1, 1), one cluster
per (request, KV head); CTA c takes a run of the window's 64-key tiles; 8 warps (two sets of 4 over alternate tiles);
every tile's K/V copied at once (cp.async), the new K/V rows and the queries built while they land (RMS norm, RoPE
from the reference's own fp32 angle with a Cody-Waite reduction, E4M3 query rounding), one pass converts K and V to
f16 rows, f16 mma.sync for QK^T and PV (sm_90 has no native FP8 mma.sync: ptxas upcasts both operands at every
m16n8k32 e4m3), warps w and w+4 combine through a 64-thread named barrier, each CTA pushes its partial rows (f16 O,
fp32 max and sum) into the owning CTA's shared memory (row R -> CTA R % C) with st.shared::cluster, one cluster
barrier, each CTA finishes its rows from local shared memory. No workspace, atomics, tickets or zeroing.

`tools/build_cluster_variant.py` embeds it into a shell (default v075) as one load_inline module and routes sliding
q_len-8 steps with batch <= CLUSTER_MAX_B to it; `--prof` compiles per-CTA phase stamps (clock64 + globaltimer) that
`runs/study/cluster/m_prof.py` prints (box: `python -m harness table muse_attention_decode runs/study/cluster/m_prof.py`).
Test builds are in tests/ (t076..t082, every sliding verify batch on the kernel); earlier kernel versions are kept as
*.cu.txt beside it.

## Where it stopped

Correct: box gate 28/28 with graphs on every version (all six sliding verify cases, kv_scale 1/64, b1/b16/b32 scored).
Speed on b1 sliding verify (box, net of the empty graph): 13.5 us (FP8 mma.sync, 4 warps) -> 14.5 (8 warps) -> 11.7
(early loads, table-free RoPE) -> 12.1 (fp32 push) -> **10.8** (f16 push) -> 12.1 (3 warp sets: more DSMEM) -> 11.2
(in-CTA combine; noise is +-0.4 us per phase run to run). Triton (v072) reads 10.3 to 10.6 on the same shape. Phase stamps
of the best build: copies issued 2.1 us after CTA start (seq -> page ids: two dependent DRAM trips), tiles landed 3.0,
f16 pass 0.4, tiles 1.6 to 1.7 (two per warp), push 0.5, cluster barrier wait 1.1 to 1.3 (stragglers + the barrier),
merge 0.8, plus about 2 us between the graph's start and the first CTA / after the last. The DSMEM volume is the cost
that surprised: pulling 32 KB per CTA took 2 us, pushing it 0.8.

vjeux's planner (runs/study/vjeux_3fa2f6b, read for design only) records the same outcome: for q_len 8 with few
requests, "plain split-KV with one tile per CTA and the cooperative finalize (every CTA normalizes a slice of the 128
rows) beats clusters" (H200 b1: 13.0 -> 10.2 -> 9.6 us); clusters also lost for b1/b16 sliding decode. So the lever
for the batch-1 and sliding shapes is the finalize (cooperative, every CTA a slice, one workspace copy), not clusters.

## The cooperative kernels (Fri Oct 30, from about 5:15 pm ET; stamp 05:32 PM)

- **coop_verify.cu (in v077_coop_b1.py, the candidate):** one 64-key tile per CTA, grid (33, HKV, B) on a sliding layer;
  the cluster kernel's prologue and tile code; partials into a workspace in an absolute exponent frame (red.v2), every
  CTA waits at the group's arrival counter and finishes one or two rows, the last one out resets the counters. b1 sliding
  verify 8.8 us on the box vs 10.5 for the Triton path; gate 28/28 with graphs; memcheck clean with batches up to 5 routed
  to it. The whole grid must be resident (spin wait): _coop_takes checks the occupancy capacity.
- **coop_verify2.cu (runs/study/cluster/make_coop2.py; never in a vNNN):** several tiles per CTA through a RING-stage
  cp.async ring with an online softmax, sliding and full layers. Correct on every case (gate 28/28 with graphs, batches up
  to 5 and the 1M context routed to it), but slow: b1 full verify 28.7 us at best (grid 264 to 396; capacity 396 = 3 per
  SM) against Triton's 22.0, b1 sliding verify 9.8 (one tile per CTA, the ring costs about 1 us). The per-tile chain of a
  4-warp CTA (land, barrier, f16 pass, barrier, QK, softmax, PV) is about 1.2 us per tile per SM; the page-id prefetch a
  ring ahead changed little. It would need wider CTAs or 128-key tiles. Not pursued further today.
- 05:34 PM ET: an 8-warp version (the two warps of a row group split the tile's keys, each adds its own partial) read 10.2 us
  on b1 sliding verify against the 4-warp kernel's 8.8 (twice the workspace reductions); kept as coop_verify_8warps.cu.txt.
- 05:36 PM ET: a plain-store version (a partial slot per CTA, the finalizing warp merges its row's 33 slots; no reductions or
  zeroing; coop_verify_store.cu, tools/build_coops_variant.py) read 10.3 us against the reduction kernel's 8.8. v077's
  4-warp reduction kernel stays.
- 05:40 PM ET: workspace copies (1/2/4/8) and v4 reductions read 9.0 to 9.3 us (no gain; kept as coop_verify_copies_v4.cu.txt).
  Phase stamps (tests/coop_verify_prof.cu, runs/study/cluster/m_prof_coop.py): CTA lifetime 7.0 us = 1.5 landed, 0.2 f16 pass,
  0.7 tile, 0.5 reductions, **2.25 arrive + wait** (fence drain, the arrival atomic, the poll: serial global round trips),
  1.0 finalize, 0.7 zeroing and departure; about 2 us of launch outside the CTAs.
