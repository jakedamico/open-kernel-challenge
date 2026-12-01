# Open Kernel Challenge: attention decode

A quick attempt at the [Muse Spark Open Kernel Challenge](https://openkernelchallenge.dev)
(Oct–Nov 2026) problem `muse_attention_decode`. The goal was to run one decode step of Muse Spark's
gated attention faster on an H200 than SGLang's own kernel does. The cache is a paged FP8 KV cache,
and each step attends over a 2,048-token sliding window or a full context of about 80K tokens, at
batch 1, 16 or 32, as a single decode token or an 8-token speculative verify block.

**Result:** 2.06x faster than SGLang, placing 586th of 1,380 entries (the top entry reached 3.34x).
I worked on it for two days and stopped rather than keep paying for rented GPUs.

## Strategy

- **A kernel for each shape.** Batch-1 steps are limited by latency and batch-32 full attention by
  memory bandwidth, so the submission sends each shape family to its own kernel and launch settings.
- **Triton everywhere, CUDA where it is faster.** A split-KV Triton kernel handles every shape.
  Hand-written sm_90a CUDA kernels (built with `load_inline`) replace it for full-attention verify
  (FP8 wgmma with a producer/consumer cp.async ring), full-attention decode, and batch-1 sliding
  verify (a cooperative kernel that runs in one wave).
- **Low fixed overhead.** QK-norm, RoPE, the cache write and the output norm-gate are fused into the
  attention kernel. Split counts are sized to fill the GPU exactly once (one wave). At batch 1 the
  splits merge with atomics instead of a separate combine launch, and where a combine launch remains,
  programmatic dependent launch overlaps its start with the attention kernel.
- **Lower precision where the rules allow it.** The QK dot uses FP8 on the tensor cores, PV is
  computed in f16, and the softmax runs on packed f16 values.
- **Timing measured the way the judge measures it.** A ladder of checks runs before the official
  judge:
  1. lint;
  2. correctness in the judge's Docker image on a local RTX 5070;
  3. timing on a rented Hopper GPU with CUDA graphs and a cold L2 cache;
  4. official check runs;
  5. scored runs.

  Every run logs its hypothesis and predicted speedup before it starts, in `experiments.jsonl`.

## Layout

- `kernels/muse_attention_decode/v077_coop_b1.py`: the final submission (a single file with the CUDA
  embedded). Its docstring traces every version.
- `kernels/muse_attention_decode/cuda/`: the CUDA kernels and notes on each.
- `harness/`: the development loop (`python -m harness ...`).
- `tools/`: sweeps, variant builders and SASS checks.
- `reports/`: research on H200 decode techniques and on kernel languages.

Apache-2.0, per the challenge terms.
