"""Correctness and timing of the CUDA verify kernel against the judge's own reference, for the box (an H200
in the judge image). Builds the module, generates the judge's full-attention q_len-8 cases with
problems/muse_attention_decode/reference.py (its generate_input, two seeds), runs the kernel under a
timeout, and prints each case's judge verdict and relative L2 against its bound. With --time, also times
CUDA-graph replays of the kernel on the scored full verify shapes (b16, b32, b1) after a cold L2, and of
the baseline when FA3 is present. Run under compute-sanitizer before any timing:

    cd /work && python kernels/muse_attention_decode/cuda/verify/check_box.py                  # the 16-test subset
    compute-sanitizer --tool memcheck python kernels/muse_attention_decode/cuda/verify/check_box.py --cases 0 --seeds 11
    python kernels/muse_attention_decode/cuda/verify/check_box.py --time --reps 20

--cases takes indexes into CASES below (default all); --mode / --stages / --target set the kernel knobs.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "problems" / "muse_attention_decode"))
import cuda_verify  # noqa: E402

# The judge's tests that this kernel serves (TASK.md's list), then the scored full verify shapes.
CASES = [
    dict(batch=2, ctx=100000, heads="tp8", layer="full", q_len=8, page=1),
    dict(batch=4, ctx=6000, heads="tp8", layer="full", q_len=8, dist="edges"),
    dict(batch=1, ctx=1048576, heads="tp8", layer="full", q_len=8),
    dict(batch=2, ctx=20000, heads="dp", layer="full", q_len=8, dist="soft"),
    dict(batch=2, ctx=20000, heads="dp", layer="full", q_len=8, dist="coherent"),
    dict(batch=16, ctx=80000, heads="tp8", layer="full", q_len=8, page=1, spread="agentic", dist="coherent"),
    dict(batch=32, ctx=80000, heads="tp8", layer="full", q_len=8, page=1, spread="agentic", dist="coherent"),
    dict(batch=1, ctx=80000, heads="tp8", layer="full", q_len=8, page=1, dist="coherent"),
    dict(batch=3, ctx=4000, heads="tp8", layer="full", q_len=8, page=64, kv_scale=0.015625),
    dict(batch=5, ctx=5000, heads="tp8", layer="full", q_len=8, spread="mixed", page=1),
    # Sliding-window verify: the judge's three tests, then the scored shapes (indexes 10 to 15).
    dict(batch=5, ctx=5000, heads="tp8", layer="sliding", q_len=8, spread="mixed", page=1),
    dict(batch=3, ctx=4000, heads="tp8", layer="sliding", q_len=8, page=1, kv_scale=0.015625),
    dict(batch=4, ctx=6000, heads="tp8", layer="sliding", q_len=8, dist="soft", page=1),
    dict(batch=1, ctx=80000, heads="tp8", layer="sliding", q_len=8, page=1, dist="soft"),
    dict(batch=16, ctx=80000, heads="tp8", layer="sliding", q_len=8, page=1, spread="agentic", dist="soft"),
    dict(batch=32, ctx=80000, heads="tp8", layer="sliding", q_len=8, page=1, spread="agentic", dist="soft"),
]
SCORED = [5, 6, 7, 13, 14, 15]
FULL_CASES = "0,1,2,3,4,5,6,7,8,9"
SLIDING_CASES = "10,11,12,13,14,15"


def load_ref():
    spec = importlib.util.spec_from_file_location("okc_reference", str(ROOT / "problems" / "muse_attention_decode" / "reference.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def case_name(c: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in c.items())


def run_case(ref, c: dict, seed: int, args) -> str:
    data = ref.generate_input(seed=seed, **c)
    if not cuda_verify.supported(data):
        return "unsupported by the CUDA path"
    torch.cuda.synchronize()
    t0 = time.time()
    out = cuda_verify.run(data, stages=args.stages, mode=args.mode, target=args.target)
    torch.cuda.synchronize()
    dt = time.time() - t0
    if not torch.isfinite(out.float()).all():
        bad = int((~torch.isfinite(out.float())).sum())
        return f"FAIL: {bad} non-finite outputs ({dt * 1e3:.1f} ms)"
    raw = ref.collect(data, out)
    ok, msg = ref.check_implementation(data, raw)
    # A second run on the same inputs: the workspace and counters must come back clean. fp32 atomics add in
    # a data-dependent order, so a last-bit difference is expected; a wrong second run is not.
    out2 = cuda_verify.run(data, stages=args.stages, mode=args.mode, target=args.target)
    torch.cuda.synchronize()
    ok2, msg2 = ref.check_implementation(data, ref.collect(data, out2))
    d = (out.float() - out2.float())
    rel = float(d.norm() / out.float().norm().clamp(min=1e-12))
    rerun = "identical" if torch.equal(out, out2) else f"differs by rel L2 {rel:.1e}, max {float(d.abs().max()):.2e}, {'pass' if ok2 else 'FAIL ' + msg2}"
    return f"{'pass' if ok else 'FAIL'}: {msg}; rerun {rerun}; {dt * 1e3:.1f} ms eager; {cuda_verify.describe(data)}"


def time_graph(fn, reps: int, flush: torch.Tensor) -> float:
    """Median microseconds of CUDA-graph replays after a cold L2, as the judge times."""
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        flush.fill_(1)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1) * 1e3)
    times.sort()
    return times[len(times) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="")
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--stages", type=int, default=None)
    ap.add_argument("--mode", type=int, default=None)
    ap.add_argument("--target", type=int, default=None)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--baseline", action="store_true", help="also time SGLang's baseline.py on the scored shapes")
    args = ap.parse_args()
    t0 = time.time()
    cuda_verify.build(verbose=False)
    print(f"built in {time.time() - t0:.1f} s; smem {cuda_verify.build().verify_smem_bytes(args.stages or 4)} B per CTA")
    ref = load_ref()
    idx = [int(x) for x in args.cases.split(",") if x] or list(range(len(CASES)))
    seeds = [int(x) for x in args.seeds.split(",") if x]
    for i in idx:
        for seed in seeds:
            try:
                res = run_case(ref, CASES[i], seed, args)
            except Exception as e:  # noqa: BLE001
                res = f"ERROR {type(e).__name__}: {str(e)[:300]}"
            print(f"[{i}] seed {seed} {case_name(CASES[i])}: {res}", flush=True)
    if args.time:
        flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
        base = None
        if args.baseline:
            spec = importlib.util.spec_from_file_location("okc_baseline", str(ROOT / "problems" / "muse_attention_decode" / "baseline.py"))
            base = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(base)
        for i in SCORED:
            data = ref.generate_input(seed=601 + i, **CASES[i])
            us = time_graph(lambda: cuda_verify.run(data, stages=args.stages, mode=args.mode, target=args.target), args.reps, flush)
            line = f"[{i}] {case_name(CASES[i])}: ours {us:.1f} us raw ({cuda_verify.describe(data)})"
            if base is not None:
                bus = time_graph(lambda: base.kernel_fn(data), args.reps, flush)
                line += f"; SGLang {bus:.1f} us; ratio {bus / us:.3f}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
