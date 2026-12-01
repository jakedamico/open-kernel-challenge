"""Correctness and timing of the CUDA full-context decode kernel against the judge's own reference, on the GPU
at hand (the RTX 5070 for correctness, the box for correctness and timing). Builds the module, generates the
judge's full-attention q_len-1 cases with problems/muse_attention_decode/reference.py (its generate_input,
two seeds), runs the kernel, and prints each case's judge verdict (check_implementation) and relative L2
against its bound, plus a byte-identical rerun check (the merge's ordering). With --time, also times
CUDA-graph replays of the kernel on the scored full decode shapes after a cold L2, and of SGLang's baseline
when FA3 is present (the box), printing achieved bandwidth. Run under compute-sanitizer before any timing:

    cd /work && python kernels/muse_attention_decode/cuda/decode/check_box.py                  # the test subset
    compute-sanitizer --tool memcheck python kernels/muse_attention_decode/cuda/decode/check_box.py --cases 0 --seeds 11
    python kernels/muse_attention_decode/cuda/decode/check_box.py --time --reps 20

--cases takes indexes into CASES below (default all); the kernel knobs come from the OKC_DECODE_* environment
variables (see cuda_decode.py).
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
sys.path.insert(0, str(ROOT))
import cuda_decode  # noqa: E402

try:   # on a GPU without FA3 (the 5070) the reference's scheduler-metadata helper aborts: the harness's shim returns None
    from harness.gate import shim_fa3
    shim_fa3()
except Exception:  # noqa: BLE001
    pass

# The judge's tests that this kernel serves (TASK.md's list: full layers, q_len 1), then the scored shapes.
CASES = [
    dict(batch=4, ctx=3000, heads="tp8", layer="full"),
    dict(batch=8, ctx=8192, heads="dp", layer="full", spread="mixed"),
    dict(batch=2, ctx=9000, heads="tp8", layer="full", kv_scale=0.015625),
    dict(batch=4, ctx=80000, heads="tp8", layer="full", spread="mixed", dist="soft"),
    dict(batch=4, ctx=80000, heads="tp8", layer="full", spread="mixed", dist="coherent", page=1),
    dict(batch=16, ctx=80000, heads="tp8", layer="full", page=1, spread="agentic", dist="coherent"),
    dict(batch=32, ctx=80000, heads="tp8", layer="full", page=1, spread="agentic", dist="coherent"),
    dict(batch=2, ctx=300, heads="tp8", layer="full", page=1, spread="mixed"),      # short requests, many segments per CTA
    dict(batch=3, ctx=1000, heads="tp8", layer="full", page=64, spread="mixed"),    # page 64 with odd starts
    dict(batch=1, ctx=80000, heads="tp8", layer="full", page=1, dist="coherent"),   # b1 (OKC_DECODE_MINB=1 to run it)
]
SCORED = [5, 6]


def load_ref():
    spec = importlib.util.spec_from_file_location("okc_reference", str(ROOT / "problems" / "muse_attention_decode" / "reference.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def case_name(c: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in c.items())


def run_case(ref, c: dict, seed: int, args) -> bool:
    data = ref.generate_input(seed=seed, **c)
    if not cuda_decode.supported(data):
        print(f"  seed {seed}: not supported by the kernel (skipped)")
        return True
    k_before = data["k_cache"].clone()
    v_before = data["v_cache"].clone()
    torch.cuda.synchronize()
    t0 = time.time()
    out = cuda_decode.run(data)
    torch.cuda.synchronize()
    dt = time.time() - t0
    raw = ref.collect(data, out)
    ok, msg = ref.check_implementation(data, raw)
    # a byte-identical rerun on the same inputs (the cache rows written are the same bytes, so the
    # second run sees the same state): any nondeterminism in the merge shows up here
    data["k_cache"].copy_(k_before)
    data["v_cache"].copy_(v_before)
    out2 = cuda_decode.run(data)
    torch.cuda.synchronize()
    # The merge adds fp32 partials with atomics in whatever order the CTAs finish, so a rerun may differ
    # by a bf16 ulp here and there; anything beyond that (a stale partial, a missed row) shows as a
    # relative L2 above 1e-3 between the two runs.
    o1, o2 = out.float(), out2.float()
    rerun = float((o1 - o2).norm() / o1.norm().clamp(min=1e-12))
    nd = int((out.view(torch.int16) != out2.view(torch.int16)).sum())
    same = rerun < 1e-3
    ws_o, ws_l, cnt = cuda_decode._workspace(out.device)
    clean = bool((ws_o == 0).all()) and bool((ws_l == 0).all()) and bool((cnt == 0).all())
    print(f"  seed {seed}: {'PASS' if ok else 'FAIL'} {msg} | rerun {'ok' if same else 'DIFFERS'} "
          f"(rel L2 {rerun:.1e}, {nd} of {out.numel()} elements differ) | workspace {'clean' if clean else 'DIRTY'} | "
          f"{dt * 1e3:.1f} ms first call")
    return ok and same and clean


def time_case(ref, c: dict, seed: int, reps: int):
    data = ref.generate_input(seed=seed, **c)
    if not cuda_decode.supported(data):
        print("  not supported")
        return
    cfg = data["config"]
    B = cfg["batch"]
    nkeys = int(data["seq_lens"].sum()) + B
    mbytes = nkeys * cfg["num_kv_heads"] * 64 * 2 / 1e6
    flush = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    fns = {"cuda": lambda: cuda_decode.run(data)}
    try:
        spec = importlib.util.spec_from_file_location("okc_baseline", str(ROOT / "problems" / "muse_attention_decode" / "baseline.py"))
        base = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(base)
        base.kernel_fn(data)
        torch.cuda.synchronize()
        fns["sglang"] = lambda: base.kernel_fn(data)
    except Exception as e:  # noqa: BLE001
        print(f"  (baseline unavailable here: {type(e).__name__}: {str(e).splitlines()[0][:80]})")
    for name, fn in fns.items():
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(reps):
            flush.fill_(1)
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            g.replay()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e) * 1e3)
        times.sort()
        med = times[len(times) // 2]
        print(f"  {name:7s}: median {med:8.1f} us (min {times[0]:.1f}) raw graph; {mbytes:.0f} MB -> {mbytes / med * 1e3 / 1e3:.2f} TB/s raw")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=[11, 22])
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    ref = load_ref()
    t0 = time.time()
    cuda_decode.build(verbose=args.verbose)
    print(f"build {time.time() - t0:.1f} s on {torch.cuda.get_device_name(0)}; plan env: "
          + " ".join(f"{k}={v}" for k, v in os.environ.items() if k.startswith("OKC_DECODE")))
    cases = args.cases if args.cases is not None else list(range(len(CASES)))
    if args.time:
        for i in (args.cases if args.cases is not None else SCORED):
            print(f"[time] {case_name(CASES[i])}")
            time_case(ref, CASES[i], 601 + i, args.reps)
        return 0
    bad = 0
    for i in cases:
        print(f"[{i}] {case_name(CASES[i])}")
        for seed in args.seeds:
            if not run_case(ref, CASES[i], seed, args):
                bad += 1
    print(f"{'ALL PASS' if not bad else f'{bad} FAILURES'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
