"""Sweep a kernel's module-level tunables on chosen scored shapes, timing CUDA-graph replays
after a cold L2, the way the judge and harness/bench.py time them. Runs inside the image:

    python -m harness run -- python tools/sweep.py muse_attention_decode kernels/muse_attention_decode/v003_tunable.py \
        --shapes 3,5,9,11 --grid "BLOCK_N=64,128;NUM_WARPS=4,8;NUM_STAGES=2,3,4" --reps 10

Each grid point sets the named module attributes on the kernel module before kernel_fn runs,
so the kernel must read them at call time. Prints one row per configuration with the median
replay time per shape and a weighted total (the spec's shape weights), best first.

The same loop can run at import time inside a check run (prepare() for the weighted problems),
printing into the judge's log tail: one check, many measurements on a real H200.
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
import time

sys.path.insert(0, "/work")
import torch  # noqa: E402

from harness.bench import FLUSH_BYTES, capture, empty_graph_us, timed_replay  # noqa: E402
from harness.gate import case_kwargs, check, clone_tree, load_kernel, load_problem, make_input, make_weights  # noqa: E402


def parse_grid(spec: str) -> list[dict]:
    axes = []
    for part in [p for p in spec.split(";") if p.strip()]:
        name, _, values = part.partition("=")
        vals = []
        for v in values.split(","):
            v = v.strip()
            vals.append(int(v) if v.lstrip("-").isdigit() else float(v) if v.replace(".", "", 1).lstrip("-").isdigit() else v)
        axes.append([(name.strip(), v) for v in vals])
    return [dict(combo) for combo in itertools.product(*axes)] if axes else [{}]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("kernel")
    ap.add_argument("--shapes", default="", help="scored shape indices, default all")
    ap.add_argument("--grid", default="", help='"NAME=v1,v2;NAME2=v3" over module attributes')
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--check", action="store_true", help="run the correctness check on each configuration's first replay")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    ref, spec = load_problem(a.problem)
    kernel = load_kernel(a.kernel)
    has_weights = bool(spec.get("has_weights"))
    cases = list(enumerate(spec["benchmarks"]))
    if a.shapes:
        want = {int(x) for x in a.shapes.split(",")}
        cases = [(i, c) for i, c in cases if i in want]
    grid = parse_grid(a.grid)
    device = "cuda"
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device=device)
    overhead = empty_graph_us(flush)
    weights = make_weights(ref, spec, [c for _, c in cases], device, 1000)
    state = None
    if has_weights:
        state = kernel.prepare(clone_tree(weights)) if hasattr(kernel, "prepare") else clone_tree(weights)
    print(f"sweep {a.problem} {a.kernel} on {torch.cuda.get_device_name(0)}: {len(grid)} configurations x {len(cases)} shapes x {a.reps} reps")

    inputs = {i: make_input(ref, c, int(c.get("seed", 500 + i)), device, weights) for i, c in cases}
    results = []
    for cfg in grid:
        for k, v in cfg.items():
            if not hasattr(kernel, k):
                raise SystemExit(f"{a.kernel} has no module attribute {k}")
            setattr(kernel, k, v)
        row = {"config": cfg, "us": {}, "ok": True}
        t0 = time.time()
        for i, c in cases:
            data = clone_tree(inputs[i])
            try:
                g, out = capture(kernel.kernel_fn, data, state, has_weights)
                g.replay()
                torch.cuda.synchronize()
                if a.check:
                    ok, msg = check(ref, data, out, weights)
                    if not ok:
                        row["ok"] = False
                        row.setdefault("fail", {})[i] = msg[:200]
                ts = [max(timed_replay(g, flush) - overhead, 0.01) for _ in range(a.reps)]
                row["us"][i] = statistics.median(ts)
                del g, out
            except Exception as e:
                row["ok"] = False
                row.setdefault("fail", {})[i] = f"{type(e).__name__}: {str(e)[:160]}"
                row["us"][i] = float("inf")
            del data
            torch.cuda.empty_cache()
        row["total"] = sum(float(c.get("weight", 1)) * row["us"][i] for i, c in cases)
        row["s"] = round(time.time() - t0, 1)
        results.append(row)
        cells = "  ".join(f"[{i}] {row['us'][i]:9.1f}" for i, _ in cases)
        print(f"  {json.dumps(cfg):<48} {cells}  weighted {row['total']:11.1f} us{'' if row['ok'] else '  FAIL ' + json.dumps(row.get('fail'))[:120]}", flush=True)

    results.sort(key=lambda r: r["total"])
    print("best first:")
    for r in results[:8]:
        print(f"  {r['total']:11.1f} us  {json.dumps(r['config'])}{'' if r['ok'] else '  (FAIL)'}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"problem": a.problem, "kernel": a.kernel, "shapes": [i for i, _ in cases], "reps": a.reps,
                       "gpu": torch.cuda.get_device_name(0), "results": results}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
