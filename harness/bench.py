"""Rung 2: a replica of the judge's timing, run on the GPU at hand.

Runs INSIDE the pinned image (the CLI wraps it: `python -m harness bench <problem> <kernel>`),
locally on the RTX 5070 or on the box (harness/box.py, --where box). Per scored shape:
fresh inputs; the candidate and the baseline each captured as a CUDA graph on their own static
buffers (the same inputs); then `reps` repetitions, each a pair of replays in alternating
order, every replay preceded by a read of a 256 MiB buffer (larger than any L2) and timed with
CUDA events; the empty-graph replay cost, measured the same way, is subtracted from both sides.

Scoring, as TASK.md describes the judge: a shape's speedup is the median of paired ratios
(baseline over candidate, two repetitions with the order swapped); the candidate's time on the
shape is the baseline's median over that; a load's time is the weighted sum of its shapes; the
problem's speedup is the geometric mean over loads; the 95% interval is a bootstrap over the
paired ratios.

Several kernels in one run: `bench <problem> k1.py k2.py ...` builds each shape's inputs and the
baseline's graph once, then times the kernels one after another, each paired against that same
baseline graph exactly as a single kernel is, so one process start, one input generation and one
baseline capture serve them all. Rented hours go to setup, not to the timed replays (a shape's 30
reps are a few milliseconds of GPU work), so a batch costs little more than one kernel. --screen N
times every kernel at N reps first and then only the best --keep at --reps. The run ends with
where its time went (setup, inputs, baseline, compile and capture, check, replays).

Local numbers are not the judge's: the 5070 has a fifth of the H200's bandwidth, a third of its
SMs and no FA3 (so SGLang's attention, decode-layer and prefill baselines can't run here: use
--baseline template, another kernel file, or none). Use them to rank variants; let a check run decide.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

import torch

from .gate import (ROOT, BOOKKEEPING, HOPPER_ONLY, case_kwargs, check, clone_tree, is_hopper, load_kernel,
                   load_problem, make_input, make_weights, short_tb)

FLUSH_BYTES = 256 << 20


def capture(fn, data, state, has_weights, warmups=2):
    scratch = clone_tree(data)
    for _ in range(warmups):
        fn(scratch, state) if has_weights else fn(scratch)
    torch.cuda.synchronize()
    del scratch
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            out = fn(data, state) if has_weights else fn(data)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    return g, out


def timed_replay(g, flush) -> float:
    """Microseconds for one replay after a cold-L2 read."""
    flush.sum()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    g.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0


def empty_graph_us(flush, reps=20) -> float:
    """The replay cost of a graph with nothing in it (PyTorch warns that it is empty; that is the point)."""
    import warnings
    x = torch.zeros(1, device="cuda")
    g = torch.cuda.CUDAGraph()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with torch.cuda.graph(g):
                pass
    except Exception:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            x.add_(0)
    g.replay()
    torch.cuda.synchronize()
    return statistics.median(timed_replay(g, flush) for _ in range(reps))


def paired_ratios(base: list[float], cand: list[float]) -> list[float]:
    """Reps come in swapped-order pairs (even: candidate first, odd: baseline first); each pair's
    ratio is the baseline's two times over the candidate's two, so which side went first cancels."""
    out = []
    for i in range(0, len(base) - 1, 2):
        c = cand[i] + cand[i + 1]
        if c > 0:
            out.append((base[i] + base[i + 1]) / c)
    return out


def geomean(xs):
    return float(torch.tensor(xs, dtype=torch.float64).log().mean().exp()) if xs else float("nan")


def score(shapes: list[dict], boot: int = 1000, seed: int = 0) -> dict:
    """Load times and the overall speedup (+ bootstrap interval) from per-shape results."""
    loads: dict[str, dict] = {}
    for s in shapes:
        l = loads.setdefault(s["load"], {"base_us": 0.0, "cand_us": 0.0})
        l["base_us"] += s["weight"] * s["base_med_us"]
        l["cand_us"] += s["weight"] * (s["base_med_us"] / s["speedup"])
    for l in loads.values():
        l["speedup"] = l["base_us"] / l["cand_us"] if l["cand_us"] else float("nan")
    overall = geomean([l["speedup"] for l in loads.values()])
    rng = random.Random(seed)
    samples = []
    for _ in range(boot):
        lt: dict[str, list[float]] = {}
        for s in shapes:
            rs = s["ratios"]
            med = statistics.median(rng.choice(rs) for _ in rs) if rs else s["speedup"]
            lt.setdefault(s["load"], [0.0, 0.0])
            lt[s["load"]][0] += s["weight"] * s["base_med_us"]
            lt[s["load"]][1] += s["weight"] * (s["base_med_us"] / med)
        samples.append(geomean([b / c for b, c in lt.values()]))
    samples.sort()
    lo, hi = samples[int(0.025 * boot)], samples[int(0.975 * boot) - 1]
    # The judge reports at least +/-1.5%.
    lo, hi = min(lo, overall * 0.985), max(hi, overall * 1.015)
    return {"loads": loads, "speedup": overall, "ci": [lo, hi]}


def resolve_baseline(spec_name: str, problem: str):
    if spec_name == "none":
        return None, "none"
    if spec_name == "sglang":
        if problem in HOPPER_ONLY and not is_hopper():
            # FA3 aborts the process on a non-Hopper GPU (see gate.shim_fa3), so SGLang's
            # attention-based baselines can only be timed on an H200.
            print(f"{problem}'s SGLang baseline needs an H200 (FA3); timing the candidate alone here. "
                  f"Use --baseline template or another kernel file to compare locally.")
            return None, "none (sglang needs an H200)"
        path = ROOT / "problems" / problem / "baseline.py"
    elif spec_name == "template":
        path = ROOT / "problems" / problem / "template.py"
    else:
        path = Path(spec_name)
    return load_kernel(path), str(path)


def summarize(c: dict, has_base: bool) -> None:
    """A candidate's totals from its shapes: with a baseline the judge's score (loads, speedup,
    interval); without one the weighted time per load. `time_us` is the geometric mean over loads
    of the candidate's weighted time either way, lower is better."""
    for k in ("loads", "speedup", "ci", "time_us"):
        c.pop(k, None)
    key = "speedup" if has_base else "cand_med_us"
    timed = [s for s in c["shapes"] if key in s]
    if not timed or len(timed) != len(c["shapes"]):
        return
    if has_base:
        sc = score(timed)
        c.update(loads=sc["loads"], speedup=sc["speedup"], ci=sc["ci"])
        c["time_us"] = geomean([l["cand_us"] for l in sc["loads"].values()])
    else:
        loads: dict[str, float] = {}
        for s in timed:
            loads[s["load"]] = loads.get(s["load"], 0.0) + s["weight"] * s["cand_med_us"]
        c["loads"] = {k: {"cand_us": v} for k, v in loads.items()}
        c["time_us"] = geomean(list(loads.values()))


def rank(cands: list[dict], has_base: bool) -> list[dict]:
    """Best first: by speedup over the baseline (each candidate's own pairing, as the judge scores
    it), else by time; failed or incomplete candidates last."""
    def key(c):
        done = c["ok"] and "time_us" in c
        return (not done, -c["speedup"] if has_base and "speedup" in c else c.get("time_us", float("inf")))
    return sorted(cands, key=key)


def main(argv=None):
    ap = argparse.ArgumentParser(description="rung 2: a replica of the judge's timing")
    ap.add_argument("problem")
    ap.add_argument("kernels", nargs="+", help="one or more kernel files, timed one after another against the same baseline on the same inputs")
    ap.add_argument("--baseline", default="sglang", help="sglang (problems/<p>/baseline.py), template, none, or a kernel file")
    ap.add_argument("--reps", type=int, default=30, help="repetitions per shape (pairs of alternating replays)")
    ap.add_argument("--screen", type=int, default=0, help="with more kernels than --keep: time all of them at this many reps first, then only the best --keep at --reps. "
                    "Even, and 10 or more on the 5070: a third of its long replays land 20 to 90%% slow at random (the "
                    "card also drives the display; an A/A probe of shape 5, Oct 29 2026), so a median of a few reps can be one")
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--shapes", default="", help="comma-separated scored shape indices, default all")
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--no-check", action="store_true", help="skip the correctness check on the candidate's first replay")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    t_start = time.time()
    phases = dict.fromkeys(("setup", "inputs", "baseline", "compile+capture", "check", "replays"), 0.0)
    ref, spec = load_problem(a.problem)
    has_weights = bool(spec.get("has_weights"))
    device = "cuda"
    base_mod, base_name = None, "none"
    try:
        base_mod, base_name = resolve_baseline(a.baseline, a.problem)
    except Exception as e:
        print(f"baseline {a.baseline} failed to import, timing the candidates alone: {short_tb(e)[-400:]}")
    has_base = base_mod is not None
    cases = list(enumerate(spec["benchmarks"]))
    if a.shapes:
        want = {int(x) for x in a.shapes.split(",")}
        cases = [(i, c) for i, c in cases if i in want]
    if a.max_ctx:
        cases = [(i, c) for i, c in cases if int(c.get("ctx", 0)) <= a.max_ctx]
    screening = a.screen > 0 and len(a.kernels) > a.keep
    multi = len(a.kernels) > 1
    result = {"problem": a.problem, "kernels": [str(k) for k in a.kernels], "baseline": base_name, "reps": a.reps,
              "screen": a.screen if screening else 0, "keep": a.keep if screening else None,
              "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "candidates": [], "ok": True}
    print(f"bench {a.problem} {', '.join(str(k) for k in a.kernels)} vs {base_name} on {result['gpu']}: {len(cases)} shapes x "
          + (f"{a.screen} reps, then the best {a.keep} x {a.reps}" if screening else f"{a.reps} reps"), flush=True)

    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device=device)
    overhead = empty_graph_us(flush)
    result["graph_overhead_us"] = round(overhead, 2)
    print(f"empty graph replay: {overhead:.2f} us (subtracted from both sides)", flush=True)

    weights = make_weights(ref, spec, [c for _, c in cases], device, 1000 + a.seed_offset)
    base_state = None
    if has_weights and base_mod is not None:
        base_state = base_mod.prepare(clone_tree(weights)) if hasattr(base_mod, "prepare") else clone_tree(weights)
    cands = []
    for path in a.kernels:
        c = {"kernel": str(path), "name": Path(path).stem, "ok": True, "shapes": []}
        try:
            c["mod"] = load_kernel(path)
            c["state"] = None
            if has_weights:
                c["state"] = c["mod"].prepare(clone_tree(weights)) if hasattr(c["mod"], "prepare") else clone_tree(weights)
                torch.cuda.synchronize()
        except Exception as e:
            c.update(ok=False, error="load or prepare: " + short_tb(e))
            print(f"  FAIL {path}: {c['error'][-300:]}", flush=True)
        cands.append(c)
    phases["setup"] = time.time() - t_start

    def run_stage(group: list[dict], reps: int) -> None:
        """Every shape: fresh inputs and the baseline's graph once, then each candidate in turn,
        paired against that graph."""
        for c in group:
            c["shapes"], c["reps"] = [], reps
        live = [c for c in group if "mod" in c]
        if not live:
            return
        for i, case in cases:
            label = f"[{i}] " + ", ".join(f"{k} {v}" for k, v in case_kwargs(case).items())
            seed = int(case.get("seed", 500 + i)) + a.seed_offset
            shape = {"index": i, "case": case, "load": case.get("load", f"case {i}"), "weight": float(case.get("weight", 1))}
            if multi:
                print(f"  {label}", flush=True)
            t = time.time()
            try:
                data = make_input(ref, case, seed, device, weights)
            except Exception as e:
                for c in live:
                    c["shapes"].append({**shape, "error": "inputs: " + short_tb(e)})
                    c["ok"] = False
                print(f"  FAIL inputs {label}: {short_tb(e)[-300:]}", flush=True)
                continue
            phases["inputs"] += time.time() - t
            g_b = base_data = None
            if base_mod is not None:
                t = time.time()
                try:
                    base_data = clone_tree(data)
                    g_b, _ = capture(base_mod.kernel_fn, base_data, base_state, has_weights)
                except Exception as e:
                    shape["baseline_error"] = short_tb(e)
                    print(f"  baseline FAIL {label}: {shape['baseline_error'][-300:]}", flush=True)
                phases["baseline"] += time.time() - t
            for n, c in enumerate(live):
                entry = dict(shape)
                t0 = time.time()
                try:
                    # The last candidate takes the inputs themselves; the others take copies.
                    cand_data = data if n == len(live) - 1 else clone_tree(data)
                    t = time.time()
                    g_c, out_c = capture(c["mod"].kernel_fn, cand_data, c["state"], has_weights)
                    # One checked replay of the candidate, as the judge checks every timed call.
                    g_c.replay()
                    torch.cuda.synchronize()
                    phases["compile+capture"] += time.time() - t
                    if not a.no_check:
                        t = time.time()
                        ok, msg = check(ref, cand_data, out_c, weights)
                        phases["check"] += time.time() - t
                        entry["check"] = {"ok": bool(ok), "msg": str(msg)}
                        c["ok"] &= bool(ok)
                    t = time.time()
                    cand_t, base_t = [], []
                    for r in range(reps):
                        first, second = (g_c, g_b) if r % 2 == 0 else (g_b, g_c)
                        t1 = timed_replay(first, flush) if first is not None else None
                        t2 = timed_replay(second, flush) if second is not None else None
                        tc, tb = (t1, t2) if r % 2 == 0 else (t2, t1)
                        cand_t.append(max(tc - overhead, 0.01))
                        if tb is not None:
                            base_t.append(max(tb - overhead, 0.01))
                    phases["replays"] += time.time() - t
                    entry["cand_med_us"] = statistics.median(cand_t)
                    entry["cand_min_us"] = min(cand_t)
                    if base_t:
                        entry["base_med_us"] = statistics.median(base_t)
                        entry["ratios"] = paired_ratios(base_t, cand_t)
                        entry["speedup"] = statistics.median(entry["ratios"]) if entry["ratios"] else float("nan")
                    del g_c, out_c, cand_data
                except Exception as e:
                    entry["error"] = short_tb(e)
                    c["ok"] = False
                entry["s"] = round(time.time() - t0, 1)
                c["shapes"].append(entry)
                head = f"    {c['name']:<28}" if multi else f"  {label}:"
                if "error" in entry:
                    print(f"  FAIL {c['name'] if multi else label}: {entry['error'][-300:]}", flush=True)
                elif "speedup" in entry:
                    chk = entry.get("check", {}).get("ok", True)
                    print(f"{head} cand {entry['cand_med_us']:9.1f} us  base {entry['base_med_us']:9.1f} us  speedup {entry['speedup']:.3f}x{'' if chk else '  CHECK FAILED'}", flush=True)
                else:
                    chk = entry.get("check", {}).get("ok", True)
                    print(f"{head} cand {entry['cand_med_us']:9.1f} us (min {entry['cand_min_us']:.1f}){'' if chk else '  CHECK FAILED'}", flush=True)
                torch.cuda.empty_cache()
            del g_b, base_data, data
            torch.cuda.empty_cache()

    # On the box the timing lock (harness/remote.py) is taken here, after the candidates are loaded and
    # built: a CUDA load_inline build (minutes the first time) must not hold the GPU for everyone else.
    lock = contextlib.nullcontext()
    if os.environ.get("OKC_BOX"):
        from .remote import gpu_lock
        lock = gpu_lock(f"bench {', '.join(Path(k).name for k in a.kernels)[:80]}")
    with lock:
        run_stage(cands, a.screen if screening else a.reps)
        for c in cands:
            summarize(c, has_base)
        if screening:
            for c in cands:
                c["screen"] = {"reps": a.screen, **{k: c[k] for k in ("speedup", "ci", "time_us") if k in c}}
            finalists = [c for c in rank(cands, has_base) if c["ok"] and "time_us" in c][: a.keep]
            print(f"screened at {a.screen} reps; the best {len(finalists)} again at {a.reps}: {', '.join(c['name'] for c in finalists)}", flush=True)
            run_stage(finalists, a.reps)
            for c in finalists:
                summarize(c, has_base)

    for c in cands:
        c.pop("mod", None)
        c.pop("state", None)
        for s in c["shapes"]:
            s.pop("ratios", None) if len(s.get("ratios", [])) > 200 else None
    result["candidates"] = cands
    result["ok"] = all(c["ok"] for c in cands)
    if len(cands) == 1:  # the single-kernel layout, as before
        result.update({k: cands[0][k] for k in ("kernel", "shapes", "loads", "speedup", "ci") if k in cands[0]})
    for c in (rank(cands, has_base) if multi else cands):
        tag = "" if c["ok"] else "  (a check FAILED: the number is void)"
        name = f"  {c['name']:<28} " if multi else ""
        reps = f"  at {c.get('reps')} reps" if multi and screening else ""
        if "speedup" in c:
            print(f"{name}speedup {c['speedup']:.4f}x  95% [{c['ci'][0]:.4f}, {c['ci'][1]:.4f}]  over {len(c['loads'])} loads{reps}{tag}")
        elif "time_us" in c:
            print(f"{name}time {c['time_us']:.1f} us (geometric mean over {len(c['loads'])} loads of the weighted time){reps}{tag}")
        elif multi:
            print(f"{name}no total: {c.get('error', 'a shape failed')[-200:]}")
    result["phases_s"] = {k: round(v, 1) for k, v in phases.items()}
    result["s"] = round(time.time() - t_start, 1)
    print(f"time {result['s']} s: " + ", ".join(f"{k} {v:.1f}" for k, v in phases.items()), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
