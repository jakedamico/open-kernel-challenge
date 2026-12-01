"""Rung 1: the judge's own correctness checks, run on the GPU at hand.

Runs INSIDE the pinned image (the CLI wraps it: `python -m harness gate <problem> <kernel>`), on
whatever GPU is there: the RTX 5070 for correctness, an H200 for the real thing. It loads
problems/<p>/reference.py (the judge's copy, from the API) with checks.py and nvfp4.py beside it,
generates the weights and each case's inputs the way the judge describes, calls prepare() once
(untimed) and kernel_fn per case, and runs check_implementation on the collected output.

Then the CUDA-graph test on a sample of cases, which is what the judge's timing does: capture
kernel_fn in a graph on static buffers, replay it and check; copy FRESH inputs (a new seed) into
the same buffers, replay again and check against the new inputs' reference. That catches host
syncs and input-dependent allocation (capture fails), and caching keyed on the inputs (the fresh
replay fails), before a check run is spent on them.

The judge "runs them with steps of its own (the weights, routing fields, fresh inputs)", so a
pass here is necessary, not sufficient; its seeds are not ours.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
BOOKKEEPING = {"load", "weight", "repeats", "seed"}


HOPPER_ONLY = {"muse_attention_decode", "muse_decode_layer", "muse_prefill_layer"}  # baselines built on FA3


def is_hopper() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] == 9


def shim_fa3():
    """On a GPU without FA3 kernels (the RTX 5070, sm_120), sgl_kernel's FA3 host helper aborts
    the whole process: "CUDA error (hopper/flash_api.cpp:650): no kernel image is available"
    (docker/smoke.py, Oct 29 2026). The references call get_scheduler_metadata when they
    generate full-attention decode inputs, so here it returns None instead, which is what the
    field is on every other case and what kernels that don't use FA3 ignore. The judge's own
    field, on its H200, is real."""
    if is_hopper() or not torch.cuda.is_available():
        return
    try:
        import sgl_kernel.flash_attn as fa
    except ImportError:
        return
    fa.get_scheduler_metadata = lambda *args, **kwargs: None


def load_problem(problem: str):
    pdir = ROOT / "problems" / problem
    if not pdir.exists():
        raise SystemExit(f"no problems/{problem}: run `python -m harness init {problem}`")
    shim_fa3()
    sys.path.insert(0, str(pdir))
    for m in ("checks", "nvfp4", "reference"):
        sys.modules.pop(m, None)
    ref = importlib.import_module("reference")
    spec = json.loads((pdir / "spec.json").read_text(encoding="utf-8"))
    return ref, spec


def load_kernel(path):
    path = Path(path)
    spec = importlib.util.spec_from_file_location("submission", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))  # a kernel may import a sibling helper during development
    spec.loader.exec_module(mod)
    return mod


def case_kwargs(case: dict) -> dict:
    return {k: v for k, v in case.items() if k not in BOOKKEEPING}


def clone_tree(x):
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, dict):
        return {k: clone_tree(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(clone_tree(v) for v in x)
    return x


def copy_into(dst, src, path="data"):
    """Copy src's tensors into dst's buffers in place (same shapes), so a captured graph sees new inputs."""
    if isinstance(dst, torch.Tensor):
        if dst.shape != src.shape:
            raise ValueError(f"{path}: shape {tuple(src.shape)} vs captured {tuple(dst.shape)}")
        dst.copy_(src)
    elif isinstance(dst, dict):
        for k in dst:
            copy_into(dst[k], src[k], f"{path}.{k}")
    elif isinstance(dst, (list, tuple)):
        for i, (d, s) in enumerate(zip(dst, src)):
            copy_into(d, s, f"{path}[{i}]")
    elif dst != src:
        raise ValueError(f"{path}: {src!r} vs captured {dst!r}")


def make_weights(ref, spec, cases, device, seed):
    if not spec.get("has_weights"):
        return None
    weights = ref.generate_weights(ref.WEIGHTS_SEED, device=device)
    if hasattr(ref, "weights_fields"):  # the decode and prefill layers: a router seed per run
        fields = ref.weights_fields(weights, cases, seed) or {}
        if fields.get("router_seed") is not None:
            weights = ref.generate_weights(ref.WEIGHTS_SEED, device=device, router_seed=fields["router_seed"])
    return weights


def make_input(ref, case, seed, device, weights):
    kw = dict(case_kwargs(case))
    if hasattr(ref, "case_fields") and weights is not None:
        kw.update(ref.case_fields({**kw, "seed": seed, "device": device}, weights))
    return ref.generate_input(**kw, seed=seed, device=device)


def call_kernel(kernel, data, state, has_weights):
    return kernel.kernel_fn(data, state) if has_weights else kernel.kernel_fn(data)


def check(ref, data, output, weights):
    raw = ref.collect(data, output) if hasattr(ref, "collect") else output
    fn = ref.check_implementation
    if len(inspect.signature(fn).parameters) >= 3:
        return fn(data, raw, weights)
    return fn(data, raw)


def short_tb(e: BaseException) -> str:
    lines = traceback.format_exception(type(e), e, e.__traceback__)
    return "".join(lines[-6:]).strip()[-1500:]


def graph_test(ref, kernel, weights, state, case, seed, device, has_weights) -> list[dict]:
    kw = case_kwargs(case)
    static = make_input(ref, case, seed, device, weights)
    pristine = clone_tree(static)
    scratch = clone_tree(static)
    for _ in range(2):  # warm-up on a scratch copy: autotuning and lazy init happen here, as before the judge's capture
        call_kernel(kernel, scratch, state, has_weights)
    torch.cuda.synchronize()
    del scratch
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            out = call_kernel(kernel, static, state, has_weights)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    results = []
    for label, src in (("replay", pristine), ("fresh", make_input(ref, case, seed + 7919, device, weights))):
        copy_into(static, src)
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        ok, msg = check(ref, static, out, weights)
        results.append({"phase": label, "ok": bool(ok), "msg": str(msg)})
        if not ok:
            break
    del g
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description="rung 1: the judge's correctness checks on the local GPU")
    ap.add_argument("problem")
    ap.add_argument("kernel")
    ap.add_argument("--cases", default="tests", choices=["tests", "scored", "all"])
    ap.add_argument("--graph", default="sample", choices=["none", "sample", "all"],
                    help="the CUDA-graph replay test: on a sample of cases (default), all, or none")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1000, help="base seed for the test cases (scored cases carry their own)")
    ap.add_argument("--seed-offset", type=int, default=0, help="added to every seed: fresh inputs for the same cases")
    ap.add_argument("--max-ctx", type=int, default=0, help="skip cases with ctx above this (0 = none skipped)")
    ap.add_argument("--only", type=int, default=0, help="run only the first N selected cases")
    ap.add_argument("--json", default="", help="write the full result here")
    a = ap.parse_args(argv)

    t_start = time.time()
    ref, spec = load_problem(a.problem)
    kernel = load_kernel(a.kernel)
    has_weights = bool(spec.get("has_weights"))
    device = a.device
    selected = []
    if a.cases in ("tests", "all"):
        selected += [("test", i, c, a.seed + i + a.seed_offset) for i, c in enumerate(spec["tests"])]
    if a.cases in ("scored", "all"):
        selected += [("scored", i, c, int(c.get("seed", a.seed + 500 + i)) + a.seed_offset) for i, c in enumerate(spec["benchmarks"])]
    if a.max_ctx:
        selected = [s for s in selected if int(s[2].get("ctx", 0)) <= a.max_ctx]
    if a.only:
        selected = selected[: a.only]

    result = {"problem": a.problem, "kernel": str(a.kernel), "device": device, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") and torch.cuda.is_available() else None,
              "cases": [], "graph": [], "ok": True}
    print(f"gate {a.problem} {a.kernel} on {result['gpu'] or device}: {len(selected)} cases, graph={a.graph}", flush=True)

    weights = state = None
    try:
        weights = make_weights(ref, spec, [s[2] for s in selected], device, a.seed + a.seed_offset)
        if has_weights:
            t0 = time.time()
            state = kernel.prepare(clone_tree(weights)) if hasattr(kernel, "prepare") else clone_tree(weights)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            result["prepare_s"] = round(time.time() - t0, 2)
            print(f"prepare: {result['prepare_s']} s (limit 300)", flush=True)
    except Exception as e:
        result["ok"] = False
        result["error"] = "prepare: " + short_tb(e)
        print(result["error"])
        if a.json:
            Path(a.json).write_text(json.dumps(result, indent=1), encoding="utf-8")
        return 1

    for kind, i, case, seed in selected:
        label = f"{kind}[{i}] " + ", ".join(f"{k} {v}" for k, v in case_kwargs(case).items())
        entry = {"kind": kind, "index": i, "case": case, "seed": seed}
        t0 = time.time()
        try:
            data = make_input(ref, case, seed, device, weights)
            out = call_kernel(kernel, data, state, has_weights)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            ok, msg = check(ref, data, out, weights)
            entry.update(ok=bool(ok), msg=str(msg))
            del data, out
        except Exception as e:
            entry.update(ok=False, msg="exception: " + short_tb(e))
        entry["s"] = round(time.time() - t0, 2)
        result["ok"] &= entry["ok"]
        result["cases"].append(entry)
        print(f"  {'ok  ' if entry['ok'] else 'FAIL'} {entry['s']:6.1f}s {label}: {entry['msg'][:300]}", flush=True)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    if a.graph != "none" and device.startswith("cuda") and selected:
        if a.graph == "all":
            sample = selected
        else:  # the first test, and the first scored case of each layer kind when there are scored cases
            sample, seen = [selected[0]], set()
            for s in selected:
                key = (s[0], s[2].get("layer"))
                if s[0] == "scored" and key not in seen:
                    seen.add(key)
                    sample.append(s)
            sample = sample[:3]
        for kind, i, case, seed in sample:
            label = f"{kind}[{i}] " + ", ".join(f"{k} {v}" for k, v in case_kwargs(case).items())
            try:
                phases = graph_test(ref, kernel, weights, state, case, seed, device, has_weights)
            except Exception as e:
                phases = [{"phase": "capture", "ok": False, "msg": "exception: " + short_tb(e)}]
            ok = all(p["ok"] for p in phases)
            result["ok"] &= ok
            result["graph"].append({"kind": kind, "index": i, "case": case, "ok": ok, "phases": phases})
            print(f"  graph {'ok  ' if ok else 'FAIL'} {label}: " + "; ".join(f"{p['phase']} {'ok' if p['ok'] else 'FAIL'} {p['msg'][:200]}" for p in phases), flush=True)
            torch.cuda.empty_cache()

    result["s"] = round(time.time() - t_start, 1)
    passed = sum(1 for c in result["cases"] if c["ok"])
    print(f"{'PASS' if result['ok'] else 'FAIL'}: {passed}/{len(result['cases'])} cases, graph {sum(1 for g in result['graph'] if g['ok'])}/{len(result['graph'])}, {result['s']} s")
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
