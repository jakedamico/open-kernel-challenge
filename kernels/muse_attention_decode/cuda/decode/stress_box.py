"""Stress the CUDA full-context decode kernel for intermittent failures: for each case and seed, generate the
judge's inputs once, run the kernel once as the reference run (it passes the judge's check elsewhere), then
repeat the call many times and compare every output with the first (relative L2 above 1e-3, a NaN/Inf, a
shape change, a CUDA error, or a dirty workspace after the call counts as a failure). The new-token rows the
kernel writes are the same bytes every call, so the inputs need no reset between calls.

    python kernels/muse_attention_decode/cuda/decode/stress_box.py --iters 300 --big-iters 40
"""
from __future__ import annotations

import argparse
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
from check_box import CASES, load_ref, case_name  # noqa: E402

try:
    from harness.gate import shim_fa3
    shim_fa3()
except Exception:  # noqa: BLE001
    pass

SMALL = [0, 1, 2, 7, 8]
BIG = [3, 4, 5, 6]


def stress(ref, c: dict, seed: int, iters: int) -> tuple[int, str]:
    data = ref.generate_input(seed=seed, **c)
    if not cuda_decode.supported(data):
        return 0, "unsupported"
    ws_o, ws_l, cnt = cuda_decode._workspace(data["qkv"].device)
    first = cuda_decode.run(data).float().clone()
    torch.cuda.synchronize()
    raw = ref.collect(data, first.to(torch.bfloat16))
    ok, msg = ref.check_implementation(data, raw)
    if not ok:
        return 1, f"first run fails the judge's check: {msg}"
    bad = 0
    worst = 0.0
    detail = ""
    for i in range(iters):
        try:
            out = cuda_decode.run(data)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            return bad + 1, f"iteration {i}: {type(e).__name__}: {str(e)[:200]}"
        o = out.float()
        if not torch.isfinite(o).all():
            bad += 1
            detail = f"iteration {i}: NaN/Inf"
            continue
        rel = float((o - first).norm() / first.norm().clamp(min=1e-12))
        worst = max(worst, rel)
        dirty = not (bool((ws_o == 0).all()) and bool((ws_l == 0).all()) and bool((cnt == 0).all()))
        if rel > 1e-3 or dirty:
            bad += 1
            detail = f"iteration {i}: rel L2 {rel:.2e}{' dirty workspace' if dirty else ''}"
    return bad, f"{iters} iterations, worst rel L2 vs first {worst:.1e}" + (f"; {detail}" if detail else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--big-iters", type=int, default=40)
    ap.add_argument("--seeds", type=int, nargs="*", default=[1003, 11, 22, 601])
    args = ap.parse_args()
    ref = load_ref()
    cuda_decode.build()
    print(f"stress on {torch.cuda.get_device_name(0)}")
    total_bad = 0
    t0 = time.time()
    for idx in SMALL + BIG:
        iters = args.iters if idx in SMALL else args.big_iters
        for seed in args.seeds:
            bad, msg = stress(ref, CASES[idx], seed, iters)
            total_bad += bad
            print(f"[{idx}] {case_name(CASES[idx])} seed {seed}: {'ok' if not bad else f'{bad} FAILURES'}; {msg}", flush=True)
    print(f"{'ALL OK' if not total_bad else f'{total_bad} FAILURES'} in {time.time() - t0:.0f} s")
    return 1 if total_bad else 0


if __name__ == "__main__":
    sys.exit(main())
