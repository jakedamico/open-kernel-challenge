"""Per-CTA timeline of the decode kernel on a scored shape: each CTA's start and end (globaltimer) over a few
graph replays after a cold L2, printed as the ramp (first start to last start), the tail (first end to last end)
and the per-CTA busy spread, to see how much of the kernel's elapsed time the SMs sit idle.

    python kernels/muse_attention_decode/cuda/decode/timeline_box.py --case 6 --reps 5
"""
from __future__ import annotations

import argparse
import pathlib
import sys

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=int, default=6)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    ref = load_ref()
    cuda_decode.build()
    data = ref.generate_input(seed=601 + args.case, **CASES[args.case])
    pl = cuda_decode.plan(data)
    n = pl["nctas"] if pl["mode"] == 1 else pl["nctas"] * (data["config"]["num_kv_heads"] // 2) * data["config"]["batch"]
    cuda_decode.DBG = torch.zeros(2 * n, dtype=torch.int64, device="cuda")
    flush = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    cuda_decode.run(data, pl)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cuda_decode.run(data, pl)
    torch.cuda.synchronize()
    print(f"{case_name(CASES[args.case])}: plan {pl}, {n} CTAs on {torch.cuda.get_device_name(0)}")
    for r in range(args.reps):
        flush.fill_(1)
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        t = cuda_decode.DBG.view(n, 2).cpu()
        start, end = t[:, 0].double(), t[:, 1].double()
        t0 = start.min()
        s, e = (start - t0) / 1e3, (end - t0) / 1e3   # us
        busy = e - s
        q = lambda x, p: float(torch.quantile(x, p))
        print(f"rep {r}: elapsed {float(e.max()):.1f} us | starts: last {float(s.max()):.1f} us (median {q(s, .5):.1f}) | "
              f"ends: first {float(e.min()):.1f}, p10 {q(e, .1):.1f}, median {q(e, .5):.1f}, p90 {q(e, .9):.1f}, last {float(e.max()):.1f} | "
              f"busy: min {float(busy.min()):.1f}, median {q(busy, .5):.1f}, max {float(busy.max()):.1f} | "
              f"SM-idle share {(1 - float(busy.sum()) / (n * float(e.max()))) * 100:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
