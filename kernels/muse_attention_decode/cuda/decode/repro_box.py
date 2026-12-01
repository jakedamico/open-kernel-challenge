"""Reproduce the first-launch failure of a stage count in a process that already launched another stage count:
one process, the b4 ctx3000 full-decode test (the judge's seed 1003), stages 2 then 3 then 4 then 3 again, a few
calls each, every call checked against the judge's reference and synchronized, the full exception printed.

    python kernels/muse_attention_decode/cuda/decode/repro_box.py [--order 2,3,4,3] [--calls 3]
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import traceback

import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "problems" / "muse_attention_decode"))
sys.path.insert(0, str(ROOT))
import cuda_decode  # noqa: E402
from check_box import load_ref  # noqa: E402

try:
    from harness.gate import shim_fa3
    shim_fa3()
except Exception:  # noqa: BLE001
    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default="2,3,4,3,2,3")
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--case", default="b4")
    args = ap.parse_args()
    ref = load_ref()
    cuda_decode.build()
    cases = {"b4": dict(batch=4, ctx=3000, heads="tp8", layer="full"),
             "b8": dict(batch=8, ctx=8192, heads="dp", layer="full", spread="mixed"),
             "b16": dict(batch=16, ctx=80000, heads="tp8", layer="full", page=1, spread="agentic", dist="coherent")}
    data = ref.generate_input(seed=1003, **cases[args.case])
    k0, v0 = data["k_cache"].clone(), data["v_cache"].clone()
    print(f"{torch.cuda.get_device_name(0)}: case {args.case}, order {args.order}, {args.calls} calls each", flush=True)
    for st in [int(x) for x in args.order.split(",")]:
        pl = cuda_decode.plan(data)
        pl["stages"] = st
        for i in range(args.calls):
            try:
                data["k_cache"].copy_(k0)
                data["v_cache"].copy_(v0)
                out = cuda_decode.run(data, pl)
                torch.cuda.synchronize()
                ok, msg = ref.check_implementation(data, ref.collect(data, out))
                print(f"  stages {st} call {i}: {'ok' if ok else 'FAIL'} {msg[:90]}", flush=True)
            except Exception:  # noqa: BLE001
                print(f"  stages {st} call {i}: EXCEPTION", flush=True)
                traceback.print_exc()
                return 1
    print("no failure")
    return 0


if __name__ == "__main__":
    sys.exit(main())
