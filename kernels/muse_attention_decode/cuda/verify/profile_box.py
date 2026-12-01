"""Launch the CUDA verify kernel a few times on one scored full verify shape, eagerly, for a profiler run
(ncu filters on the kernel name). No checking, no graphs. Inside the judge image on the box:

    ncu --kernel-name regex:verify_kernel --launch-skip 1 --launch-count 1 --section SpeedOfLight \
        --section MemoryWorkloadAnalysis --section SchedulerStats --section WarpStateStats --section Occupancy \
        python kernels/muse_attention_decode/cuda/verify/profile_box.py --shape b32 --launches 3

Timing-class: hold the box's GPU lock (ncu_box.sh does).
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "problems" / "muse_attention_decode"))
import cuda_verify  # noqa: E402

SHAPES = {
    "b1": dict(batch=1, ctx=80000, heads="tp8", layer="full", q_len=8, page=1, dist="coherent", seed=608),
    "b16": dict(batch=16, ctx=80000, heads="tp8", layer="full", q_len=8, page=1, spread="agentic", dist="coherent", seed=610),
    "b32": dict(batch=32, ctx=80000, heads="tp8", layer="full", q_len=8, page=1, spread="agentic", dist="coherent", seed=612),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="b32", choices=sorted(SHAPES))
    ap.add_argument("--launches", type=int, default=3)
    ap.add_argument("--stages", type=int, default=None)
    ap.add_argument("--mode", type=int, default=None)
    ap.add_argument("--target", type=int, default=None)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("okc_reference", str(ROOT / "problems" / "muse_attention_decode" / "reference.py"))
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    cuda_verify.build()
    data = ref.generate_input(**SHAPES[args.shape])
    print(f"{args.shape}: {cuda_verify.describe(data)}", flush=True)
    for _ in range(args.launches):
        cuda_verify.run(data, stages=args.stages, mode=args.mode, target=args.target)
    torch.cuda.synchronize()
    print("done", flush=True)


if __name__ == "__main__":
    main()
