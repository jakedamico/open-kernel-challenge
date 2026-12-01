"""Two builds of the decode module in one process (the box worker's situation when a kernel file changes): build
A from the source, run the b4 ctx3000 test at 3 stages (needs the dynamic shared-memory attribute: 50.9 KB), then
build B from the same source plus a comment (a new module with kernels of the same names), run it at 2 stages
(34.5 KB, no attribute needed) and at 3 stages. The host launcher checks cudaFuncSetAttribute and the launch, so
a failure prints its CUDA error.

    python kernels/muse_attention_decode/cuda/decode/repro2_box.py
"""
from __future__ import annotations

import hashlib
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


def build(tag: str):
    from torch.utils.cpp_extension import load_inline
    src = cuda_decode.SRC + f"\n// build {tag}\n"
    major, minor = torch.cuda.get_device_capability()
    name = "okc_decode_repro_" + hashlib.sha1((src + f"{major}.{minor}").encode("utf-8")).hexdigest()[:12]
    return load_inline(name=name, cpp_sources=cuda_decode.CPP_DECL, cuda_sources=src,
                       functions=["decode_launch", "decode_smem_bytes"], extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"])


def run(mod, data, stages: int):
    cfg = data["config"]
    B, HQ, HKV = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"].view(B, -1)
    ws_o, ws_l, counters = cuda_decode._workspace(qkv.device)
    out = torch.empty((B, HQ * 64), dtype=torch.bfloat16, device=qkv.device)
    mod.decode_launch(qkv, data["cache_loc"].view(-1), data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"],
                      data["k_scale"], data["v_scale"], ws_o, ws_l, counters, out, B, HKV, HQ, cfg["page_size"], 1,
                      2 * torch.cuda.get_device_properties(0).multi_processor_count, 0, 384, 8 if B * (HKV // 2) < 8 else 1,
                      float(cfg["qk_scale_factor"]) * float(cfg["sm_scale"]) * cuda_decode.LOG2E, cuda_decode.RMS_EPS, stages, 0, 0)
    torch.cuda.synchronize()
    return out.view(B, 1, HQ * 64)


def main() -> int:
    ref = load_ref()
    data = ref.generate_input(seed=1003, batch=4, ctx=3000, heads="tp8", layer="full")
    print(torch.cuda.get_device_name(0), flush=True)
    steps = [("A", 3), ("A", 2), ("B", 2), ("B", 3), ("B", 4), ("A", 4), ("C", 3)]
    mods = {}
    for tag, st in steps:
        if tag not in mods:
            mods[tag] = build(tag)
            print(f"built module {tag}", flush=True)
        try:
            out = run(mods[tag], data, st)
            ok, msg = ref.check_implementation(data, ref.collect(data, out))
            print(f"  module {tag} stages {st}: {'ok' if ok else 'FAIL'} {msg[:80]}", flush=True)
        except Exception:  # noqa: BLE001
            print(f"  module {tag} stages {st}: EXCEPTION", flush=True)
            traceback.print_exc()
            return 1
    print("no failure")
    return 0


if __name__ == "__main__":
    sys.exit(main())
