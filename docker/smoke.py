"""Smoke test inside the judge image on the local GPU: what runs here and what does not.

    python -m harness run -- python docker/smoke.py

Prints the toolchain versions, the GPU and its compute capability, which of the image's kernel
libraries import, whether each problem's SGLang baseline imports (FA3 is Hopper-only, so the
attention, decode-layer and prefill baselines are expected to fail on an RTX 5070), and whether
the attention reference's FA3 scheduler-metadata helper works.
"""
import importlib
import subprocess
import sys
import traceback

import torch

print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
print("arch list", torch.cuda.get_arch_list())
free, total = torch.cuda.mem_get_info()
print(f"memory free {free / 1e9:.1f} GB of {total / 1e9:.1f} GB")
try:
    print("nvcc", subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1])
except Exception as e:
    print("nvcc: not found", e)

for mod in ("triton", "sgl_kernel", "sglang", "flashinfer", "deep_gemm", "tilelang", "cutlass", "cuda.bindings"):
    try:
        m = importlib.import_module(mod)
        print(f"import {mod}: ok {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"import {mod}: FAIL {type(e).__name__}: {str(e)[:120]}")

# A tiny Triton kernel and a tiny load_inline kernel: the two ways to write a custom kernel.
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _add(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = off < n
        tl.store(y_ptr + off, tl.load(x_ptr + off, mask=m) + 1, mask=m)

    x = torch.arange(1024, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    _add[(4,)](x, y, 1024, BLOCK=256)
    torch.cuda.synchronize()
    print("triton kernel: ok" if bool((y == x + 1).all()) else "triton kernel: WRONG")
except Exception:
    print("triton kernel: FAIL\n" + traceback.format_exc()[-600:])

try:
    from torch.utils.cpp_extension import load_inline
    src = r"""
    #include <torch/extension.h>
    __global__ void add1(const float* x, float* y, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = x[i] + 1.0f; }
    torch::Tensor add_one(torch::Tensor x) { auto y = torch::empty_like(x); int n = x.numel(); add1<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), n); return y; }
    """
    ext = load_inline("okc_smoke", cpp_sources="torch::Tensor add_one(torch::Tensor x);", cuda_sources=src,
                      functions=["add_one"], verbose=False)
    y = ext.add_one(x)
    torch.cuda.synchronize()
    print("load_inline kernel: ok" if bool((y == x + 1).all()) else "load_inline kernel: WRONG")
except Exception:
    print("load_inline kernel: FAIL\n" + traceback.format_exc()[-800:])

sys.path.insert(0, "/work")
import importlib.util


def try_import(label, path):
    try:
        spec = importlib.util.spec_from_file_location(label.replace("/", "_"), path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        print(f"{label}: imports")
        return m
    except Exception as e:
        print(f"{label}: FAIL {type(e).__name__}: {str(e)[:160]}")
        return None


for p in ("muse_bf16_proj", "muse_attention_decode", "muse_moe_w4a16", "muse_decode_layer", "muse_prefill_layer"):
    sys.path.insert(0, f"/work/problems/{p}")
    for name in ("checks", "nvfp4", "reference"):
        sys.modules.pop(name, None)
    try_import(f"{p}/baseline.py", f"/work/problems/{p}/baseline.py")
    try_import(f"{p}/reference.py", f"/work/problems/{p}/reference.py")
    sys.path.pop(0)

# Last on purpose: on a non-Hopper GPU this ABORTS the process ("no kernel image is available for
# execution on the device", hopper/flash_api.cpp) rather than raising; the gate shims it (gate.shim_fa3).
print("FA3 get_scheduler_metadata (aborts the process on a non-Hopper GPU; expected on the 5070):", flush=True)
try:
    from sgl_kernel.flash_attn import get_scheduler_metadata
    md = get_scheduler_metadata(batch_size=2, max_seqlen_q=1, max_seqlen_k=4096, num_heads=16, num_heads_k=2, headdim=64,
                                cache_seqlens=torch.tensor([4000, 4096], dtype=torch.int32, device="cuda"),
                                qkv_dtype=torch.float8_e4m3fn, cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda"),
                                page_size=1, causal=True, num_splits=0)
    print("FA3 get_scheduler_metadata: ok", None if md is None else tuple(md.shape))
except Exception as e:
    print(f"FA3 get_scheduler_metadata: FAIL {type(e).__name__}: {str(e)[:160]}")
