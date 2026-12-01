"""Build an integration variant: the Triton shell plus an embedded CUDA source, compiled at import with
torch's load_inline, and a dispatch block at the shell's marked dispatch point that sends the sliding decode
shapes (q_len 1, window > 0, head_dim 64, 8 query heads per KV head, page 1 or 64) to the CUDA step.

    python tools/embed_cuda.py kernels/muse_attention_decode/v030_verifymerge.py \
        kernels/muse_attention_decode/cuda/batch1/sliding_decode.cu -o kernels/muse_attention_decode/v060_cuda_sliding.py
"""
import argparse
from pathlib import Path

DISPATCH_MARK = "    # fall through to the Triton path below for every other shape. ----\n"

MODULE_BLOCK = '''
# ---- our own sm_90a code for the sliding decode step (kernels/muse_attention_decode/cuda/batch1/sliding_decode.cu) ----
CUDA_SLIDING = 1    # 0 keeps every sliding decode shape on the Triton path
CUDA_SLIDING_VERIFY = 1   # 0 keeps the sliding verify shapes (q_len 8) on the Triton path
CUDA_WARPS_BIG = 4    # warps per CTA when 16 or more CTAs run (b16, b32)
CUDA_WARPS_SMALL = 8  # warps per CTA for few CTAs (b1): more bytes in flight per SM
CUDA_STAGES = 4       # cp.async ring depth per warp (falls back to 2 where the shared memory does not fit)
_CUDA_SMEM_OPTIN = None
_CUDA_SRC = r"""
__CUDA_SOURCE__
"""
_CUDA_DECL = "void sliding_decode(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out, int64_t HKV, int64_t page, int64_t window, double qk_scale_sm_log2e, double rope_theta, double eps, int64_t nwarps, int64_t stages);" \
    "void sliding_verify(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out, int64_t HKV, int64_t page, int64_t window, double qk_scale_sm_log2e, double rope_theta, double eps, int64_t stages);"
_CUDA_MOD = None


def _cuda_build():
    """Compiles once at import (untimed) for the device present: sm_90a on the judge, the local arch elsewhere."""
    global _CUDA_MOD
    if _CUDA_MOD is not None or not torch.cuda.is_available():
        return _CUDA_MOD
    from torch.utils.cpp_extension import load_inline
    # torch picks the gencode from the device present (sm_90 on the judge, the local arch elsewhere); the
    # kernel uses mma.sync, ldmatrix and cvt only, so plain sm_90 is enough and no environment is touched.
    _CUDA_MOD = load_inline(name="okc_batch1_sliding", cpp_sources=_CUDA_DECL, cuda_sources=_CUDA_SRC,
                            functions=["sliding_decode", "sliding_verify"], extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"], verbose=False)
    global _CUDA_SMEM_OPTIN
    _CUDA_SMEM_OPTIN = torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin
    return _CUDA_MOD


def _cuda_plan(groups: int):
    """(warps, stages): ring bytes = warps * stages * 2 * 2560 plus the partials (about 2.3 KB per warp)."""
    warps = int(CUDA_WARPS_SMALL if groups < 16 else CUDA_WARPS_BIG)
    stages = int(CUDA_STAGES)
    if warps * stages * 2 * 2560 + warps * 2400 + 256 > (_CUDA_SMEM_OPTIN or 0):
        stages = 2
    return warps, stages


def _cuda_sliding_ok(cfg) -> bool:
    return bool(CUDA_SLIDING) and _CUDA_MOD is not None and cfg["q_len"] == 1 and cfg["window"] > 0 \
        and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["page_size"] in (1, 64)


def _cuda_verify_ok(cfg) -> bool:
    return bool(CUDA_SLIDING_VERIFY) and _CUDA_MOD is not None and cfg["q_len"] == 8 and cfg["window"] > 0 \\
        and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["page_size"] in (1, 64)


def _cuda_sliding_verify_step(data):
    cfg = data["config"]
    B, HKV = cfg["batch"], cfg["num_kv_heads"]
    qkv = data["qkv"].view(B * 8, -1)
    out = torch.empty((B, 8, cfg["num_q_heads"] * 64), dtype=torch.bfloat16, device=qkv.device)
    stages = int(CUDA_STAGES) if (int(CUDA_STAGES) * 2 * 5120 + 38400 <= (_CUDA_SMEM_OPTIN or 0)) else 2
    _CUDA_MOD.sliding_verify(qkv, data["cache_loc"].view(B * 8), data["k_cache"], data["v_cache"], data["page_table"],
                             data["seq_lens"], data["k_scale"], data["v_scale"], out.view(B * 8, -1), HKV, cfg["page_size"],
                             cfg["window"], float(cfg["sm_scale"]) * float(cfg["qk_scale_factor"]) * LOG2E,
                             float(cfg["rope_theta"]), RMS_EPS, stages)
    return out


def _cuda_sliding_step(data):
    cfg = data["config"]
    B, HKV = cfg["batch"], cfg["num_kv_heads"]
    qkv = data["qkv"].view(B, -1)
    out = torch.empty((B, 1, cfg["num_q_heads"] * 64), dtype=torch.bfloat16, device=qkv.device)
    _CUDA_MOD.sliding_decode(qkv, data["cache_loc"].view(B), data["k_cache"], data["v_cache"], data["page_table"],
                             data["seq_lens"], data["k_scale"], data["v_scale"], out.view(B, -1), HKV, cfg["page_size"],
                             cfg["window"], float(cfg["sm_scale"]) * float(cfg["qk_scale_factor"]) * LOG2E,
                             float(cfg["rope_theta"]), RMS_EPS, *_cuda_plan(B * HKV))
    return out


_cuda_build()
'''

DISPATCH_CODE = ("    if _cuda_sliding_ok(cfg):\n        return _cuda_sliding_step(data)\n"
                 "    if _cuda_verify_ok(cfg):\n        return _cuda_sliding_verify_step(data)\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shell")
    ap.add_argument("cuda")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--title", default="v060: the v030 shell with our sm_90a sliding steps (cuda/batch1/sliding_decode.cu): decode (q_len 1) and verify (q_len 8) on sliding layers")
    a = ap.parse_args()
    shell = Path(a.shell).read_text(encoding="utf-8")
    src = Path(a.cuda).read_text(encoding="utf-8")
    assert '"""' not in src, "the CUDA source must not contain triple quotes"
    assert shell.count(DISPATCH_MARK) == 1, "the shell's dispatch mark is missing"
    out = shell.replace(DISPATCH_MARK, DISPATCH_MARK + DISPATCH_CODE)
    # the module block goes right before kernel_fn
    i = out.index("\ndef kernel_fn(data):")
    out = out[:i] + "\n" + MODULE_BLOCK.replace("__CUDA_SOURCE__", src.rstrip("\n")) + out[i:]
    # title line
    first = out.index('"""') + 3
    out = out[:first] + a.title + "\n\n" + out[first:]
    Path(a.out).write_text(out, encoding="utf-8", newline="\n")
    print(f"wrote {a.out}: {len(out.splitlines())} lines, CUDA source {len(src.splitlines())} lines")


if __name__ == "__main__":
    main()
