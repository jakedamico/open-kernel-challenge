"""Build v068: the Triton shell plus the split-KV CUDA sliding VERIFY step (cuda/batch1/sliding_verify_split.cu), compiled
at import with torch's load_inline, dispatching sliding verify shapes (q_len 8, window > 0, head_dim 64, 8 query heads per
KV head, page 1 or 64). Partial workspace, tickets and the RoPE tables are module-level tensors.

    python tools/embed_vsplit.py kernels/muse_attention_decode/v030_verifymerge.py \
        kernels/muse_attention_decode/cuda/batch1/sliding_verify_split.cu -o kernels/muse_attention_decode/v068_cuda_vsplit.py
"""
import argparse
from pathlib import Path

DISPATCH_MARK = "    # fall through to the Triton path below for every other shape. ----\n"

MODULE_BLOCK = '''
# ---- our own sm_90a split-KV sliding verify step (kernels/muse_attention_decode/cuda/batch1/sliding_verify_split.cu) ----
CUDA_VSPLIT = 1           # 0 keeps every sliding verify shape on the Triton path
CUDA_VSPLIT_TILES_SMALL = 2   # 64-key tiles per CTA below 16 (request, KV head) groups: 17 CTAs per group on b1
CUDA_VSPLIT_TILES_BIG = 4     # from 16 groups: 9 CTAs per group (b16: 288 CTAs, b32: 576)
_VS_SRC = r"""
__CUDA_SOURCE__
"""
_VS_DECL = "void sliding_verify_split(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor rope_tab, torch::Tensor ws_o, torch::Tensor ws_ml, torch::Tensor cnt, torch::Tensor out, int64_t HKV, int64_t page, int64_t window, int64_t rope, double qk_scale_sm_log2e, double eps, int64_t ntiles);"
_VS_MOD = None
_VS_GROUPS = 128          # (request, KV head) groups the partial workspace covers
_VS_NSPLIT_MAX = 17       # ceil((2048 + 7) / 128) at 2 tiles per CTA
_VS_WS_O = _VS_WS_ML = _VS_CNT = None
_VS_ROPE = {}


def _vs_build():
    """Compiles once at import (untimed) for the device present; allocates the partial workspace and tickets."""
    global _VS_MOD, _VS_WS_O, _VS_WS_ML, _VS_CNT
    if _VS_MOD is not None or not torch.cuda.is_available():
        return _VS_MOD
    from torch.utils.cpp_extension import load_inline
    _VS_MOD = load_inline(name="okc_batch1_vsplit", cpp_sources=_VS_DECL, cuda_sources=_VS_SRC,
                          functions=["sliding_verify_split"], extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"], verbose=False)
    _VS_WS_O = torch.zeros(_VS_GROUPS * _VS_NSPLIT_MAX * 64 * 64, dtype=torch.float32, device="cuda")
    _VS_WS_ML = torch.zeros(_VS_GROUPS * _VS_NSPLIT_MAX * 128, dtype=torch.float32, device="cuda")
    _VS_CNT = torch.zeros(_VS_GROUPS, dtype=torch.int32, device="cuda")
    return _VS_MOD


def _vs_rope_tab(theta: float, device):
    """The lo/hi cos-sin tables for interleaved RoPE: pos = hi * 4096 + lo; layout cos_lo[4096][32], sin_lo, cos_hi[256][32], sin_hi."""
    key = (float(theta), str(device))
    t = _VS_ROPE.get(key)
    if t is None:
        inv_freq = 1.0 / (float(theta) ** (torch.arange(0, 64, 2, device=device).double() / 64))
        lo = torch.arange(4096, device=device, dtype=torch.float64)[:, None] * inv_freq[None, :]
        hi = (torch.arange(256, device=device, dtype=torch.float64) * 4096)[:, None] * inv_freq[None, :]
        t = torch.cat([lo.cos().reshape(-1), lo.sin().reshape(-1), hi.cos().reshape(-1), hi.sin().reshape(-1)]).float().contiguous()
        _VS_ROPE[key] = t
    return t


def _vs_ok(cfg) -> bool:
    return bool(CUDA_VSPLIT) and _VS_MOD is not None and cfg["q_len"] == 8 and cfg["window"] > 0 \\
        and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["page_size"] in (1, 64) \\
        and cfg["batch"] * cfg["num_kv_heads"] <= _VS_GROUPS


def _vs_step(data):
    cfg = data["config"]
    B, HKV = cfg["batch"], cfg["num_kv_heads"]
    qkv = data["qkv"].view(B * 8, -1)
    out = torch.empty((B, 8, cfg["num_q_heads"] * 64), dtype=torch.bfloat16, device=qkv.device)
    rope = 1 if cfg["rope_theta"] else 0
    rope_tab = _vs_rope_tab(cfg["rope_theta"], qkv.device) if rope else _VS_WS_ML
    ntiles = int(CUDA_VSPLIT_TILES_SMALL) if B * HKV < 16 else int(CUDA_VSPLIT_TILES_BIG)
    _VS_MOD.sliding_verify_split(qkv, data["cache_loc"].view(B * 8), data["k_cache"], data["v_cache"], data["page_table"],
                                 data["seq_lens"], data["k_scale"], data["v_scale"], rope_tab, _VS_WS_O, _VS_WS_ML, _VS_CNT,
                                 out.view(B * 8, -1), HKV, cfg["page_size"], cfg["window"], rope,
                                 float(cfg["sm_scale"]) * float(cfg["qk_scale_factor"]) * LOG2E, RMS_EPS, ntiles)
    return out


_vs_build()
'''

DISPATCH_CODE = "    if _vs_ok(cfg):\n        return _vs_step(data)\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shell")
    ap.add_argument("cuda")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--title", default="v068: the v030 shell with our sm_90a split-KV sliding VERIFY step (cuda/batch1/sliding_verify_split.cu): one CTA per request, KV head and 128- or 256-key chunk, 4 warps x 16 rows, plain partials, a last-arriving merge, one launch")
    a = ap.parse_args()
    shell = Path(a.shell).read_text(encoding="utf-8")
    src = Path(a.cuda).read_text(encoding="utf-8")
    assert '"""' not in src, "the CUDA source must not contain triple quotes"
    assert shell.count(DISPATCH_MARK) == 1, "the shell's dispatch mark is missing"
    out = shell.replace(DISPATCH_MARK, DISPATCH_MARK + DISPATCH_CODE)
    i = out.index("\ndef kernel_fn(data):")
    out = out[:i] + "\n" + MODULE_BLOCK.replace("__CUDA_SOURCE__", src.rstrip("\n")) + out[i:]
    first = out.index('"""') + 3
    out = out[:first] + a.title + "\n\n" + out[first:]
    Path(a.out).write_text(out, encoding="utf-8", newline="\n")
    print(f"wrote {a.out}: {len(out.splitlines())} lines, CUDA source {len(src.splitlines())} lines")


if __name__ == "__main__":
    main()
