"""Build v064: the Triton shell plus the dual-head split-KV CUDA sliding decode step (cuda/batch1/sliding_pair.cu),
compiled at import with torch's load_inline, dispatching sliding decode shapes (q_len 1, window > 0, head_dim 64,
8 query heads per KV head, an even KV head count, page 1 or 64). Workspace, tickets and the RoPE tables are module-level.

    python tools/embed_pair.py kernels/muse_attention_decode/v030_verifymerge.py \
        kernels/muse_attention_decode/cuda/batch1/sliding_pair.cu -o kernels/muse_attention_decode/v064_cuda_pair.py
"""
import argparse
from pathlib import Path

DISPATCH_MARK = "    # fall through to the Triton path below for every other shape. ----\n"

MODULE_BLOCK = '''
# ---- our own sm_90a dual-head split-KV sliding decode step (kernels/muse_attention_decode/cuda/batch1/sliding_pair.cu) ----
CUDA_SLIDING = 1          # 0 keeps every sliding decode shape on the Triton path
CUDA_WARPS_SMALL = 4      # warps per CTA (32 keys each) below 16 (request, KV head pair) groups: 16 CTAs per group on b1
CUDA_WARPS_BIG = 8        # warps per CTA from 16 groups: 8 CTAs per group (b16: 128 CTAs, b32: 256, one wave at two per SM)
_CUDA_SRC = r"""
__CUDA_SOURCE__
"""
_CUDA_DECL = "void sliding_decode_pair(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor rope_tab, torch::Tensor ws_o, torch::Tensor ws_l, torch::Tensor cnt, torch::Tensor out, int64_t HKV, int64_t page, int64_t window, int64_t rope, double qk_scale_sm_log2e, double eps, int64_t nwarps);"
_CUDA_MOD = None
_CUDA_GROUPS = 1024       # (request, KV head pair) groups the workspace covers
_CUDA_WS_O = _CUDA_WS_L = _CUDA_CNT = None
_CUDA_ROPE = {}
_CUDA_SMEM_OPTIN = 0


def _cuda_build():
    """Compiles once at import (untimed) for the device present; allocates the zeroed workspace and tickets."""
    global _CUDA_MOD, _CUDA_WS_O, _CUDA_WS_L, _CUDA_CNT, _CUDA_SMEM_OPTIN
    if _CUDA_MOD is not None or not torch.cuda.is_available():
        return _CUDA_MOD
    from torch.utils.cpp_extension import load_inline
    _CUDA_MOD = load_inline(name="okc_batch1_pair", cpp_sources=_CUDA_DECL, cuda_sources=_CUDA_SRC,
                            functions=["sliding_decode_pair"], extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"], verbose=False)
    _CUDA_WS_O = torch.zeros(_CUDA_GROUPS * 16 * 64, dtype=torch.float32, device="cuda")
    _CUDA_WS_L = torch.zeros(_CUDA_GROUPS * 16, dtype=torch.float32, device="cuda")
    _CUDA_CNT = torch.zeros(_CUDA_GROUPS, dtype=torch.int32, device="cuda")
    _CUDA_SMEM_OPTIN = torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin
    return _CUDA_MOD


def _cuda_rope_tab(theta: float, device):
    """The lo/hi cos-sin tables for interleaved RoPE: pos = hi * 4096 + lo, angle(pair) = pos * theta^(-2 pair / 64),
    cos(a + b) = cos a cos b - sin a sin b. Layout: cos_lo[4096][32], sin_lo[4096][32], cos_hi[256][32], sin_hi[256][32]."""
    key = (float(theta), str(device))
    t = _CUDA_ROPE.get(key)
    if t is None:
        inv_freq = 1.0 / (float(theta) ** (torch.arange(0, 64, 2, device=device).double() / 64))
        lo = torch.arange(4096, device=device, dtype=torch.float64)[:, None] * inv_freq[None, :]
        hi = (torch.arange(256, device=device, dtype=torch.float64) * 4096)[:, None] * inv_freq[None, :]
        t = torch.cat([lo.cos().reshape(-1), lo.sin().reshape(-1), hi.cos().reshape(-1), hi.sin().reshape(-1)]).float().contiguous()
        _CUDA_ROPE[key] = t
    return t


def _cuda_sliding_ok(cfg) -> bool:
    return bool(CUDA_SLIDING) and _CUDA_MOD is not None and cfg["q_len"] == 1 and cfg["window"] > 0 \\
        and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0 \\
        and cfg["page_size"] in (1, 64) and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= _CUDA_GROUPS


def _cuda_sliding_step(data):
    cfg = data["config"]
    B, HKV = cfg["batch"], cfg["num_kv_heads"]
    qkv = data["qkv"].view(B, -1)
    out = torch.empty((B, 1, cfg["num_q_heads"] * 64), dtype=torch.bfloat16, device=qkv.device)
    rope = 1 if cfg["rope_theta"] else 0
    rope_tab = _cuda_rope_tab(cfg["rope_theta"], qkv.device) if rope else _CUDA_WS_L
    groups = B * (HKV // 2)
    nwarps = int(CUDA_WARPS_SMALL) if groups < 16 else int(CUDA_WARPS_BIG)
    if nwarps * 13312 + 1024 > _CUDA_SMEM_OPTIN:
        nwarps = 4
    _CUDA_MOD.sliding_decode_pair(qkv, data["cache_loc"].view(B), data["k_cache"], data["v_cache"], data["page_table"],
                                  data["seq_lens"], data["k_scale"], data["v_scale"], rope_tab, _CUDA_WS_O, _CUDA_WS_L,
                                  _CUDA_CNT, out.view(B, -1), HKV, cfg["page_size"], cfg["window"], rope,
                                  float(cfg["sm_scale"]) * float(cfg["qk_scale_factor"]) * LOG2E, RMS_EPS, nwarps)
    return out


_cuda_build()
'''

DISPATCH_CODE = "    if _cuda_sliding_ok(cfg):\n        return _cuda_sliding_step(data)\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shell")
    ap.add_argument("cuda")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--title", default="v064: the v030 shell with our sm_90a dual-head split-KV sliding decode step (cuda/batch1/sliding_pair.cu): one CTA per request, KV head pair and split, the block-diagonal 16-row tile, whole 128-byte cache rows, one launch")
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
