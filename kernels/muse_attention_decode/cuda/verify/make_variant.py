"""Make an integration variant: the Triton shell (the lead's v030_verifymerge.py or a later shell with the
same marked dispatch point) plus the CUDA verify module embedded as a string, built at import on sm_90
devices only, and a dispatch rule that sends full-attention q_len-8 steps with batch >= CUDA_VERIFY_MIN_BATCH to
it. Everything else stays on the shell's Triton path, and so does everything on a non-Hopper device (the 5070
runs the shell unchanged, so the local gate still means something).

    python kernels/muse_attention_decode/cuda/verify/make_variant.py \
        kernels/muse_attention_decode/v030_verifymerge.py kernels/muse_attention_decode/v040_cudaverify.py "v040: ..."

The shell is read, never written. The output is a single file, as the judge requires.
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
MARK = "    # ---- Dispatch point for CUDA variants (PLAN.md)."
END_MARK = "    # fall through to the Triton path below for every other shape. ----\n"

BLOCK = '''
# ======================================================================================================
# CUDA verify (kernels/muse_attention_decode/cuda/verify/verify_kernel.cu, embedded; see its NOTES.md).
# Built with load_inline at import on sm_90 devices; a build failure leaves the Triton path serving everything.
CUDA_VERIFY = 1               # 0 disables the CUDA path
CUDA_VERIFY_MIN_BATCH = 2     # batch-1 full verify stays on Triton (the CUDA merge there is a 251-way single copy)
CUDA_VERIFY_SLIDING = 0       # 1: sliding-window q_len-8 steps (RoPE, the window's lower limit) go to the CUDA kernel too
CUDA_VERIFY_SLIDING_MIN_BATCH = 2
CUDA_VERIFY_STAGES = 4        # ring depth: 3 or 4
CUDA_VERIFY_MODE = 0          # 0: per-request splits; 1: flat equal key shares across the batch
CUDA_VERIFY_TARGET = 0        # CTAs to aim for; 0 = 2 per SM
CUDA_VERIFY_WS_ROWS = 1 << 14 # workspace rows of 64 fp32; B * HKV * 64 * copies must fit
CUDA_VERIFY_NCOPY_MAX = 1     # workspace copies per (request, head); more than 1 cost 8 to 38 us on the box (serial finalize reads)

_CUDA_VERIFY_SRC = r\'\'\'__CUDA_SRC__\'\'\'

_CUDA_VERIFY_DECL = """
#include <torch/extension.h>
__CUDA_DECL__
void verify_init();
int64_t verify_smem_bytes(int64_t stages);
"""


def _cuda_verify_build():
    """The module, or None when there is no Hopper device or the build fails (then Triton serves every shape)."""
    import hashlib
    import pathlib
    import site
    import time
    if not CUDA_VERIFY or not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        return None
    # The image's CuTe/CUTLASS include root (cuda/common/build.py's rule, by site-packages path: no importlib, which
    # the judge's static check rejects): the embedded header takes its CUTLASS backend with it, inline PTX without.
    include = []
    for sp in [*site.getsitepackages(), site.getusersitepackages()]:
        for pkg, sub in (("flashinfer", "data/cutlass/include"), ("deep_gemm", "include"), ("tilelang", "3rdparty/cutlass/include")):
            root = pathlib.Path(sp) / pkg / sub
            if (root / "cute" / "arch" / "mma_sm90_gmma.hpp").exists() and (root / "cutlass" / "arch" / "barrier.h").exists():
                include = [str(root)]
                break
        if include:
            break
    try:
        from torch.utils.cpp_extension import load_inline
        t0 = time.time()
        # An explicit -gencode makes torch add no arch flags of its own: sm_90a only (wgmma, setmaxnreg, stmatrix).
        mod = load_inline(name="okc_cuda_verify_" + hashlib.sha1(_CUDA_VERIFY_SRC.encode("utf-8")).hexdigest()[:12],
                          cpp_sources=_CUDA_VERIFY_DECL, cuda_sources=_CUDA_VERIFY_SRC,
                          functions=["verify_launch", "verify_init", "verify_smem_bytes"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
                          extra_include_paths=include, verbose=False)
        mod.verify_init()
        print(f"[cuda verify] built in {time.time() - t0:.1f} s")
        return mod
    except Exception as e:  # noqa: BLE001
        print(f"[cuda verify] build failed, Triton serves every shape: {type(e).__name__}: {str(e)[:400]}")
        return None


_CUDA_VERIFY_MOD = _cuda_verify_build()
_CUDA_VERIFY_WS = None
if _CUDA_VERIFY_MOD is not None:
    _CUDA_VERIFY_WS = (torch.zeros(CUDA_VERIFY_WS_ROWS * 64, dtype=torch.float32, device="cuda"),
                       torch.zeros(CUDA_VERIFY_WS_ROWS, dtype=torch.float32, device="cuda"),
                       torch.zeros(4096, dtype=torch.int32, device="cuda"))


def _cuda_verify_takes(cfg) -> bool:
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    if cfg["window"] == 0 and not cfg["rope_theta"]:
        layer_ok = B >= CUDA_VERIFY_MIN_BATCH
    else:
        layer_ok = bool(CUDA_VERIFY_SLIDING) and cfg["window"] > 0 and bool(cfg["rope_theta"]) and B >= CUDA_VERIFY_SLIDING_MIN_BATCH
    return (_CUDA_VERIFY_MOD is not None and L == 8 and layer_ok and D == 64
            and HQ == 8 * HKV and HKV % 2 == 0 and B * HKV * 64 <= CUDA_VERIFY_WS_ROWS and B * HKV <= 4096)


def _cuda_verify_plan(B: int, HKV: int, max_keys: int):
    target = CUDA_VERIFY_TARGET or 2 * _SMS
    if CUDA_VERIFY_MODE == 0:
        units = B * (HKV // 2)
        splits = max(1, min(256, target // units))
        kps = max(64, ((max_keys + splits - 1) // splits + 63) // 64 * 64)
        return 0, kps, max(1, (max_keys + kps - 1) // kps)
    return 1, 0, target


def _cuda_verify_run(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    page = cfg["page_size"]
    W = int(cfg["window"])
    qkv = data["qkv"].view(B * L, -1)
    mode, kps, nctas = _cuda_verify_plan(B, HKV, (W - 1 + L) if W else data["page_table"].shape[1] * page)
    ws_o, ws_l, cnt = _CUDA_VERIFY_WS
    out = torch.empty((B * L, HQ * D), dtype=torch.bfloat16, device=qkv.device)
    ncopy = max(1, min(CUDA_VERIFY_NCOPY_MAX, CUDA_VERIFY_WS_ROWS // (B * HKV * 64)))   # batch-1 merge contention
    inv_freq = _cuda_verify_inv_freq(float(cfg["rope_theta"]), qkv.device) if W else data["k_scale"]
    _CUDA_VERIFY_MOD.verify_launch(qkv, data["cache_loc"].view(-1), data["k_cache"], data["v_cache"], data["page_table"],
                                   data["seq_lens"], data["k_scale"], data["v_scale"], inv_freq, ws_o, ws_l, cnt, out,
                                   B, HKV, HQ, page, W, float(cfg["rope_theta"]) if W else 0.0, kps, mode, nctas, ncopy,
                                   float(cfg["qk_scale_factor"]) * float(cfg["sm_scale"]) * LOG2E, RMS_EPS, CUDA_VERIFY_STAGES)
    return out.view(B, L, HQ * D)


_CUDA_VERIFY_INV_FREQ = {}


def _cuda_verify_inv_freq(theta, device):
    """[32] fp32, 1 / theta^(2 pair / 64) by the reference's own torch formula, once per theta (from config, not data)."""
    key = (theta, str(device))
    if key not in _CUDA_VERIFY_INV_FREQ:
        _CUDA_VERIFY_INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
    return _CUDA_VERIFY_INV_FREQ[key]
# ======================================================================================================

'''

DISPATCH = '''    if _cuda_verify_takes(cfg):
        return _cuda_verify_run(data)
'''


BLOCK_TAG = "# CUDA verify (kernels/muse_attention_decode/cuda/verify/verify_kernel.cu, embedded"


def main(shell: str, out: str, note: str, settings: dict | None = None):
    """Write `out` = `shell` + the current verify kernel. A shell that already embeds a CUDA verify block (v040, v065
    and their copies) gets that block replaced in place and keeps its dispatch; a shell without one gets the block
    and the dispatch added. `settings` overrides the block's knobs (e.g. {"CUDA_VERIFY_SLIDING": 1})."""
    text = pathlib.Path(shell).read_text(encoding="utf-8")
    sys.path.insert(0, str(HERE.parent / "common"))
    import build as common_build  # cuda/common/build.py: embed() inlines okc_hopper.cuh
    src = common_build.embed((HERE / "verify_kernel.cu").read_text(encoding="utf-8"))
    assert "'''" not in src, "the CUDA source may not contain triple quotes"
    assert MARK in text and END_MARK in text, "the shell has no marked dispatch point"
    # The docstring: the note first, then the shell's own history.
    head, rest = text.split('"""', 2)[0], text.split('"""', 2)[1:]
    text = (head + '"""' + note + "\n\nBuilt from " + pathlib.Path(shell).name
            + " by cuda/verify/make_variant.py; the shell's notes follow.\n\n" + rest[0] + '"""' + rest[1])
    # The launcher's declaration comes from the kernel source itself, so the binding can never drift from the
    # definition (an edited declaration ahead of the kernel made v043's module fail to import, silently).
    import re
    proto = re.search(r"void\s+verify_launch\s*\((.*?)\)\s*\{", src, re.S)
    assert proto, "verify_launch(...) not found in the kernel source"
    decl = "void verify_launch(" + " ".join(proto.group(1).split()) + ");"
    block = BLOCK.replace("__CUDA_SRC__", src).replace("__CUDA_DECL__", decl)
    for name, value in (settings or {}).items():
        line = re.search(rf"^{name} = .*$", block, re.M)
        assert line, f"no knob {name} in the block"
        comment = line.group(0).split("#", 1)[1] if "#" in line.group(0) else ""
        block = block.replace(line.group(0), f"{name} = {value!r}".ljust(30) + (f"#{comment}" if comment else ""), 1)
    if BLOCK_TAG in text:
        # Replace the embedded block: from its opening rule line to the rule line that closes it.
        at = text.index(BLOCK_TAG)
        start = text.rindex("\n# =====", 0, at) + 1
        close = text.index("\n# =====", at)
        end = text.index("\n", close + 1) + 1
        text = text[:start] + block.strip("\n") + "\n" + text[end:]
        assert text.count(BLOCK_TAG) == 1 and "if _cuda_verify_takes(cfg):" in text, "the shell's verify dispatch is missing"
        mode = "replaced the shell's verify block"
    else:
        # The CUDA block goes right before `def kernel_fn` (after every module-level name it uses exists).
        anchor = "\ndef kernel_fn(data):"
        assert anchor in text
        text = text.replace(anchor, "\n" + block + anchor, 1)
        text = text.replace(END_MARK, END_MARK + DISPATCH, 1)
        mode = "added the verify block and dispatch"
    pathlib.Path(out).write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out}: {mode}; {len(text)} characters, CUDA source {len(src)} characters; settings {settings or {}}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("shell")
    ap.add_argument("out")
    ap.add_argument("note", nargs="?", default="CUDA verify integration variant")
    ap.add_argument("--set", action="append", default=[], help="KNOB=value, e.g. CUDA_VERIFY_SLIDING=1")
    a = ap.parse_args()
    main(a.shell, a.out, a.note, {k: int(v) if v.lstrip("-").isdigit() else v for k, v in (x.split("=", 1) for x in a.set)})
