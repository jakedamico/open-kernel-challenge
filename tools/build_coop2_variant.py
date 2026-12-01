"""Compose a multi-tile cooperative-finalize variant: a shell (default v076) plus cuda/cluster/coop_verify2.cu embedded as one
load_inline module, routing q_len-8 steps (sliding with batch <= COOP2_SLIDING_MAX_B, full with batch <= COOP2_FULL_MAX_B)
to it with a grid that fits on the GPU at once (the other paths serve the rest, and everything if the build fails).

    python tools/build_coop2_variant.py v078_coop2_b1.py --doc "v078: ..." [--shell v076_pdlcombine.py] [--set NAME=VALUE ...]
"""
from __future__ import annotations

import argparse
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
KDIR = ROOT / "kernels" / "muse_attention_decode"
SRC = KDIR / "cuda" / "cluster" / "coop_verify2.cu"

BLOCK = '''

# ======================================================================================================
# COOP2 verify (kernels/muse_attention_decode/cuda/cluster/coop_verify2.cu, embedded): C CTAs per (request, KV head),
# each streaming its tiles through a 2-stage cp.async ring with an online softmax; partials into a workspace in an
# absolute exponent frame; a cooperative finalize (every CTA finishes a few rows once the group's CTAs have all added).
# Built with load_inline at import on sm_90 devices; a build failure leaves the other paths serving everything. The
# whole grid must be resident at once (_coop_plan sizes it to the occupancy capacity).
COOP_VERIFY = 1            # 0 disables the path
COOP2_SLIDING_MAX_B = 1    # sliding q_len-8 steps with batch <= this go to the cooperative kernel
COOP2_FULL_MAX_B = 1       # full q_len-8 steps with batch <= this
COOP2_TARGET = 0           # CTAs to aim for over the whole grid; 0 = the occupancy capacity
COOP_WS_GROUPS = 64        # (request, KV head) groups the workspace covers

_COOP2_SRC = r\'\'\'@@SRC@@\'\'\'

_COOP2_DECL = """
#include <torch/extension.h>
int64_t coop2_capacity();
void coop_verify2(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_o, torch::Tensor ws_l, torch::Tensor cnt, int64_t HKV, int64_t page, int64_t window, int64_t rope, int64_t C, double sc_log2, double eps);
"""


def _coop2_build():
    """The module, or None without an sm_90 device or when the build fails."""
    import hashlib
    import time
    if not COOP_VERIFY or not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        return None
    try:
        from torch.utils.cpp_extension import load_inline
        t0 = time.time()
        mod = load_inline(name="okc_coop2_" + hashlib.sha1(_COOP2_SRC.encode("utf-8")).hexdigest()[:12],
                          cpp_sources=_COOP2_DECL, cuda_sources=_COOP2_SRC, functions=["coop_verify2", "coop2_capacity"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
                          verbose=False)
        print(f"[coop2 verify] built in {time.time() - t0:.1f} s")
        return mod
    except Exception as e:  # noqa: BLE001
        print(f"[coop2 verify] build failed, the other paths serve every shape: {type(e).__name__}: {str(e)[:400]}")
        return None


_COOP_MOD = _coop2_build()
_COOP_CAP = int(_COOP_MOD.coop2_capacity()) if _COOP_MOD is not None else 0
_COOP_WS = None
if _COOP_MOD is not None:
    _COOP_WS = (torch.zeros(COOP_WS_GROUPS * 64 * 64, dtype=torch.float32, device="cuda"),
                torch.zeros(COOP_WS_GROUPS * 64, dtype=torch.float32, device="cuda"),
                torch.zeros(COOP_WS_GROUPS * 2, dtype=torch.int32, device="cuda"))


def _coop_takes(cfg) -> bool:
    if _COOP_MOD is None or cfg["q_len"] != 8 or cfg["head_dim"] != 64 or cfg["num_q_heads"] != 8 * cfg["num_kv_heads"]:
        return False
    if cfg["window"]:
        if not cfg["rope_theta"] or cfg["batch"] > COOP2_SLIDING_MAX_B:
            return False
    elif cfg["rope_theta"] or cfg["batch"] > COOP2_FULL_MAX_B:
        return False
    groups = cfg["batch"] * cfg["num_kv_heads"]
    return groups <= COOP_WS_GROUPS and groups <= (COOP2_TARGET or _COOP_CAP) and groups <= _COOP_CAP


def _coop_plan(cfg, max_keys: int) -> int:
    """CTAs per (request, KV head): one per tile up to the resident capacity (or COOP2_TARGET) over the groups."""
    groups = cfg["batch"] * cfg["num_kv_heads"]
    tiles = max(1, (max_keys + 63) // 64)
    return max(1, min(tiles, min(COOP2_TARGET or _COOP_CAP, _COOP_CAP) // groups))


def _coop_run(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dev = data["qkv"].device
    out = torch.empty((B * L, HQ * D), dtype=torch.bfloat16, device=dev)
    W = int(cfg["window"])
    C = _coop_plan(cfg, (W + L - 1) if W else data["page_table"].shape[1] * cfg["page_size"] + L)
    _COOP_MOD.coop_verify2(data["qkv"], data["cache_loc"].view(-1), data["k_cache"], data["v_cache"], data["page_table"],
                          data["seq_lens"], data["k_scale"], data["v_scale"],
                          _cuda_verify_inv_freq(float(cfg["rope_theta"]), dev) if W else data["k_scale"],
                          out, *_COOP_WS, HKV, cfg["page_size"], W, 1 if W else 0, C,
                          float(cfg["qk_scale_factor"]) * float(cfg["sm_scale"]) * LOG2E, RMS_EPS)
    return out.view(B, L, HQ * D)
'''

DISPATCH_ANCHOR = "    if _cuda_verify_takes(cfg):\n        return _cuda_verify_run(data)\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--doc", required=True, help="the new first docstring paragraph")
    ap.add_argument("--shell", default="v076_pdlcombine.py")
    ap.add_argument("--set", action="append", default=[], help="NAME=VALUE for a module-level constant of the block")
    a = ap.parse_args(argv)
    shell = (KDIR / a.shell).read_text(encoding="utf-8")
    src = SRC.read_text(encoding="utf-8")
    assert "'''" not in src
    block = BLOCK.replace("@@SRC@@", src)
    for kv in a.set:
        name, _, value = kv.partition("=")
        lines = [ln for ln in block.splitlines() if ln.startswith(name + " = ")]
        assert len(lines) == 1, name
        old = lines[0]
        comment = old[old.index("#"):] if "#" in old else ""
        block = block.replace(old, f"{name} = {value}" + (f"  {comment}" if comment else ""), 1)
    head, sep, tail = shell.partition("\ndef kernel_fn(data):\n")
    assert sep, "no kernel_fn in the shell"
    assert DISPATCH_ANCHOR in tail
    tail = tail.replace(DISPATCH_ANCHOR, "    if _coop_takes(cfg):\n        return _coop_run(data)\n" + DISPATCH_ANCHOR, 1)
    first, nl, rest = head.partition("\n")
    assert first.startswith("# okc: problem=")
    assert rest.startswith('"""')
    head = first + nl + '"""' + a.doc.strip() + "\n\n" + rest[3:]
    text = head.rstrip("\n") + "\n" + block + "\n" + sep + tail
    dest = (ROOT / a.out) if "/" in a.out else (KDIR / a.out)   # a path with a slash is relative to the repo
    dest.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {dest} ({len(text)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
