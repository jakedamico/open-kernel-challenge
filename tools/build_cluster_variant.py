"""Compose a cluster-kernel variant: a shell (default v075) plus kernels/muse_attention_decode/cuda/cluster/cluster_verify.cu
embedded as one load_inline module, routing sliding-window q_len-8 steps up to CLUSTER_MAX_B to it (Triton serves the rest and
everything if the build fails).

    python tools/build_cluster_variant.py v076_cluster_b1.py --doc "v076: ..." [--shell v075_b1sdecode.py] [--set NAME=VALUE ...]
"""
from __future__ import annotations

import argparse
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
KDIR = ROOT / "kernels" / "muse_attention_decode"
SRC = KDIR / "cuda" / "cluster" / "cluster_verify.cu"

BLOCK = '''

# ======================================================================================================
# CLUSTER sliding verify (kernels/muse_attention_decode/cuda/cluster/cluster_verify.cu, embedded): one thread-block
# cluster per (request, KV head), partials merged through distributed shared memory. Built with load_inline at import
# on sm_90 devices; a build failure leaves the other paths serving everything.
CLUSTER_VERIFY = 1         # 0 disables the path
CLUSTER_MAX_B = 1          # sliding q_len-8 steps with batch <= this go to the cluster kernel
CLUSTER_C = 11             # CTAs per cluster (1..16; above 8 is a non-portable cluster size)

_CLUSTER_SRC = r\'\'\'@@SRC@@\'\'\'

_CLUSTER_DECL = """
#include <torch/extension.h>
torch::Tensor cluster_prof();
void cluster_verify(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t HKV, int64_t page, int64_t window, int64_t rope, int64_t C, int64_t nt, double sc_log2, double eps);
"""


def _cluster_build():
    """The module, or None without an sm_90 device or when the build fails."""
    import hashlib
    import time
    if not CLUSTER_VERIFY or not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        return None
    try:
        from torch.utils.cpp_extension import load_inline
        t0 = time.time()
        mod = load_inline(name="okc_cluster_" + hashlib.sha1(_CLUSTER_SRC.encode("utf-8")).hexdigest()[:12],
                          cpp_sources=_CLUSTER_DECL, cuda_sources=_CLUSTER_SRC, functions=["cluster_verify", "cluster_prof"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
                          verbose=False)
        print(f"[cluster verify] built in {time.time() - t0:.1f} s")
        return mod
    except Exception as e:  # noqa: BLE001
        print(f"[cluster verify] build failed, the other paths serve every shape: {type(e).__name__}: {str(e)[:400]}")
        return None


_CLUSTER_MOD = _cluster_build()


def _cluster_takes(cfg) -> bool:
    return (_CLUSTER_MOD is not None and cfg["q_len"] == 8 and cfg["window"] > 0 and bool(cfg["rope_theta"])
            and cfg["batch"] <= CLUSTER_MAX_B and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]
            and 5 * int(CLUSTER_C) * 64 >= cfg["window"] + 7)


def _cluster_run(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    W = int(cfg["window"])
    C = int(CLUSTER_C)
    per = ((W + L - 1 + 63) // 64 + C - 1) // C
    nt = 3 if per <= 3 else 5   # 5 tiles cover a 2,048 window from C = 7 up (_cluster_takes)
    dev = data["qkv"].device
    out = torch.empty((B * L, HQ * D), dtype=torch.bfloat16, device=dev)
    _CLUSTER_MOD.cluster_verify(data["qkv"], data["cache_loc"].view(-1), data["k_cache"], data["v_cache"], data["page_table"],
                                data["seq_lens"], data["k_scale"], data["v_scale"], _cuda_verify_inv_freq(float(cfg["rope_theta"]), dev),
                                out, HKV, cfg["page_size"], W, 1, C, nt,
                                float(cfg["qk_scale_factor"]) * float(cfg["sm_scale"]) * LOG2E, RMS_EPS)
    return out.view(B, L, HQ * D)
'''

DISPATCH_ANCHOR = "    if _cuda_verify_takes(cfg):\n        return _cuda_verify_run(data)\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--doc", required=True, help="the new first docstring paragraph")
    ap.add_argument("--shell", default="v075_b1sdecode.py")
    ap.add_argument("--set", action="append", default=[], help="NAME=VALUE for a module-level constant of the block")
    ap.add_argument("--prof", action="store_true", help="compile the phase stamps in (a measurement build, never submitted)")
    a = ap.parse_args(argv)
    shell = (KDIR / a.shell).read_text(encoding="utf-8")
    src = SRC.read_text(encoding="utf-8")
    if a.prof:
        src = "#define OKC_CV_PROF 1\n" + src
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
    tail = tail.replace(DISPATCH_ANCHOR, "    if _cluster_takes(cfg):\n        return _cluster_run(data)\n" + DISPATCH_ANCHOR, 1)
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
