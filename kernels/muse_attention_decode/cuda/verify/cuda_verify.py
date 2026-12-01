"""Host side of the sm_90a verify kernel (kernels/muse_attention_decode/cuda/verify/verify_kernel.cu).

build() compiles the module with torch's load_inline for sm_90a (about 40 s of nvcc plus the host build);
supported(data) says whether a step can go to it (q_len 8, full-attention layer, head_dim 64, 8 query heads
per KV head, an even KV-head count, a workspace that fits); run(data) launches it and returns the bf16
output. The workspace (fp32 partial rows, row sums, tickets) is allocated once per device and left zero by
the kernel, so a call never allocates beyond its output tensor. Knobs for the box, by environment variable:
OKC_VERIFY_STAGES (3 or 4), OKC_VERIFY_MODE (0: per-request splits, 1: flat equal shares), OKC_VERIFY_TARGET
(CTAs to aim for, default 2 per SM).
"""
from __future__ import annotations

import hashlib
import math
import os
import pathlib

import torch

HERE = pathlib.Path(__file__).resolve().parent
import sys  # noqa: E402

if str(HERE.parent / "common") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "common"))
import build as common_build  # noqa: E402  (cuda/common/build.py: the load_inline recipe and the header embedding)

SRC = common_build.embed((HERE / "verify_kernel.cu").read_text(encoding="utf-8"))   # one translation unit, header inlined

import re  # noqa: E402

# The launcher's declaration comes from the kernel source, so the binding cannot drift from the definition.
_PROTO = re.search(r"void\s+verify_launch\s*\((.*?)\)\s*\{", SRC, re.S)
assert _PROTO, "verify_launch(...) not found in verify_kernel.cu"
CPP_DECL = """
#include <torch/extension.h>
void verify_launch(""" + " ".join(_PROTO.group(1).split()) + """);
void verify_init();
int64_t verify_smem_bytes(int64_t stages);
"""

L_VERIFY = 8
G = 8
D = 64
RMS_EPS = 1e-5
LOG2E = 1.4426950408889634
WS_ROWS = 1 << 14   # (request, KV head, row) rows of 64 fp32: 4 MB; B * HKV * 64 must fit

_MOD = None
_WS = {}


def build(verbose: bool = False):
    """The compiled module (once per process)."""
    global _MOD
    if _MOD is None:
        # cuda/common/build.py: sm_90a only through an explicit -gencode, the image's CuTe/CUTLASS include root (the
        # header's CUTLASS backend; inline PTX when absent), one module per (source, flags) hash. OKC_VERIFY_FLAGS
        # adds compile-time knobs for A/B builds on the box (e.g. "-DOKC_IDLEAD=2 -DOKC_LAZY_MAX=1").
        flags = os.environ.get("OKC_VERIFY_FLAGS", "").split()
        _MOD = common_build.load("okc_verify", SRC, CPP_DECL, ["verify_launch", "verify_init", "verify_smem_bytes"],
                                 extra_cuda_cflags=flags, verbose=verbose)
        _MOD.verify_init()
    return _MOD


def workspace(device):
    key = str(device)
    if key not in _WS:
        _WS[key] = (torch.zeros(WS_ROWS * D, dtype=torch.float32, device=device),
                    torch.zeros(WS_ROWS, dtype=torch.float32, device=device),
                    torch.zeros(4096, dtype=torch.int32, device=device))
    return _WS[key]


def supported(data) -> bool:
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, Dh = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    sliding_ok = int(os.environ.get("OKC_VERIFY_SLIDING", "1")) and cfg["window"] > 0 and bool(cfg["rope_theta"])
    full_ok = cfg["window"] == 0 and not cfg["rope_theta"]
    return (L == L_VERIFY and (full_ok or sliding_ok) and Dh == D and HQ == G * HKV
            and HKV % 2 == 0 and B * HKV * 64 <= WS_ROWS and B * HKV <= 4096 and cfg["page_size"] >= 1
            and data["qkv"].dtype == torch.bfloat16 and data["cache_loc"].dtype == torch.int64
            and data["page_table"].dtype == torch.int32 and data["seq_lens"].dtype == torch.int32)


def _sms(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def plan(B: int, HKV: int, max_keys: int, device, mode: int | None = None, target: int | None = None,
         max_splits: int = 256) -> tuple[int, int, int]:
    """(mode, keys per split, CTAs along x). Mode 0 splits each (request, head pair) into equal whole-tile
    key ranges so that B * pairs * splits is about `target` CTAs (2 per SM); mode 1 launches `target` CTAs
    that share the batch's keys equally (segments may cross requests)."""
    mode = int(os.environ.get("OKC_VERIFY_MODE", "0")) if mode is None else mode
    target = int(os.environ.get("OKC_VERIFY_TARGET", "0")) or (2 * _sms(device)) if target is None else target
    pairs = HKV // 2
    if mode == 0:
        units = B * pairs
        splits = max(1, min(max_splits, target // units))
        kps = max(64, ((max_keys + splits - 1) // splits + 63) // 64 * 64)
        splits = max(1, (max_keys + kps - 1) // kps)
        return 0, kps, splits
    return 1, 0, target


def run(data, stages: int | None = None, mode: int | None = None, target: int | None = None):
    mod = build()
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV = cfg["num_q_heads"], cfg["num_kv_heads"]
    page = cfg["page_size"]
    qkv = data["qkv"].view(B * L, -1)
    dev = qkv.device
    stages = int(os.environ.get("OKC_VERIFY_STAGES", "4")) if stages is None else stages
    W = int(cfg["window"])
    max_keys = (W - 1 + L) if W else data["page_table"].shape[1] * page   # a sliding step attends at most the window
    m, kps, nctas = plan(B, HKV, max_keys, dev, mode, target)
    ws_o, ws_l, cnt = workspace(dev)
    out = torch.empty((B * L, HQ * D), dtype=torch.bfloat16, device=dev)
    ssc = float(cfg["qk_scale_factor"]) * float(cfg["sm_scale"]) * LOG2E
    inv_freq = rope_inv_freq(float(cfg["rope_theta"]), dev) if W else data["k_scale"]
    mod.verify_launch(qkv, data["cache_loc"].view(-1), data["k_cache"], data["v_cache"], data["page_table"],
                      data["seq_lens"], data["k_scale"], data["v_scale"], inv_freq, ws_o, ws_l, cnt, out,
                      B, HKV, HQ, page, W, float(cfg["rope_theta"]) if W else 0.0, kps, m, nctas, ncopies(B, HKV),
                      ssc, RMS_EPS, stages)
    return out.view(B, L, HQ * D)


_INV_FREQ = {}


def rope_inv_freq(theta: float, device) -> torch.Tensor:
    """[32] fp32: 1 / theta^(2 pair / 64), computed once per theta with the reference's own torch formula (so the
    kernel's angles are the reference's to the bit); derived from config, not from the step's data."""
    key = (theta, str(device))
    if key not in _INV_FREQ:
        _INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, D, 2, device=device).float() / D))).contiguous()
    return _INV_FREQ[key]


def ncopies(B: int, HKV: int) -> int:
    """Workspace copies per (request, head): as many as the workspace allows up to NCOPY_MAX, so the splits of a
    batch-1 step spread their atomics over several row sets instead of serializing on one."""
    forced = int(os.environ.get("OKC_VERIFY_NCOPY", "0"))
    fit = max(1, WS_ROWS // (B * HKV * 64))
    return max(1, min(forced or NCOPY_MAX, fit))


NCOPY_MAX = 1   # 8 copies cost 8 to 38 us on the box (the last-arriver finalize reads and zeroes every copy serially)


def describe(data) -> str:
    cfg = data["config"]
    B, HKV = cfg["batch"], cfg["num_kv_heads"]
    W = int(cfg["window"])
    max_keys = (W - 1 + L_VERIFY) if W else data["page_table"].shape[1] * cfg["page_size"]
    m, kps, nctas = plan(B, HKV, max_keys, data["qkv"].device)
    ctas = nctas * (HKV // 2) * (B if m == 0 else 1)
    return (f"mode {m}, keys/split {kps}, grid.x {nctas}, CTAs {ctas}, stages {os.environ.get('OKC_VERIFY_STAGES', '4')}, "
            f"copies {ncopies(B, HKV)}")
