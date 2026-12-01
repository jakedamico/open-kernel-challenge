"""Host side of the full-context decode kernel (kernels/muse_attention_decode/cuda/decode/decode_kernel.cu).

build() compiles the module with torch's load_inline for the GPU at hand (sm_90a on the box and the judge,
sm_120 on the RTX 5070: the kernel uses nothing Hopper-only, so the 5070 runs it for correctness);
supported(data) says whether a step can go to it (q_len 1, a full-attention layer, head_dim 64, 8 query
heads per KV head, an even KV-head count, a power-of-two page size, batch 2 to 32 for the flat plan);
run(data) launches it and returns the bf16 output [B, 1, HQ*64]. The workspace (fp32 partial rows, row
sums, tickets) is allocated once per device, zeroed, and left zero by the kernel, so a call allocates
nothing but its output tensor and captures into a CUDA graph. Knobs, by environment variable, for the box:
OKC_DECODE_STAGES (2, 3 or 4; default 3), OKC_DECODE_CTAS (flat plan CTAs; default 2 per SM),
OKC_DECODE_SEGK (the per-request-boundary penalty in keys; default 384), OKC_DECODE_NCOPY (workspace
copies; default 1 at 8 or more groups, else 8), OKC_DECODE_MODE (1 flat, 0 per-request splits of
OKC_DECODE_KPS keys), OKC_DECODE_MINB (the smallest batch supported(); default 2).
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
COMMON = HERE.parent / "common"
sys.path.insert(0, str(COMMON))
import build as okc_build  # noqa: E402  (cuda/common/build.py: embed() inlines okc_portable.cuh)

SRC = okc_build.embed((HERE / "decode_kernel.cu").read_text(encoding="utf-8"))
assert '#include "okc_portable.cuh"' not in SRC and "namespace okc {" in SRC, "the header was not embedded"

CPP_DECL = """
#include <torch/extension.h>
void decode_launch(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
                   torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale,
                   torch::Tensor ws_o, torch::Tensor ws_l, torch::Tensor counters, torch::Tensor out, int64_t B,
                   int64_t HKV, int64_t HQ, int64_t page, int64_t mode, int64_t nctas, int64_t kps, int64_t segk,
                   int64_t ncopy, double qscale, double eps, int64_t stages, int64_t pf2, int64_t dbg_ptr);
int64_t decode_smem_bytes(int64_t stages);
"""

G = 8
D = 64
RMS_EPS = 1e-5
LOG2E = 1.4426950408889634
MAX_B_FLAT = 32
WS_GROUPS = 512          # (request, pair) groups x copies the workspace covers: 512 x 1024 floats = 2 MB

_MOD = None
_WS = {}
_SMS = None
DBG = None   # set to an int64 tensor [2 * nctas] to record each CTA's start and end globaltimer (ns)


def build(verbose: bool = False):
    """The compiled module (once per process). torch builds for the GPU it finds (sm_90 on Hopper, sm_120
    on the 5070); the kernel needs nothing sm_90a-only, and the judge's lint rejects os.environ."""
    global _MOD
    if _MOD is None:
        from torch.utils.cpp_extension import load_inline
        major, minor = torch.cuda.get_device_capability()
        name = "okc_decode_" + hashlib.sha1((SRC + f"{major}.{minor}").encode("utf-8")).hexdigest()[:12]
        _MOD = load_inline(name=name, cpp_sources=CPP_DECL, cuda_sources=SRC,
                           functions=["decode_launch", "decode_smem_bytes"],
                           extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"], verbose=verbose)
    return _MOD


def _sms() -> int:
    global _SMS
    if _SMS is None:
        _SMS = torch.cuda.get_device_properties(0).multi_processor_count
    return _SMS


def _workspace(device):
    key = str(device)
    if key not in _WS:
        _WS[key] = (torch.zeros(WS_GROUPS * 1024, dtype=torch.float32, device=device),
                    torch.zeros(WS_GROUPS * 16, dtype=torch.float32, device=device),
                    torch.zeros(4096, dtype=torch.int32, device=device))
    return _WS[key]


def _env(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v else default


def supported(data) -> bool:
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D_ = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    page = cfg["page_size"]
    if L != 1 or cfg["window"] or cfg["rope_theta"] or D_ != D or HKV % 2 or HQ != G * HKV:
        return False
    if page & (page - 1):
        return False
    mode = _env("OKC_DECODE_MODE", 1)
    if mode == 1 and not (_env("OKC_DECODE_MINB", 2) <= B <= MAX_B_FLAT):
        return False
    pairs = HKV // 2
    ncopy = plan_ncopy(B * pairs)
    return B * pairs * ncopy <= WS_GROUPS


def plan_ncopy(groups: int) -> int:
    v = os.environ.get("OKC_DECODE_NCOPY")
    if v:
        return int(v)
    return 1 if groups >= 8 else 8


def plan(data) -> dict:
    """The launch plan from shapes and config alone (never from tensor values: the step is graph-captured)."""
    cfg = data["config"]
    B, HKV = cfg["batch"], cfg["num_kv_heads"]
    pairs = HKV // 2
    mode = _env("OKC_DECODE_MODE", 1)
    stages = _env("OKC_DECODE_STAGES", 2)   # box sweep Oct 30: 2 stages beat 3 and 4 by 1 to 3 percent
    segk = _env("OKC_DECODE_SEGK", 384)
    ncopy = plan_ncopy(B * pairs)
    if mode == 1:
        nctas = _env("OKC_DECODE_CTAS", 2 * _sms())
        kps = 0
    else:
        max_keys = data["page_table"].shape[1] * cfg["page_size"]
        kps = _env("OKC_DECODE_KPS", 0)
        if kps <= 0:
            want = max(1, (2 * _sms()) // max(1, B * pairs))
            kps = max(64, -(-max_keys // want) // 64 * 64)
        nctas = -(-max_keys // kps)   # splits
    return dict(mode=mode, stages=stages, segk=segk, ncopy=ncopy, nctas=nctas, kps=kps, pf2=_env("OKC_DECODE_PF2", 0))


def run(data, pl: dict | None = None) -> torch.Tensor:
    mod = build()
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"].view(B * L, -1)
    dev = qkv.device
    ws_o, ws_l, counters = _workspace(dev)
    pl = pl or plan(data)
    out = torch.empty((B, HQ * D), dtype=torch.bfloat16, device=dev)
    mod.decode_launch(qkv, data["cache_loc"].view(-1), data["k_cache"], data["v_cache"], data["page_table"],
                      data["seq_lens"], data["k_scale"], data["v_scale"], ws_o, ws_l, counters, out,
                      B, HKV, HQ, cfg["page_size"], pl["mode"], pl["nctas"], pl["kps"], pl["segk"], pl["ncopy"],
                      float(cfg["qk_scale_factor"]) * float(cfg["sm_scale"]) * LOG2E, RMS_EPS, pl["stages"],
                      pl.get("pf2", 0), DBG.data_ptr() if DBG is not None else 0)
    return out.view(B, L, HQ * D)
