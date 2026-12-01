"""Generate an integration variant: the lead's Triton shell with the CUDA full-context decode module
embedded (decode_kernel.cu as a string, built with load_inline at import) and the full q_len-1 steps at
batch 2 to 32 routed to it at the shell's dispatch point, Triton as the fallback for everything else and
whenever the build fails. The judge takes one file, so nothing is read from disk at run time.

    python kernels/muse_attention_decode/cuda/decode/make_variant.py \
        --shell kernels/muse_attention_decode/v030_verifymerge.py -o kernels/muse_attention_decode/v050_cuda_decode.py

Knobs baked into the variant (no environment variables on the judge): --stages, --segk, --ctas-per-sm,
--min-batch, --max-batch.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent

HOST = '''
# ====================================================================================================
# CUDA full-context decode (cuda/decode, the cuda-decode agent; PLAN.md technique 7). The module is built
# at import with load_inline (about 40 s of nvcc on the judge); if the build fails the Triton path serves
# every shape. Routed shapes: q_len 1, full-attention layers, batch {MINB} to {MAXB}, head_dim 64, 8 query
# heads per KV head, an even KV-head count, a power-of-two page size.
# ====================================================================================================
_CUDA_DECODE_SRC = r"""{SRC}"""

_CUDA_DECODE_CPP = """
#include <torch/extension.h>
void decode_launch(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
                   torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale,
                   torch::Tensor ws_o, torch::Tensor ws_l, torch::Tensor counters, torch::Tensor out, int64_t B,
                   int64_t HKV, int64_t HQ, int64_t page, int64_t mode, int64_t nctas, int64_t kps, int64_t segk,
                   int64_t ncopy, double qscale, double eps, int64_t stages, int64_t pf2, int64_t dbg_ptr);
int64_t decode_smem_bytes(int64_t stages);
"""
_CUDA_DECODE_STAGES = {STAGES}
_CUDA_DECODE_SEGK = {SEGK}
_CUDA_DECODE_CTAS_PER_SM = {CTAS_PER_SM}
_CUDA_DECODE_MINB = {MINB}
_CUDA_DECODE_MAXB = {MAXB}
_CUDA_DECODE_PF2 = {PF2}
_CUDA_DECODE_WS_GROUPS = 512
_CUDA_DECODE_MOD = None
_CUDA_DECODE_WS = {{}}
_CUDA_DECODE_OK = False


def _cuda_decode_build():
    global _CUDA_DECODE_MOD
    if _CUDA_DECODE_MOD is None:
        import hashlib
        from torch.utils.cpp_extension import load_inline
        # torch builds for the GPU it finds (sm_90 on the judge's H200); the kernel needs nothing sm_90a-only
        major, minor = torch.cuda.get_device_capability()
        name = "okc_decode_" + hashlib.sha1((_CUDA_DECODE_SRC + f"{{major}}.{{minor}}").encode("utf-8")).hexdigest()[:12]
        _CUDA_DECODE_MOD = load_inline(name=name, cpp_sources=_CUDA_DECODE_CPP, cuda_sources=_CUDA_DECODE_SRC,
                                       functions=["decode_launch", "decode_smem_bytes"],
                                       extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"], verbose=False)
    return _CUDA_DECODE_MOD


def _cuda_decode_supported(cfg) -> bool:
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    page = cfg["page_size"]
    if L != 1 or cfg["window"] or cfg["rope_theta"] or D != 64 or HKV % 2 or HQ != 8 * HKV:
        return False
    if page & (page - 1) or not (_CUDA_DECODE_MINB <= B <= _CUDA_DECODE_MAXB):
        return False
    groups = B * (HKV // 2)
    return groups * (1 if groups >= 8 else 8) <= _CUDA_DECODE_WS_GROUPS


def _cuda_decode_workspace(device):
    key = str(device)
    if key not in _CUDA_DECODE_WS:
        _CUDA_DECODE_WS[key] = (torch.zeros(_CUDA_DECODE_WS_GROUPS * 1024, dtype=torch.float32, device=device),
                                torch.zeros(_CUDA_DECODE_WS_GROUPS * 16, dtype=torch.float32, device=device),
                                torch.zeros(4096, dtype=torch.int32, device=device))
    return _CUDA_DECODE_WS[key]


def _cuda_decode_run(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"].view(B * L, -1)
    dev = qkv.device
    ws_o, ws_l, counters = _cuda_decode_workspace(dev)
    groups = B * (HKV // 2)
    ncopy = 1 if groups >= 8 else 8
    out = torch.empty((B, HQ * 64), dtype=torch.bfloat16, device=dev)
    _CUDA_DECODE_MOD.decode_launch(qkv, data["cache_loc"].view(-1), data["k_cache"], data["v_cache"], data["page_table"],
                                   data["seq_lens"], data["k_scale"], data["v_scale"], ws_o, ws_l, counters, out,
                                   B, HKV, HQ, cfg["page_size"], 1, _CUDA_DECODE_CTAS_PER_SM * _SMS, 0, _CUDA_DECODE_SEGK,
                                   ncopy, float(cfg["qk_scale_factor"]) * float(cfg["sm_scale"]) * LOG2E, RMS_EPS,
                                   _CUDA_DECODE_STAGES, _CUDA_DECODE_PF2, 0)
    return out.view(B, L, HQ * 64)


if torch.cuda.is_available():
    try:
        _cuda_decode_build()
        _cuda_decode_workspace(torch.device("cuda", torch.cuda.current_device()))
        _CUDA_DECODE_OK = True
    except Exception as _e:  # noqa: BLE001
        print(f"[cuda-decode] build failed, Triton serves every shape: {{type(_e).__name__}}: {{str(_e)[:300]}}")
# ====================================================================================================
'''

DISPATCH = '''    if _CUDA_DECODE_OK and _cuda_decode_supported(cfg):
        return _cuda_decode_run(data)
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shell", default=str(HERE.parents[1] / "v030_verifymerge.py"))
    ap.add_argument("--kernel", default=str(HERE / "decode_kernel.cu"))
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--stages", type=int, default=2)   # box sweep Oct 30: 2 stages 124.3/237.6 us, 3 127.3/239.0, 4 128.0/240.4
    ap.add_argument("--segk", type=int, default=384)
    ap.add_argument("--ctas-per-sm", type=int, default=2)
    ap.add_argument("--min-batch", type=int, default=2)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--pf2", type=int, default=0, help="1: page ids two tiles ahead")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    shell = pathlib.Path(a.shell).read_text(encoding="utf-8")
    sys.path.insert(0, str(HERE.parent / "common"))
    import build as okc_build  # cuda/common/build.py: embed() inlines okc_portable.cuh into the string the variant carries
    src = okc_build.embed(pathlib.Path(a.kernel).read_text(encoding="utf-8"))
    assert "namespace okc {" in src and '#include "okc_portable.cuh"' not in src, "the header was not embedded"
    assert '"""' not in src, "the CUDA source must not contain a triple quote"
    name = pathlib.Path(a.out).stem
    shell_name = pathlib.Path(a.shell).stem
    # 1. the header: say what this variant is, keep the shell's docstring under it
    m = re.match(r'# okc: problem=muse_attention_decode\n"""', shell)
    assert m, "the shell must start with the okc header and a docstring"
    header = (f'# okc: problem=muse_attention_decode\n"""{name}: {shell_name} (the lead\'s Triton shell) plus the CUDA full-context '
              f'decode kernel (cuda/decode/decode_kernel.cu, the cuda-decode agent) embedded and built at import; full '
              f'q_len-1 steps at batch {a.min_batch} to {a.max_batch} run on it, every other shape and any build failure fall '
              f'through to the Triton path. Generated by cuda/decode/make_variant.py (stages {a.stages}, SEGK {a.segk}, '
              f'{a.ctas_per_sm} CTAs per SM).{(" " + a.note) if a.note else ""}\n\n')
    body = shell[m.end():]
    # 2. the module after the Triton imports
    anchor = "import triton.language as tl\n"
    assert anchor in body, "no Triton import line to anchor the module after"
    host = HOST.replace("{{", "{").replace("}}", "}")   # before the CUDA source goes in: it has braces of its own
    host = host.replace("{SRC}", src).replace("{STAGES}", str(a.stages)).replace("{SEGK}", str(a.segk)) \
        .replace("{CTAS_PER_SM}", str(a.ctas_per_sm)).replace("{MINB}", str(a.min_batch)).replace("{MAXB}", str(a.max_batch)).replace("{PF2}", str(a.pf2))
    # _SMS, LOG2E and RMS_EPS are the shell's module-level names, defined after the imports; the module is
    # appended after the shell's tunables block so they exist when it runs. Anchor: the first blank line after _SMS.
    sms = re.search(r"^_SMS = .*$", body, flags=re.M)
    assert sms, "the shell must define _SMS"
    insert_at = body.index("\n", sms.end()) + 1
    body = body[:insert_at] + host + body[insert_at:]
    # 3. the dispatch
    d_anchor = "fall through to the Triton path below for every other shape. ----\n"
    assert d_anchor in body, "no dispatch point in the shell"
    i = body.index(d_anchor) + len(d_anchor)
    body = body[:i] + DISPATCH + body[i:]
    pathlib.Path(a.out).write_text(header + body, encoding="utf-8", newline="\n")
    print(f"wrote {a.out}: {len(header + body)} characters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
