"""Compose v065/v066/v067: current.py's v040 (the Triton shell + cuda-verify's full verify module) plus cuda-decode's
v050 full-decode module and dispatch, at 2, 3 and 4 cp.async stages. Two load_inline modules, disjoint names
(_CUDA_VERIFY_* and _CUDA_DECODE_*), disjoint shapes (q_len 8 full vs q_len 1 full).

    python tools/build_v065.py
"""
from pathlib import Path

K = Path(__file__).resolve().parents[1] / "kernels" / "muse_attention_decode"
v040 = (K / "v040_cudaverify.py").read_text(encoding="utf-8")
v050 = (K / "v050_cuda_decode.py").read_text(encoding="utf-8")

# cuda-decode's block: from the banner line before `_CUDA_DECODE_SRC = r"""` through the banner after its build try/except.
i_src = v050.index('_CUDA_DECODE_SRC = r"""')
i_start = v050.rfind("\n# ====", 0, i_src)
assert i_start != -1, "no banner before the decode block"
i_build = v050.index("        print(f\"[cuda-decode] build failed, Triton serves every shape:")
i_end = v050.index("\n# ====", i_build)
i_end = v050.index("\n", i_end + 1) + 1          # include the closing banner line
block = v050[i_start + 1:i_end]
assert "_CUDA_DECODE_STAGES = 2\n" in block and "def _cuda_decode_run(data):" in block and "_CUDA_DECODE_OK = True" in block
dispatch = "    if _CUDA_DECODE_OK and _cuda_decode_supported(cfg):\n        return _cuda_decode_run(data)\n"
assert v050.count(dispatch) == 1

anchor_mod = "_ROPE_TABLES = {}\n"
assert v040.count(anchor_mod) == 1 and v040.count("_CUDA_DECODE") == 0
anchor_disp = "    if _cuda_verify_takes(cfg):\n        return _cuda_verify_run(data)\n"
assert v040.count(anchor_disp) == 1

for ver, stages in ((65, 2), (66, 3), (67, 4)):
    blk = block.replace("_CUDA_DECODE_STAGES = 2\n", f"_CUDA_DECODE_STAGES = {stages}\n")
    out = v040.replace(anchor_mod, blk + "\n" + anchor_mod).replace(anchor_disp, anchor_disp + dispatch)
    first = out.index('"""') + 3
    title = (f"v0{ver}: v040 (the Triton shell with cuda-verify's sm_90a full verify kernel on batch >= 2) plus cuda-decode's "
             f"sm_90a full decode kernel (v050's module and dispatch, {stages} cp.async stages) for the full decode shapes; "
             "two load_inline modules, built at import.")
    out = out[:first] + title + "\n\n" + out[first:]
    path = K / f"v0{ver}_cuda_verify_decode_st{stages}.py"
    path.write_text(out, encoding="utf-8", newline="\n")
    print(f"wrote {path.name}: {len(out.splitlines())} lines")
