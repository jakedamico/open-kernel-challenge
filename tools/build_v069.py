"""Compose v069: v065 (the shell + cuda-verify's full verify + cuda-decode's full decode at 2 stages) plus v063's split-KV
CUDA sliding decode step, routed only below 32 (request, KV head) groups (b1 and b16, where it beat the Triton path on
the box: 9.5 / 14.1 us against 10.9 / 15.7; b32 stays on Triton, 20.9 against 24.1). Three load_inline modules.

    python tools/build_v069.py
"""
from pathlib import Path

K = Path(__file__).resolve().parents[1] / "kernels" / "muse_attention_decode"
v065 = (K / "v065_cuda_verify_decode_st2.py").read_text(encoding="utf-8")
v063 = (K / "v063_cuda_split3.py").read_text(encoding="utf-8")

start_mark = "# ---- our own sm_90a split-KV sliding decode step (kernels/muse_attention_decode/cuda/batch1/sliding_split.cu) ----\n"
end_mark = "\n_cuda_build()\n"
i = v063.index(start_mark)
j = v063.index(end_mark, i) + len(end_mark)
block = v063[i:j]
assert "def _cuda_sliding_ok(cfg) -> bool:" in block and "_CUDA_MOD = load_inline(" in block
old_ok = '''        and cfg["batch"] * cfg["num_kv_heads"] <= _CUDA_GROUPS\n'''
assert block.count(old_ok) == 1
block = block.replace(old_ok, '''        and cfg["batch"] * cfg["num_kv_heads"] < CUDA_SLIDING_MAX_GROUPS\n''')
block = block.replace("CUDA_SLIDING = 1          # 0 keeps every sliding decode shape on the Triton path\n",
                      "CUDA_SLIDING = 1          # 0 keeps every sliding decode shape on the Triton path\n"
                      "CUDA_SLIDING_MAX_GROUPS = 32   # the CUDA step serves sliding decode below this many (request, KV head) groups (b1, b16); b32 stays on Triton\n", 1)
assert "CUDA_SLIDING_MAX_GROUPS = 32" in block
dispatch = "    if _cuda_sliding_ok(cfg):\n        return _cuda_sliding_step(data)\n"
assert v063.count(dispatch) == 1

anchor_mod = "_ROPE_TABLES = {}\n"
assert v065.count(anchor_mod) == 1 and "_cuda_sliding_ok" not in v065
anchor_disp = "    if _CUDA_DECODE_OK and _cuda_decode_supported(cfg):\n        return _cuda_decode_run(data)\n"
assert v065.count(anchor_disp) == 1
out = v065.replace(anchor_mod, block + "\n" + anchor_mod).replace(anchor_disp, anchor_disp + dispatch)
first = out.index('"""') + 3
title = ("v069: v065 (the Triton shell with cuda-verify's full verify and cuda-decode's full decode at 2 stages) plus the lead's "
         "split-KV CUDA sliding decode step for sliding decode below 32 groups (b1, b16); three load_inline modules built at import.")
out = out[:first] + title + "\n\n" + out[first:]
path = K / "v069_cuda_all.py"
path.write_text(out, encoding="utf-8", newline="\n")
print(f"wrote {path.name}: {len(out.splitlines())} lines")
