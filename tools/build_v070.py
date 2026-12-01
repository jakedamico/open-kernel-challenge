"""Compose v070: v065 (the shell + cuda-verify's v040 verify module + cuda-decode's full decode at 2 stages) with the
verify block replaced by cuda-verify's v042 (the run-max verify kernel). v042 differs from v040 only in its title and
that block, which runs from `CUDA_VERIFY = 1` to `def kernel_fn(data):`.

    python tools/build_v070.py
"""
from pathlib import Path

K = Path(__file__).resolve().parents[1] / "kernels" / "muse_attention_decode"
v065 = (K / "v065_cuda_verify_decode_st2.py").read_text(encoding="utf-8")
v042 = (K / "v042_cudaverify_runmax.py").read_text(encoding="utf-8")
START = "CUDA_VERIFY = 1               # 0 disables the CUDA path\n"
END = "\ndef kernel_fn(data):"


def block(src: str) -> tuple[int, int]:
    assert src.count(START) == 1 and src.count(END) == 1
    i = src.index(START)
    j = src.index(END)
    assert i < j
    return i, j


i5, j5 = block(v065)
i2, j2 = block(v042)
old, new = v065[i5:j5], v042[i2:j2]
assert "_cuda_verify_run" in old and "_cuda_verify_run" in new and "_CUDA_DECODE" not in old
out = v065[:i5] + new + v065[j5:]
first = out.index('"""') + 3
title = ("v070: v065 (the Triton shell with cuda-decode's full decode at 2 stages) with cuda-verify's v042 run-max full verify "
         "kernel in place of v040's; two load_inline modules built at import.")
out = out[:first] + title + "\n\n" + out[first:]
path = K / "v070_cuda_verify42_decode_st2.py"
path.write_text(out, encoding="utf-8", newline="\n")
print(f"wrote {path.name}: {len(out.splitlines())} lines (verify block {len(old.splitlines())} -> {len(new.splitlines())} lines)")
