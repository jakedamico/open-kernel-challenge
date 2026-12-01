"""Builds every load_inline module a variant file embeds, the way the file builds it, and imports it: CPU only, in the
judge image, no GPU. Catches what sank v043 (an embedded module that compiles but fails to import, which the variant
swallows by falling back to Triton while the gate still passes). Reads the module strings with `ast` (nothing of the
variant runs), then calls load_inline with sm_90a, the image's CUTLASS include root and the declared functions.

    MSYS_NO_PATHCONV=1 docker run --rm -v "<repo>:/work" -w /work <image> \
        python kernels/muse_attention_decode/cuda/verify/import_check.py kernels/muse_attention_decode/v045_x.py

Prints one line per module: built and imported, with the functions found; exits non-zero on any failure.
"""
from __future__ import annotations

import ast
import hashlib
import pathlib
import re
import site
import sys
import time

# (source string, declaration string) pairs a variant may embed, by the names our generators use.
PAIRS = (("_CUDA_VERIFY_SRC", "_CUDA_VERIFY_DECL"), ("_CUDA_DECODE_SRC", "_CUDA_DECODE_CPP"))


def literals(path: pathlib.Path) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                out[node.targets[0].id] = node.value.value
    return out


def cutlass_include() -> list[str]:
    for sp in [*site.getsitepackages(), site.getusersitepackages()]:
        for pkg, sub in (("flashinfer", "data/cutlass/include"), ("deep_gemm", "include"), ("tilelang", "3rdparty/cutlass/include")):
            root = pathlib.Path(sp) / pkg / sub
            if (root / "cute" / "arch" / "mma_sm90_gmma.hpp").exists():
                return [str(root)]
    return []


def main(path: str) -> int:
    from torch.utils.cpp_extension import load_inline
    lit = literals(pathlib.Path(path))
    bad = 0
    for src_name, decl_name in PAIRS:
        if src_name not in lit:
            continue
        src, decl = lit[src_name], lit.get(decl_name, "")
        decl = decl.replace("__CUDA_DECL__", "")
        funcs = re.findall(r"^\s*(?:void|int64_t|bool|double|torch::Tensor)\s+(\w+)\s*\(", decl, re.M)
        name = "okc_import_check_" + hashlib.sha1((src + decl).encode("utf-8")).hexdigest()[:12]
        t0 = time.time()
        try:
            mod = load_inline(name=name, cpp_sources=decl, cuda_sources=src, functions=funcs,
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
                              extra_include_paths=cutlass_include(), verbose=False)
            missing = [f for f in funcs if not hasattr(mod, f)]
            status = "FAIL missing " + ",".join(missing) if missing else "ok"
            bad += bool(missing)
        except Exception as e:  # noqa: BLE001
            status = f"FAIL {type(e).__name__}: {str(e).strip().splitlines()[-1][:300]}"
            bad += 1
        print(f"{src_name}: {status}; functions {funcs}; {time.time() - t0:.0f} s", flush=True)
    if not any(s in lit for s, _ in PAIRS):
        print("no embedded module found")
        return 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
