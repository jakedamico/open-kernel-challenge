"""The load_inline recipe for our sm_90a modules (cuda/common, PLAN.md). What it fixes:

- sm_90a only: an explicit -gencode in extra_cuda_cflags makes torch add no arch flags of its own, so nothing
  compiles for plain sm_90 (where wgmma, setmaxnreg and stmatrix do not assemble) and no environment variable is
  touched (the judge's static check rejects os.environ).
- The judge image's CuTe/CUTLASS headers on the include path (cutlass_include(): flashinfer's 4.5.0, else
  deep_gemm's 4.2.1, else tilelang's 4.1.0), so okc_hopper.cuh takes its CUTLASS backend; without them it falls
  back to inline PTX by itself.
- One module per source hash: a changed source is a new build, an unchanged one loads from torch's extension cache.
- Single-file submissions: embed(src) inlines `#include "okc_hopper.cuh"` (any relative path) so the kernel file
  and this header travel as one Python string; the submission file carries that string, not a path.

Cost in the image: about 40 s of nvcc for a module of this kind plus about 36 s of torch's host build, once per
process; the judge's 15 minutes include it.

    from build import load, embed
    mod = load("okc_verify", embed(open("verify_kernel.cu").read()), CPP_DECL, ["verify_launch"])
"""
from __future__ import annotations

import hashlib
import importlib.util
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
HEADER = HERE / "okc_hopper.cuh"
ARCH_FLAGS = ["-gencode=arch=compute_90a,code=sm_90a"]
BASE_FLAGS = ["-O3", "--expt-relaxed-constexpr"]
CUTLASS_CANDIDATES = (("flashinfer", "data/cutlass/include"), ("deep_gemm", "include"), ("tilelang", "3rdparty/cutlass/include"))


def cutlass_include() -> list[str]:
    """The first installed CuTe/CUTLASS include root that has the sm_90 GMMA atoms, as a list for
    extra_include_paths ([] when none: the header then uses its PTX backend)."""
    for pkg, sub in CUTLASS_CANDIDATES:
        spec = importlib.util.find_spec(pkg)
        if spec is None or not spec.submodule_search_locations:
            continue
        root = pathlib.Path(list(spec.submodule_search_locations)[0]) / sub
        if (root / "cute" / "arch" / "mma_sm90_gmma.hpp").exists() and (root / "cutlass" / "arch" / "barrier.h").exists():
            return [str(root)]
    return []


HEADERS = ("okc_hopper.cuh", "okc_portable.cuh")


def embed(src: str) -> str:
    """`src` with every `#include "...okc_hopper.cuh"` or `#include "...okc_portable.cuh"` line replaced by that
    header's text (each header once, recursively: okc_hopper.cuh includes okc_portable.cuh), so the result is one
    translation unit with no file dependency."""
    done = set()
    pattern = re.compile(r'^\s*#\s*include\s+"[^"\n]*(okc_hopper\.cuh|okc_portable\.cuh)"\s*$', re.M)

    def sub(m):
        name = m.group(1)
        if name in done:
            return ""
        done.add(name)
        text = (HERE / name).read_text(encoding="utf-8")
        text = pattern.sub(sub, text)
        return f"// ---- {name} (embedded by cuda/common/build.py) ----\n{text}\n// ---- end {name} ----"

    return pattern.sub(sub, src)


def module_name(stem: str, cuda_src: str, flags: list[str] = ()) -> str:
    return f"{stem}_{hashlib.sha1((cuda_src + ' '.join(flags)).encode('utf-8')).hexdigest()[:12]}"


def load(stem: str, cuda_src: str, cpp_decl: str, functions: list[str], extra_cuda_cflags: list[str] = (),
         verbose: bool = False, with_cutlass: bool = True):
    """torch.utils.cpp_extension.load_inline for sm_90a with the recipe above. `cpp_decl` declares the functions
    (torch::Tensor / int64_t / double arguments) that `cuda_src` defines; `functions` names those to bind."""
    from torch.utils.cpp_extension import load_inline
    include = cutlass_include() if with_cutlass else []
    flags = [*BASE_FLAGS, *ARCH_FLAGS, *extra_cuda_cflags]
    return load_inline(name=module_name(stem, cuda_src, flags + include), cpp_sources=cpp_decl, cuda_sources=cuda_src,
                       functions=list(functions), extra_cuda_cflags=flags, extra_include_paths=include, verbose=verbose)
