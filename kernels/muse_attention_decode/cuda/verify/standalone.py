# okc: problem=muse_attention_decode
"""The CUDA verify kernel on its own, for the box: full-attention q_len-8 steps go to cuda/verify
(verify_kernel.cu through load_inline); every other shape runs the judge's PyTorch starter
(kernels/muse_attention_decode/v000_template.py), slow and correct, so the harness's gate, bench and
sanitizer runs exercise only the CUDA path. Not a submission candidate: the integration variant copies
the Triton line's latest file and routes these shapes to the module."""
import importlib.util
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import cuda_verify  # noqa: E402

_TEMPLATE = None


def _template():
    global _TEMPLATE
    if _TEMPLATE is None:
        path = HERE.parent.parent / "v000_template.py"
        spec = importlib.util.spec_from_file_location("okc_v000_template", str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _TEMPLATE = mod
    return _TEMPLATE


cuda_verify.build()


def kernel_fn(data):
    if cuda_verify.supported(data):
        return cuda_verify.run(data)
    return _template().kernel_fn(data)
