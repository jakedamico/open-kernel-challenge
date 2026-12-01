# okc: problem=muse_attention_decode
"""standalone.py built with the lazy softmax offset (OKC_LAZY_MAX 1: first-tile offset, packed-byte overflow check,
recompute) and page ids two tiles ahead, for the box's A/B. Not a submission candidate; one process per build."""
import os
import pathlib
import sys

os.environ["OKC_VERIFY_FLAGS"] = "-DOKC_IDLEAD=2 -DOKC_LAZY_MAX=1"
HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from standalone import kernel_fn  # noqa: E402,F401
