# okc: problem=muse_attention_decode
"""standalone.py built as the Oct 30 4 am kernel: page ids one tile ahead (OKC_IDLEAD 1) and the lazy softmax offset
(OKC_LAZY_MAX 1), for the box's A/B against the two changes. Not a submission candidate; one process per build."""
import os
import pathlib
import sys

os.environ["OKC_VERIFY_FLAGS"] = "-DOKC_IDLEAD=1 -DOKC_LAZY_MAX=1"
HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from standalone import kernel_fn  # noqa: E402,F401
