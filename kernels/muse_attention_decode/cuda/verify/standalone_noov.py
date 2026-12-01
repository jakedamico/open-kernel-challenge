# okc: problem=muse_attention_decode
"""standalone.py built with the in-warpgroup overlaps off (OKC_QKNEXT 0: nothing in flight across the tile edge;
OKC_PVSPLIT 0: both PV halves after the whole softmax), for the box's A/B. Not a submission candidate; one process
per build."""
import os
import pathlib
import sys

os.environ["OKC_VERIFY_FLAGS"] = "-DOKC_QKNEXT=0 -DOKC_PVSPLIT=0"
HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from standalone import kernel_fn  # noqa: E402,F401
