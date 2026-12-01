# okc: problem=muse_attention_decode
"""standalone.py built with f16 QK accumulation (OKC_S16 1: the max, scale, exponential and the E4M3 pack on f16x2
pairs), for the box's A/B against the fp32-score build. Not a submission candidate; one process per build."""
import os
import pathlib
import sys

os.environ["OKC_VERIFY_FLAGS"] = "-DOKC_S16=1"
HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from standalone import kernel_fn  # noqa: E402,F401
