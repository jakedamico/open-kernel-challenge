# okc: problem=muse_attention_decode
"""standalone.py with the flat partition (mode 1: 264 CTAs sharing the batch's keys equally, segments may cross
requests) instead of per-request splits, for the box's A/B. Not a submission candidate."""
import os
import pathlib
import sys

os.environ["OKC_VERIFY_MODE"] = "1"
HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from standalone import kernel_fn  # noqa: E402,F401
