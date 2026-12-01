# okc: problem=muse_attention_decode
"""standalone.py with a 3-stage ring (79 KB of shared memory per CTA) instead of 4, for the box's A/B. Not a
submission candidate."""
import os
import pathlib
import sys

os.environ["OKC_VERIFY_STAGES"] = "3"
HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from standalone import kernel_fn  # noqa: E402,F401
