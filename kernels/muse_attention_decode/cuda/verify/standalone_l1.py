# okc: problem=muse_attention_decode
"""standalone.py built with the page ids one tile ahead (OKC_IDLEAD 1) and the running row max, for the box's A/B.
Not a submission candidate; one process per build (the flags are process-wide)."""
import os
import pathlib
import sys

os.environ["OKC_VERIFY_FLAGS"] = "-DOKC_IDLEAD=1 -DOKC_LAZY_MAX=0"
HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from standalone import kernel_fn  # noqa: E402,F401
