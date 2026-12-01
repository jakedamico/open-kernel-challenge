"""The harness for the Muse Spark Open Kernel Challenge: a ladder of rungs in front of the judge.

    lint   rung 0  a static read against the judge's rejection list (seconds, anywhere)
    gate   rung 1  the judge's own correctness checks, run in the pinned image on the local GPU
    bench  rung 2  a replica of the judge's timing, locally (the 5070) or on the box (an H100, --where box)
    check  rung 3  the official judge, off the board: 20 a day per problem
    submit rung 4  the official judge, on the board: 10 a day per problem, through the promote gate

See CLAUDE.md at the repo root for the loop; `python -m harness --help` for the commands.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBLEMS = ["muse_bf16_proj", "muse_attention_decode", "muse_moe_w4a16", "muse_decode_layer", "muse_prefill_layer"]
# The judge's image, pinned by digest: the amd64 manifest of lmsysorg/sglang:dev-muse-spark-open on
# Oct 29 2026 (23.9 GB compressed). OKC_IMAGE in .env overrides it.
IMAGE = "lmsysorg/sglang@sha256:a0ae9cefecc0fb68e74a6f3b7f338eb80a53e3e6df4637ec2f024abc5fec07af"
