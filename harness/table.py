"""A measure table or a batch bundle, run on the box instead of in a judge check. Runs INSIDE the
container (harness/remote.py starts it under the GPU lock):

    python -m harness.table <problem> <file.py> [--timeout 840] [--json out]

A measure file (tools/measure_wrap.py's output, kernels/<p>/vNNN_measure.py) or a bundle
(harness/batch.py's bNNN_*.py) does its work at import time and prints `[measure] ...` lines or a
`[batch] json {...}` line; a judge check returned those in its 16,000-character log tail, at the
price of a check. Here the file is imported the same way (the module name is `submission`, as the
judge's loader names it), with everything it prints kept in full, the batch JSON parsed when there
is one, and the time taken. The file's own kernel_fn is not run beyond what its block does.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import sys
import threading
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent


class Tee(io.TextIOBase):
    def __init__(self, *sinks):
        self.sinks = sinks

    def write(self, s):
        for k in self.sinks:
            k.write(s)
            k.flush()
        return len(s)

    def flush(self):
        for k in self.sinks:
            k.flush()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("file")
    ap.add_argument("--timeout", type=float, default=840, help="seconds before the import is abandoned (the judge allows 900 in all)")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    path = (WORK / a.file).resolve()
    sys.path.insert(0, str(path.parent))
    import torch
    buf = io.StringIO()
    res = {"problem": a.problem, "file": a.file, "gpu": torch.cuda.get_device_name(0), "ok": True}
    t0 = time.time()
    print(f"table {a.file} on {res['gpu']}: importing (its block runs now)", flush=True)
    timer = threading.Timer(a.timeout, lambda: (print(f"[table] TIMEOUT after {a.timeout} s", flush=True), sys.stdout.flush(), __import__('os')._exit(124)))
    timer.daemon = True
    timer.start()
    real_out = sys.stdout
    try:
        with contextlib.redirect_stdout(Tee(real_out, buf)):
            spec = importlib.util.spec_from_file_location("submission", str(path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            torch.cuda.synchronize()
    except BaseException as e:  # noqa: BLE001
        res.update(ok=False, error=f"{type(e).__name__}: {str(e)[:1500]}")
        print(f"[table] import FAILED: {res['error'][:400]}", flush=True)
    finally:
        timer.cancel()
    res["s"] = round(time.time() - t0, 1)
    out = buf.getvalue()
    res["output"] = out[-200000:]
    res["measure_lines"] = [l for l in out.splitlines() if l.startswith("[measure]")]
    try:
        from .batch import parse_log
        res["batch"] = parse_log(out)
    except Exception:
        res["batch"] = None
    print(f"[table] done in {res['s']} s: {len(res['measure_lines'])} [measure] lines" + (f", batch json with {len(res['batch'].get('variants', []))} variants" if res.get("batch") else ""), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
