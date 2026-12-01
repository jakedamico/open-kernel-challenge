"""The experiment ledger.

experiments.jsonl at the repo root holds one line per run on any rung (gate, bench, check,
submit), and runs/<id>/ holds that run's artifacts: the kernel file as it was, the judge's job
JSON or the bench JSON, the log tail. A run is written when it STARTS (with its hypothesis and
predicted speedup) and written again when it ends (the same id, with the verdict), so an
interrupted run still leaves a trace; readers keep the last line per id.

Why a prediction before every run: other entrants found model-made performance predictions off
by 1.5 to 2x. Scoring predictions against results is how the loop learns where its model of the
H200 is wrong.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

from . import ROOT

LEDGER = ROOT / "experiments.jsonl"
RUNS = ROOT / "runs"


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def new_id(rung: str, problem: str) -> str:
    """Unique even for several runs opened in the same second (a batch's kernels): -2, -3, ..."""
    base = time.strftime("%Y%m%d-%H%M%S") + "-" + rung + "-" + problem.replace("muse_", "")
    rid, n = base, 1
    while (RUNS / rid).exists():
        n += 1
        rid = f"{base}-{n}"
    return rid


def append(entry: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    d = RUNS / entry["id"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "entry.json").write_text(json.dumps(entry, indent=1, ensure_ascii=False), encoding="utf-8")


def open_run(rung: str, problem: str, kernel, why: str | None = None, expect: float | None = None,
             **extra) -> dict:
    """Record a run before it starts; copy the kernel file into runs/<id>/."""
    entry = {"id": new_id(rung, problem), "ts": time.time(), "when": time.strftime("%Y-%m-%d %H:%M:%S"),
             "rung": rung, "problem": problem, "kernel": rel(kernel), "sha256": sha256(kernel),
             "why": why, "expect": expect, "status": "started"}
    entry.update(extra)
    d = RUNS / entry["id"]
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(kernel, d / Path(kernel).name)
    append(entry)
    return entry


def close_run(entry: dict, **fields) -> dict:
    entry.update(fields)
    entry["done_ts"] = time.time()
    append(entry)
    return entry


def artifact(entry: dict, name: str, content) -> Path:
    """Save a run artifact (a dict as JSON, else text) under runs/<id>/."""
    d = RUNS / entry["id"]
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    if isinstance(content, (dict, list)):
        p.write_text(json.dumps(content, indent=1, ensure_ascii=False), encoding="utf-8")
    else:
        p.write_text(str(content), encoding="utf-8")
    return p


def entries(problem: str | None = None, rung: str | None = None) -> list[dict]:
    """Every run, last version per id, oldest first."""
    if not LEDGER.exists():
        return []
    last: dict[str, dict] = {}
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        e = json.loads(line)
        last[e["id"]] = e
    out = list(last.values())
    if problem:
        out = [e for e in out if e.get("problem") == problem]
    if rung:
        out = [e for e in out if e.get("rung") == rung]
    return out


def best(problem: str, rung: str = "submit") -> dict | None:
    """Our best finished run on a rung for a problem, by speedup."""
    done = [e for e in entries(problem, rung) if e.get("status") == "done" and e.get("speedup")]
    return max(done, key=lambda e: e["speedup"]) if done else None


def find(problem: str, sha: str, rung: str) -> dict | None:
    """The latest run of this exact code on a rung, preferring a finished one: a later duplicate or
    queued row for the same bytes must not shadow a finished result (Oct 29: v021's clean check
    passed at 1.40x, a resend 30 s later was recorded as a duplicate, and the promote gate saw
    only the duplicate)."""
    same = [e for e in entries(problem, rung) if e.get("sha256") == sha]
    done = [e for e in same if e.get("status") == "done" and e.get("speedup") is not None]
    return (done or same)[-1] if same else None
