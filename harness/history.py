"""Observability: what every run claimed and measured, in one view an agent can read in a minute.

    python -m harness history [problem] [--top 40] [--json] [--write]

Reads the ledger (experiments.jsonl, last line per id) and fills in what it lacks from the run's
artifacts (runs/<id>/job.json for a judge run's per-case records, batch.json for a batch's
variants), then prints:

  1. where we stand: today's judge usage, the best scored and checked numbers, the board marks
  2. the kernels: one row per file, its latest result on each rung and its prediction vs measurement
  3. the runs, newest first: rung, where, kernel, result, expect, hypothesis; a batch's variants under it
  4. predictions: measured over predicted for every run that had both, and their geometric mean
  5. where the artifacts are

--write puts the same view in data/history/<problem>.md (every judge run, gate and bench refreshes
it), so a session can read the file instead of running anything. The job summary used by the CLI
(summarize_job) lives here: the judge's job JSON is nested and its first `message` is a CASE's,
not an error, so the fields are read from their known places, with a nested search only as a
fallback for shapes we have not seen.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import sys
from pathlib import Path

from . import PROBLEMS, ROOT
from . import ledger

HISTORY = ROOT / "data" / "history"


# ---- a judge job, read right ----
def find_key(obj, names: tuple[str, ...]):
    """First value under any of `names`, searching nested dicts and lists (a fallback for unknown shapes)."""
    if isinstance(obj, dict):
        for n in names:
            if n in obj and obj[n] is not None:
                return obj[n]
        for v in obj.values():
            r = find_key(v, names)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, names)
            if r is not None:
                return r
    return None


def case_label(case: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in case.items() if k not in ("seed", "load", "weight", "repeats"))


def summarize_job(j: dict) -> dict:
    """The judge's job JSON as flat fields: status, job_id, passed, tests (passed/total), failed
    (the failing cases), speedup, ci, score_us, error (the judge's own error only), rejected and
    flagged (its static checks), log_tail, profile, records."""
    r = j.get("result") if isinstance(j.get("result"), dict) else {}
    s = {"status": j.get("status"), "job_id": j.get("job_id") or j.get("id"), "mode": j.get("mode")}
    s["passed"] = r.get("passed")
    s["speedup"] = r.get("speedup") if r else find_key(j, ("speedup",))
    s["ci"] = r.get("speedup_ci") if r else find_key(j, ("interval", "ci", "confidence_interval"))
    s["score_us"] = r.get("score_us")
    s["gpu"] = r.get("gpu")
    s["returncode"] = r.get("returncode")
    err = r.get("error") if r else None
    if err is None and j.get("error"):
        err = j["error"]
    s["error"] = err
    checks = r.get("checks") or {}
    s["rejected"], s["flagged"] = checks.get("rejected") or [], checks.get("flagged") or []
    records = r.get("records") or []
    tests = [x for x in records if x.get("event", "test") == "test"]
    if tests:
        failed = [x for x in tests if x.get("status") != "pass"]
        s["tests"] = f"{len(tests) - len(failed)}/{len(tests)}"
        s["failed"] = [{"index": x.get("index"), "case": case_label(x.get("case") or {}), "message": str(x.get("message", ""))[:160]} for x in failed]
    others = [x for x in records if x.get("event", "test") != "test"]
    if others:
        s["records"] = others
    if r.get("log_tail"):
        s["log_tail"] = r["log_tail"]
    if r.get("profile") or find_key(j, ("profile",)):
        s["profile"] = r.get("profile") or find_key(j, ("profile",))
    return s


# ---- the ledger, filled in ----
def short_gpu(g) -> str:
    g = str(g or "")
    return "5070" if "5070" in g else "H200" if "H200" in g else "H100" if "H100" in g else g[:12]


def version_key(kernel: str):
    m = re.match(r"([a-z])(\d+)", Path(kernel).stem)
    return (m.group(1), int(m.group(2))) if m else ("z", 0)


def enrich(e: dict) -> dict:
    """A check or submit entry without per-case fields (written before summarize_job read them)
    gets them from its job.json; a batch check gets its variants from batch.json."""
    d = ledger.RUNS / e["id"]
    if e["rung"] in ("check", "submit") and "tests" not in e and (d / "job.json").exists():
        try:
            s = summarize_job(json.loads((d / "job.json").read_text(encoding="utf-8")))
            for k in ("tests", "failed", "passed", "rejected", "gpu"):
                if s.get(k) not in (None, []):
                    e[k] = s[k]
            if s.get("error") and e.get("error") and e["error"] != s["error"]:
                e["error"] = s["error"]
            elif not s.get("error") and e.get("error") and "tests" in e:
                e["error"] = None  # the old summarizer took a case's message for an error
        except (OSError, json.JSONDecodeError):
            pass
    if e["rung"] == "check" and e.get("batch") is None and (d / "batch.json").exists():
        try:
            e["batch"] = json.loads((d / "batch.json").read_text(encoding="utf-8")).get("variants")
        except (OSError, json.JSONDecodeError):
            pass
    return e


def load(problem: str | None) -> list[dict]:
    return [enrich(e) for e in ledger.entries(problem)]


def result_text(e: dict) -> str:
    """One run's outcome in a few words."""
    r = e["rung"]
    if e.get("status") in ("refused", "started", "queued"):
        return e["status"] + (f": {str(e.get('error'))[:60]}" if e.get("error") else "")
    if r == "gate":
        return f"{e.get('passed', '?')}/{e.get('cases', '?')} cases" + (" +graph" if e.get("graph_ok") else " graph FAIL" if e.get("graph_ok") is False else "")
    if r == "bench":
        if e.get("speedup"):
            return f"{e['speedup']:.4f}x [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}] vs {Path(str(e.get('baseline', '?'))).stem}"
        return f"{e['time_us']:.0f} us" if e.get("time_us") else "failed"
    if r == "try":
        parts = [e.get("mode", "quick")]
        if e.get("speedup"):
            parts.append(f"{e['speedup']:.4f}x [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]" + (f" over {e['shapes_timed']} shapes" if e.get("shapes_timed") not in (None, 12) else ""))
        if e.get("tests"):
            parts.append(f"tests {e['tests']}")
        if e.get("error"):
            parts.append(str(e["error"])[:60])
        return " ".join(parts) + ("" if e.get("status") == "done" else " FAILED")
    if r == "profile":
        return f"shape {e.get('shape')}: {e.get('launches')} launches, {e.get('kernel_time_us')} us, DRAM {e.get('dram_pct')}%" if e.get("status") == "done" else "failed"
    if r == "sanitize":
        return f"{e.get('sanitizer') or 'no summary'}; {e.get('passed', '?')}/{e.get('cases', '?')} cases"
    if r == "table":
        vs = e.get("batch")
        if isinstance(vs, list):
            ok = [v for v in vs if v.get("ok")]
            best = max((v for v in ok if v.get("speedup")), key=lambda v: v["speedup"], default=None)
            return f"batch {len(ok)}/{len(vs)} pass" + (f", best {best['speedup']:.4f}x {best['name']}" if best else "")
        return f"{e.get('measure_lines', 0)} [measure] lines" + ("" if e.get("status") == "done" else " FAILED")
    parts = []
    if e.get("tests"):
        parts.append(f"tests {e['tests']}")
    if e.get("speedup"):
        ci = e.get("ci") or [e["speedup"], e["speedup"]]
        parts.append(f"{e['speedup']:.4f}x [{ci[0]:.3f}, {ci[1]:.3f}]")
    if e.get("rejected"):
        parts.append("REJECTED " + "; ".join(map(str, e["rejected"]))[:80])
    if isinstance(e.get("batch"), list):
        vs = e["batch"]
        ok = [v for v in vs if v.get("ok")]
        best = max((v for v in ok if v.get("speedup")), key=lambda v: v["speedup"], default=None)
        parts.append(f"batch {len(ok)}/{len(vs)} pass" + (f", best {best['speedup']:.4f}x {best['name']}" if best else ""))
    elif e.get("batch") is None and e["rung"] == "check" and e.get("kernel", "").split("/")[-1].startswith("b"):
        parts.append("batch: no result line")
    if not parts and e.get("error"):
        parts.append(str(e["error"])[:80])
    return "; ".join(parts) or e.get("status", "?")


def prediction(e: dict):
    if e.get("expect") and e.get("speedup"):
        try:
            return float(e["speedup"]) / float(e["expect"])
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    return None


# ---- the view ----
def today_utc(ts: float) -> bool:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).date() == dt.datetime.now(dt.timezone.utc).date()


def board_marks(problem: str) -> tuple[str, dict]:
    snaps = sorted((ROOT / "data" / "boards").glob("*.json"))
    if not snaps:
        return "", {}
    d = json.loads(snaps[-1].read_text(encoding="utf-8"))
    return d.get("date", snaps[-1].stem), (d.get("problems", {}).get(problem) or {}).get("speedup_at_rank", {})


def render(problem: str, entries: list[dict], top: int) -> str:
    out = []
    done = [e for e in entries if e.get("status") == "done"]
    checks_today = [e for e in entries if e["rung"] == "check" and today_utc(e["ts"]) and e.get("status") != "refused"]
    subs_today = [e for e in entries if e["rung"] == "submit" and today_utc(e["ts"]) and e.get("status") != "refused"]
    best_sub = ledger.best(problem, "submit")
    best_chk = max((e for e in done if e["rung"] == "check" and e.get("speedup")), key=lambda e: e["speedup"], default=None)
    date, marks = board_marks(problem)
    now = dt.datetime.now()
    reset = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0).astimezone()
    out.append(f"# {problem}: history as of {now:%Y-%m-%d %H:%M} local\n")
    out.append(f"- Judge today (UTC day, resets {reset:%H:%M} local): {len(checks_today)} of 20 checks, {len(subs_today)} of 10 scored runs sent"
               " (`python -m harness limits` is the judge's own count)")
    out.append(f"- Best scored run: " + (f"{best_sub['speedup']:.4f}x {best_sub['kernel']} ({best_sub['id']})" if best_sub else "none yet"))
    out.append(f"- Best passing check: " + (f"{best_chk['speedup']:.4f}x {best_chk['kernel']} ({best_chk['id']})" if best_chk else "none: no kernel has passed the judge's tests on the H200 yet"))
    if marks:
        out.append(f"- Board {date}: " + ", ".join(f"rank {r} at {x}x" for r, x in marks.items()))
    out.append(f"- Runs in the ledger: {len(entries)} ({sum(1 for e in entries if e['rung'] == 'gate')} gate, {sum(1 for e in entries if e['rung'] == 'bench')} bench, "
               f"{sum(1 for e in entries if e['rung'] == 'check')} check, {sum(1 for e in entries if e['rung'] == 'submit')} submit)\n")

    out.append("## Kernels: the latest result on each rung\n")
    out.append("| kernel | gate | bench | check | submit | predicted → measured |")
    out.append("|---|---|---|---|---|---|")
    kernels = sorted({e["kernel"] for e in entries}, key=version_key)
    for k in kernels:
        row = {"gate": "", "bench": "", "check": "", "submit": ""}
        pred = ""
        for e in [x for x in entries if x["kernel"] == k and x.get("status") not in ("refused",)]:
            if e["rung"] in row:
                row[e["rung"]] = result_text(e) + (f" ({short_gpu(e.get('gpu'))})" if e.get("gpu") and e["rung"] != "check" else "")
            p = prediction(e)
            if p is not None:
                pred = f"{e['expect']} → {float(e['speedup']):.3f} ({p:.2f}x) on {e['rung']}"
        out.append(f"| {Path(k).stem} | {row['gate']} | {row['bench']} | {row['check']} | {row['submit']} | {pred} |")
    out.append("")

    out.append(f"## Runs, newest first (last {top} of {len(entries)})\n")
    out.append("| when | rung | where | kernel | result | expect | hypothesis |")
    out.append("|---|---|---|---|---|---|---|")
    for e in sorted(entries, key=lambda e: e["ts"], reverse=True)[:top]:
        where = short_gpu(e.get("gpu")) or ("judge" if e["rung"] in ("check", "submit") else e.get("where", ""))
        why = (e.get("why") or "").replace("|", "/").replace("\n", " ")
        out.append(f"| {e['when'][5:16]} | {e['rung']} | {where} | {Path(e['kernel']).stem} | {result_text(e).replace('|', '/')} | {e.get('expect') or ''} | {why[:110]} |")
        for v in (e["batch"] if isinstance(e.get("batch"), list) else [])[:40]:
            num = (f"{v['speedup']:.4f}x [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]" if v.get("speedup") else f"{v['time_us']:.0f} us" if v.get("time_us") else "not timed")
            out.append(f"| | | | ↳ {v['name']} | {'ok' if v.get('ok') else 'FAIL'} {v.get('cases', '')} {num} {v.get('note', '')} | | |")
        for f in (e.get("failed") or [])[:6]:
            out.append(f"| | | | ↳ test[{f['index']}] | FAIL {f['case']}: {f['message'][:90].replace('|', '/')} | | |")
    out.append("")

    scored = [(e, prediction(e)) for e in entries if prediction(e) is not None]
    out.append("## Predictions: measured over predicted\n")
    if scored:
        sane = [p for _, p in scored if 0.1 <= p <= 10]  # a placeholder prediction against the starter reads 100x; not a miss
        gm = math.exp(sum(math.log(p) for p in sane) / len(sane)) if sane else float("nan")
        out.append(f"{len(scored)} runs; geometric mean {gm:.2f}x of the prediction over the {len(sane)} within 0.1 to 10x "
                   "(other entrants: off by 1.5 to 2x).\n")
        for e, p in scored:
            out.append(f"- {e['id']}: expected {e['expect']}, measured {float(e['speedup']):.4f} ({p:.2f}x) on {e['rung']} {short_gpu(e.get('gpu')) or ''}")
    else:
        out.append("No run has both a prediction and a measured speedup yet.")
    out.append("")
    out.append("## Where things are\n")
    out.append("- `experiments.jsonl`: one line per run start and end; `runs/<id>/`: the kernel as sent, `entry.json`, and for a judge run "
               "`job.json` (the judge's JSON: per-case records, machine, evaluator hashes), `log_tail.txt` (what the file printed), "
               "`profile.txt` (where the time goes, after a pass); for a bench `bench.json`; for a batch check `batch.json` (every variant).")
    out.append("- `python -m harness status <job>` re-reads a judge job; `jobs` lists them; `ledger` the raw rows; `limits` today's caps.")
    out.append("- `data/boards/<date>.json`: board marks by rank; `data/history/<problem>.md`: this view, refreshed by every run.")
    return "\n".join(out) + "\n"


def write(problem: str) -> Path:
    HISTORY.mkdir(parents=True, exist_ok=True)
    p = HISTORY / f"{problem}.md"
    p.write_text(render(problem, load(problem), top=60), encoding="utf-8", newline="\n")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="what every run claimed and measured")
    ap.add_argument("problem", nargs="?")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--json", action="store_true", help="the filled-in ledger rows as JSON")
    ap.add_argument("--write", action="store_true", help="write data/history/<problem>.md (all problems with runs when no problem is given)")
    a = ap.parse_args(argv)
    problems = [a.problem] if a.problem else [p for p in PROBLEMS if ledger.entries(p)]
    if a.json:
        print(json.dumps({p: load(p) for p in problems}, indent=1, ensure_ascii=False, default=str))
        return 0
    for p in problems:
        if a.write:
            print(f"wrote {write(p).relative_to(ROOT).as_posix()}")
        else:
            sys.stdout.write(render(p, load(p), a.top))
    if not problems:
        print("empty ledger")
    return 0


if __name__ == "__main__":
    sys.exit(main())
