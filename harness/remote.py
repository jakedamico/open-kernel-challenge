"""The GPU host's side of a box run: harness jobs one after another in the long-lived container, so
the image load and the compile caches are paid once. harness/box.py starts it with
`docker exec okc python -m harness.remote <rung> <problem> <kernels...> [-- args]`; the local
container runs it the same way:

    python -m harness run -- python -m harness.remote bench muse_attention_decode kernels/<p>/a.py kernels/<p>/b.py -- --reps 6

Rungs: bench (every kernel in one process: one input generation and one baseline capture per
shape serve them all), gate (one process per kernel), table (import a measure file or batch bundle
and keep what it prints), sanitize (compute-sanitizer memcheck around the gate), profile (ncu
around harness/profile.py), sass (tools/sass_check.py, no GPU). A job's output streams through as
it runs and the run ends with one `[remote] json {...}` line holding every job's exit code, log
and JSON, which harness/box.py files in the ledger.

The GPU lock (PLAN.md, Rules): timing jobs hold /work/runs/.gpu-lock exclusively and QUEUE behind
each other, printing who holds it and for how long while they wait. table and profile take it here
for the whole job; bench takes it itself once its kernels are loaded and built (harness/bench.py),
and the warm worker only around a trial's timing, so compiles never hold the GPU; gate, sanitize
and sass do not take it. OKC_SESSION names the holder.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
RUNS = WORK / "runs"
LOCK = RUNS / ".gpu-lock"          # the holder's name and start, for people and `box status`
LOCK_FILE = RUNS / ".gpu-lock.flock"  # what flock(2) holds
TIMING = {"table", "profile"}  # bench takes the lock itself after its setup (harness/bench.py); the worker likewise for try
RESULT_MARK = "[remote] json "


def who() -> str:
    return os.environ.get("OKC_SESSION") or f"pid {os.getpid()}"


class gpu_lock:
    """`with gpu_lock('bench v021'):` waits for the box GPU's timing lock, printing the holder."""

    def __init__(self, what: str, quiet_s: float = 5.0):
        self.what, self.quiet_s, self.fh = what, quiet_s, None

    def __enter__(self):
        import fcntl
        RUNS.mkdir(parents=True, exist_ok=True)
        self.fh = open(LOCK_FILE, "a+")
        t0, last = time.time(), 0.0
        while True:
            try:
                fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.time() - last >= self.quiet_s:
                    holder = LOCK.read_text().strip() if LOCK.exists() else "someone"
                    print(f"[lock] waiting {int(time.time() - t0)} s for the GPU: held by {holder}", flush=True)
                    last = time.time()
                time.sleep(1.0)
        self.t0 = time.time()
        LOCK.write_text(f"{who()}: {self.what} since {time.strftime('%H:%M:%S UTC', time.gmtime())} pid {os.getpid()} t {int(time.time())}\n")
        if t0 != self.t0 and self.t0 - t0 > 1:
            print(f"[lock] acquired after {self.t0 - t0:.0f} s", flush=True)
        return self

    def __exit__(self, *exc):
        import fcntl
        try:
            LOCK.unlink()
        except FileNotFoundError:
            pass
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()
        print(f"[lock] released after {time.time() - self.t0:.0f} s", flush=True)


def lock_holder() -> str | None:
    return LOCK.read_text().strip() if LOCK.exists() else None


def jobs_for(rung: str, problem: str, kernels: list[str], extra: list[str]) -> list[list[str]]:
    if rung == "bench":
        return [["bench", problem, *kernels, *extra]]
    if rung in ("gate", "sanitize", "profile"):
        return [[rung, problem, k, *extra] for k in kernels]
    if rung == "table":
        return [["table", problem, k, *extra] for k in kernels]
    if rung == "sass":
        return [["sass", problem, k, *extra] for k in kernels]
    raise ValueError(f"unknown rung {rung!r}: bench, gate, table, sanitize, profile or sass")


def command(job: list[str], out: Path) -> list[str]:
    """The process a job runs: a harness module, or a tool wrapped in its instrument."""
    module, problem, *args = job
    py = sys.executable
    if module == "sanitize":
        # memcheck around the judge's tests; CUDA graphs off (the sanitizer serializes them anyway).
        return ["compute-sanitizer", "--tool", "memcheck", "--print-limit", "40", "--error-exitcode", "3",
                py, "-m", "harness.gate", problem, *args, "--graph", "none", "--json", str(out)]
    if module == "sass":
        return [py, "tools/sass_check.py", *args]
    return [py, "-m", f"harness.{module}", problem, *args, "--json", str(out)]


def run_job(job: list[str], n: int = 0) -> dict:
    module = job[0]
    out = Path(f"/tmp/okc-job-{n}.json")
    out.unlink(missing_ok=True)
    cmd = command(job, out)
    t0 = time.time()
    lines: list[str] = []
    print(f"[remote] job {n}: {' '.join(job[:3])}" + (" ..." if len(job) > 3 else ""), flush=True)
    # A job longer than the judge's whole 15-minute budget is a hung kernel holding the GPU for everyone:
    # kill it (OKC_JOB_TIMEOUT seconds, default 900; 0 disables).
    limit = float(os.environ.get("OKC_JOB_TIMEOUT", "900") or 0)
    p = subprocess.Popen(cmd, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace",
                         start_new_session=True)
    timed_out = []
    if limit > 0:
        import signal
        import threading

        def reaper():
            timed_out.append(True)
            print(f"[remote] TIMEOUT: {module} ran past {limit:.0f} s; killing it (a hung kernel? OKC_JOB_TIMEOUT raises the limit)", flush=True)
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        timer = threading.Timer(limit, reaper)
        timer.daemon = True
        timer.start()
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = p.wait()
    if limit > 0:
        timer.cancel()
    if timed_out:
        rc = rc or 124
    result = None
    if out.exists():
        try:
            result = json.loads(out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            result = None
    r = {"job": job, "returncode": rc, "log": "".join(lines)[-30000:], "result": result, "s": round(time.time() - t0, 1)}
    if module == "sanitize":
        summary = [l.strip() for l in lines if l.startswith("=========") and ("ERROR SUMMARY" in l or "Invalid" in l or "Program hit" in l)]
        r["sanitizer"] = {"summary": next((l for l in summary if "ERROR SUMMARY" in l), None), "errors": summary[:40]}
    return r


def run_jobs(jobs: list[list[str]]) -> list[dict]:
    rs = []
    for n, job in enumerate(jobs):
        if job[0] in TIMING:
            with gpu_lock(" ".join(Path(x).name if "/" in x else x for x in job[:3])):
                rs.append(run_job(job, n))
        else:
            rs.append(run_job(job, n))
    return rs


def processes() -> list[dict]:
    out = subprocess.run(["ps", "-eo", "pid,ppid,etimes,args"], capture_output=True, text=True).stdout.splitlines()[1:]
    rows = []
    for line in out:
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[0].isdigit():
            rows.append({"pid": int(parts[0]), "ppid": int(parts[1]), "s": int(parts[2]), "args": parts[3]})
    return rows


def kill_jobs(patterns: list[str], min_age: float = 0.0) -> int:
    """`python -m harness.remote kill - [pattern...] [--min-age S]`: SIGKILL one hung job on the box and its
    descendants, then report the lock. With no pattern, the job is the GPU lock holder's, by the pid the lock
    records (an older lock without a pid falls back to matching the rung and file name, and refuses if that
    matches more than one job). With patterns, the processes whose command line holds every pattern, which
    must all belong to ONE job. --min-age refuses a holder younger than S seconds. The worker pool is never
    matched (use `harness.worker stop`); a trial holding the lock is a worker child, killed by its pid and
    replaced by the pool."""
    import re
    import signal
    holder = lock_holder()
    procs = processes()
    me = os.getpid()
    age = None
    if holder:
        m = re.search(r"\bt (\d+)$", holder)
        age = time.time() - int(m.group(1)) if m else None
        print(f"[kill] lock holder: {holder}" + (f" (held {age:.0f} s)" if age is not None else ""), flush=True)
    by_pid = {p["pid"]: p for p in procs}

    def job_root(pid: int) -> int:
        """The job a process belongs to: its nearest `harness.remote` ancestor (a box job) or itself when it is
        a worker child; else the top of its chain."""
        cur = pid
        while cur in by_pid:
            args = by_pid[cur]["args"]
            if "harness.remote " in args and " kill " not in args:
                return cur
            if "harness.worker child" in args:
                return cur
            parent = by_pid[cur]["ppid"]
            if parent not in by_pid or parent <= 1 or "harness.worker serve" in by_pid[parent]["args"]:
                return cur
            cur = parent
        return pid

    matched = []
    if not patterns:
        if not holder:
            print("[kill] nothing: the GPU lock is free and no pattern was given", flush=True)
            return 0
        if age is not None and age < min_age:
            print(f"[kill] refused: the holder has held the lock {age:.0f} s, less than --min-age {min_age:.0f}", flush=True)
            return 3
        m = re.search(r"\bpid (\d+)\b", holder)
        if m:
            matched = [p for p in procs if p["pid"] == int(m.group(1))]
            if not matched:
                print(f"[kill] the holder's pid {m.group(1)} is gone; clearing the lock text", flush=True)
        else:
            # "cuda-verify: bench muse_attention_decode standalone.py since 02:02:42 UTC": the rung and its first file
            words = holder.split(":", 1)[1].split() if ":" in holder else holder.split()
            rung = words[0] if words else ""
            files = [w for w in words if w.endswith(".py")]
            if rung == "try" or not files:
                print("[kill] the lock holder is a worker trial or names no file; use `harness.worker stop` or give a pattern", flush=True)
                return 2
            matched = [p for p in procs if "harness.remote" in p["args"] and f" {rung} " in p["args"] and files[0] in p["args"]]
    else:
        matched = [p for p in procs if all(pat in p["args"] for pat in patterns) and p["pid"] != me
                   and "harness.worker serve" not in p["args"] and "harness.worker run" not in p["args"] and "harness.remote kill" not in p["args"]]
    roots = sorted({job_root(p["pid"]) for p in matched})
    if len(roots) > 1:
        print(f"[kill] refused: {patterns or 'the lock holder'} matches {len(roots)} separate jobs (the same file name under different directories?); give a pattern that picks one:", flush=True)
        for r in roots:
            print(f"         pid {r} {by_pid[r]['s']} s: {by_pid[r]['args'][:160]}", flush=True)
        return 2
    if not matched and patterns:
        print(f"[kill] no process matches {patterns}", flush=True)
    victims = {}
    frontier = list(roots)
    while frontier:
        pid = frontier.pop()
        if pid in victims or pid == me:
            continue
        victims[pid] = next((p for p in procs if p["pid"] == pid), {"args": "?", "s": 0})
        frontier += [p["pid"] for p in procs if p["ppid"] == pid]
    for pid, p in sorted(victims.items()):
        try:
            os.kill(pid, signal.SIGKILL)
            print(f"[kill] killed pid {pid} after {p['s']} s: {p['args'][:140]}", flush=True)
        except ProcessLookupError:
            pass
    time.sleep(1.0)
    # the flock dies with its holder; the text file stays unless we clear it
    try:
        import fcntl
        fh = open(LOCK_FILE, "a+")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
            if LOCK.exists():
                LOCK.unlink()
            print("[lock] free", flush=True)
        except OSError:
            print(f"[lock] still held by {lock_holder()}", flush=True)
        fh.close()
    except FileNotFoundError:
        print("[lock] free", flush=True)
    return 0 if victims else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    head, extra = (argv[: argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    rung, problem, *kernels = head
    if rung == "kill":
        min_age = 0.0
        if "--min-age" in kernels:
            i = kernels.index("--min-age")
            min_age = float(kernels[i + 1])
            kernels = kernels[:i] + kernels[i + 2:]
        return kill_jobs(kernels, min_age)
    t0 = time.time()
    rs = run_jobs(jobs_for(rung, problem, kernels, extra))
    for r in rs:
        print(f"[remote] job {' '.join(r['job'][:3])}: exit {r['returncode']}, {r['s']} s", flush=True)
    gpu = None
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        pass
    print(RESULT_MARK + json.dumps({"jobs": rs, "s": round(time.time() - t0, 1), "gpu": gpu}), flush=True)
    return 0 if all(r["returncode"] == 0 for r in rs) else 1


if __name__ == "__main__":
    sys.exit(main())
