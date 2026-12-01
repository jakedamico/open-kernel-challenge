"""The harness CLI: `python -m harness <command>`. Every command prints a short summary and
can write JSON, so an agent can drive the loop. The GPU rungs (gate, bench) run inside the
pinned judge image through Docker; the rest runs on the host.

    init [problem...]                     fetch the judge's files, specs and a board snapshot
    limits                                today's caps per problem, used and left with a token
    queue                                 the judge's backlog
    board <problem> [--top N]             a problem's board; --me marks our row
    lint <kernel> [--problem p]           rung 0
    gate <problem> <kernel>... [...]      rung 1, in the container or --where box (args pass through to harness.gate)
    bench <problem> <kernel>... [...]     rung 2, in the container or --where box (args pass through); several
                                          kernels share one process, the inputs and the baseline's graph
    try <problem> <kernel> [--shapes ...] [--quick | --judge]   the box's warm worker: the judge's tests, then timing, in seconds
    profile <problem> <kernel> --shape 5  ncu on the box: DRAM, issue, stalls, occupancy, registers, shared memory
    sanitize <problem> <kernel> [-- gate args]   compute-sanitizer memcheck around the judge's tests, on the box
    table <problem> <measure.py>          a measure file or bundle run on the box instead of in a check
    sass <kernel> --variant ...           tools/sass_check.py: registers, spills, DEPBAR drains, the loop's mix
    box up | status | sync | stop | kill  the box itself (harness/box.py; kill frees a hung job's lock); worker status | stop: its warm pool
    check <problem> <kernel> --why --expect   rung 3: the judge, off the board (--no-wait: file it later with `status <job> --wait`)
    submit <problem> <kernel> --why --expect  rung 4: the judge, on the board, through the promote gate
    status <job> [--wait] | jobs | withdraw <job>  the judge's view of our runs
    history [problem] [--top N] [--write] what every run claimed and measured: kernels by rung, runs, predictions
    ledger [problem]                      the raw ledger rows
    batch build <p> <kernel>... -o <bundle> [--grid ...] [--judge ...]   many variants in one file for one check (harness/batch.py)
    batch dry <bundle>                    import the bundle on the 5070: does the block run, in how long, how much output
    run -- <command>                      any command inside the image (default: the smoke test)
    shell                                 an interactive shell in the image (a person's terminal)
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from . import IMAGE, PROBLEMS, ROOT
from . import api, ledger
from . import batch as batching
from . import box as boxmod
from . import history
from .history import find_key, summarize_job
from .lint import lint

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# One GPU rung at a time on the 5070 (CLAUDE.md, Gotchas): runs/.gpu-lock names who holds it.
GPU_LOCK = ROOT / "runs" / ".gpu-lock"


class gpu:
    """`with gpu():` around a container run that uses the 5070: refuses if another holds the lock."""

    def __enter__(self):
        if GPU_LOCK.exists():
            raise SystemExit(f"the 5070 is in use: runs/.gpu-lock says {GPU_LOCK.read_text(encoding='utf-8').strip()!r}; "
                             "wait, or delete the file if that run is gone")
        GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
        GPU_LOCK.write_text(f"{os.environ.get('OKC_SESSION', 'harness pid ' + str(os.getpid()))} {time.strftime('%H:%M:%S')}\n", encoding="utf-8")
        return self

    def __exit__(self, *exc):
        GPU_LOCK.unlink(missing_ok=True)


def image() -> str:
    return api.load_env().get("OKC_IMAGE") or IMAGE


def docker_cmd(args: list[str], interactive: bool = False) -> list[str]:
    """`docker run` of the pinned image with the GPU and the repo mounted at /work."""
    return ["docker", "run", "--rm", *(["-it"] if interactive else []), "--gpus", "all", "--ipc=host",
            "-v", f"{ROOT}:/work", "-w", "/work",
            "-v", "okc-triton-cache:/root/.triton", "-v", "okc-torch-ext:/root/.cache/torch_extensions",
            "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONUNBUFFERED=1",
            image(), *args]


def docker_run(module: str, args: list[str]) -> int:
    """Run a harness module inside the pinned image."""
    with gpu():
        return subprocess.call(docker_cmd(["python", "-m", f"harness.{module}", *args]))


def cmd_run(a) -> int:
    """Any command inside the image: `python -m harness run -- python docker/smoke.py`."""
    with gpu():
        return subprocess.call(docker_cmd(a.rest or ["python", "docker/smoke.py"]))


def cmd_shell(a) -> int:
    """An interactive shell in the image (for a person's terminal; it hangs in an agent's)."""
    return subprocess.call(docker_cmd(["bash"], interactive=True))


def print_job(j: dict):
    s = summarize_job(j)
    print(f"status: {s.get('status')}  job: {s.get('job_id')}  passed: {s.get('passed')}" + (f"  tests: {s['tests']}" if s.get("tests") else ""))
    if s.get("speedup") is not None:
        print(f"speedup: {s['speedup']}  interval: {s.get('ci')}  score_us: {s.get('score_us')}")
    if s.get("rejected") or s.get("flagged"):
        print(f"static checks: rejected {s.get('rejected')}  flagged {s.get('flagged')}")
    if s.get("error"):
        print(f"error: {str(s['error'])[:1200]}")
    for f in (s.get("failed") or [])[:16]:
        print(f"  FAIL test[{f['index']}] {f['case']}: {f['message']}")
    for r in (s.get("records") or [])[:40]:
        print("  " + json.dumps(r)[:220])
    if s.get("log_tail"):
        tail = str(s["log_tail"])
        print("log tail (last 1500 chars):\n" + tail[-1500:])


def run_judge(a, mode: str) -> int:
    rung = "check" if mode == "check" else "submit"
    kernel = Path(a.kernel)
    if not kernel.exists():
        print(f"no such file: {kernel}")
        return 2
    lint_result = lint(kernel, a.problem)
    for e in lint_result["errors"]:
        print(f"lint error line {e['line']}: {e['text']}")
    if not lint_result["ok"] and not a.force:
        print("lint failed; fix it or pass --force")
        return 1
    is_batch = batching.is_batch(kernel)
    if is_batch and rung == "submit" and not a.force:
        print("this is a batch bundle (line 2: `# okc: batch`): check runs only, never the board; --force overrides")
        return 1
    sha = ledger.sha256(kernel)
    earlier = ledger.find(a.problem, sha, rung)
    if earlier and earlier.get("status") == "done" and not a.force:
        print(f"this exact code already ran on {rung} as {earlier['id']}: speedup {earlier.get('speedup')}; pass --force to resend")
        return 0
    if rung == "submit" and not a.force:
        chk = ledger.find(a.problem, sha, "check")
        if not chk or chk.get("status") != "done" or not chk.get("speedup"):
            print("promote gate: no finished check run of this exact code in the ledger; run `check` first or pass --force")
            return 1
        best = ledger.best(a.problem, "submit")
        lo = (chk.get("ci") or [chk["speedup"], chk["speedup"]])[0]
        if best:
            hi = (best.get("ci") or [best["speedup"], best["speedup"]])[1]
            if lo <= hi:
                print(f"promote gate: the check's interval low end {lo:.4f} does not clear our best scored run's high end {hi:.4f} ({best['id']}); pass --force to submit anyway")
                return 1
        print(f"promote gate: check {chk['id']} speedup {chk['speedup']} clears" + (f" our best {best['speedup']}" if best else " (no scored run yet)"))
    if not a.why:
        print("every judge run needs --why (the hypothesis) and --expect (the predicted speedup)")
        return 1
    if not api.token():
        print("OKC_TOKEN is not set: a person signs in once (CLAUDE.md, Sign-in) and puts the token in .env")
        return 1
    entry = ledger.open_run(rung, a.problem, kernel, why=a.why, expect=a.expect, mode=mode)
    code = kernel.read_text(encoding="utf-8")
    try:
        r = api.submit(a.problem, code, mode=mode)
    except api.ApiError as e:
        ledger.close_run(entry, status="refused", error=str(e))
        print(f"refused: {e}")
        return 1
    job_id = (r or {}).get("job_id") or find_key(r, ("job_id", "id"))
    ledger.close_run(entry, status="queued", job_id=job_id, response=r)
    print(f"{rung} queued: job {job_id} (ledger {entry['id']})")
    if a.no_wait:
        return 0
    t0 = time.time()

    def tick(j):
        print(f"  {j.get('status')} ... {int(time.time() - t0)} s", flush=True)

    j = api.wait(job_id, every=a.every, on_tick=tick)
    return finish_judge(entry, j)


def finish_judge(entry: dict, j: dict) -> int:
    """File a finished judge job in the ledger (artifacts, verdict, batch table, prediction) and
    print it. Called by check/submit after their wait, and by `status` for a run that was sent with
    --no-wait."""
    job_id = entry.get("job_id") or j.get("job_id") or j.get("id")
    kernel_copy = ledger.RUNS / entry["id"] / Path(entry["kernel"]).name
    is_batch = batching.is_batch(kernel_copy) if kernel_copy.exists() else Path(entry["kernel"]).name.startswith("b")
    ledger.artifact(entry, "job.json", j)
    s = summarize_job(j)
    if s.get("log_tail"):
        ledger.artifact(entry, "log_tail.txt", s["log_tail"])
    if s.get("profile"):
        ledger.artifact(entry, "profile.txt", s["profile"])
    extra = {}
    r = None
    if is_batch:
        r = batching.parse_log(str(s.get("log_tail") or ""))
        if r:
            ledger.artifact(entry, "batch.json", r)
            extra["batch"] = r["variants"]
        else:
            extra["batch"] = None
    ledger.close_run(entry, status=s.get("status"), speedup=s.get("speedup"), ci=s.get("ci"), passed=s.get("passed"),
                     tests=s.get("tests"), failed=s.get("failed"), rejected=s.get("rejected") or None, gpu=s.get("gpu"),
                     error=(str(s.get("error"))[:500] if s.get("error") else None), job_id=job_id, **extra)
    history.write(entry["problem"])
    print_job(j)
    if is_batch:
        print(batching.table(r) if r else "batch: no `[batch] json` line in the log tail: the block did not finish, or the tail cut it off")
    expect = entry.get("expect")
    if expect and s.get("speedup"):
        try:
            print(f"predicted {expect} vs measured {float(s['speedup']):.4f} ({float(s['speedup']) / float(expect):.2f}x of the prediction)")
        except (TypeError, ValueError):
            pass
    print(f"ledger {entry['id']}: {s.get('status')}")
    return 0 if s.get("status") == "done" else 1


def cmd_init(a) -> int:
    names = a.problems or PROBLEMS
    snapshot = {"date": time.strftime("%Y-%m-%d"), "problems": {}}
    for p in names:
        d = api.problem(p)
        pdir = ROOT / "problems" / p
        pdir.mkdir(parents=True, exist_ok=True)
        for name, src in d["files"].items():
            (pdir / name).write_text(src, encoding="utf-8", newline="\n")
        (pdir / "TASK.md").write_text(d["task_md"], encoding="utf-8", newline="\n")
        (pdir / "AGENTS.md").write_text(d["agents_md"], encoding="utf-8", newline="\n")
        spec_path = pdir / "spec.json"
        old = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {}
        spec = {"name": p, "gpu": d["gpu"], "title": d["page"].get("title"), "sglang_us": d["sglang_us"],
                "sglang_per": d["sglang_per"], "limits": d["limits"], "has_weights": "prepare" in d["files"]["template.py"],
                "benchmarks": d["benchmarks"], "tests": old.get("tests") or parse_tests(d["task_md"]),
                "page": d["page"], "description": d["description"], "fetched": snapshot["date"]}
        spec_path.write_text(json.dumps(spec, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
        kd = ROOT / "kernels" / p
        kd.mkdir(parents=True, exist_ok=True)
        starter = kd / "v000_template.py"
        if not starter.exists():
            starter.write_text(f"# okc: problem={p}\n" + d["files"]["template.py"], encoding="utf-8", newline="\n")
        rows = api.leaderboard(p)["rows"]
        marks = {str(r): round(rows[r - 1]["speedup"], 4) for r in (1, 10, 50, 100, 200, 400) if r <= len(rows)}
        snapshot["problems"][p] = {"entries": len(rows), "speedup_at_rank": marks}
        print(f"{p}: {len(d['files'])} files, {len(spec['tests'])} tests, {len(spec['benchmarks'])} scored shapes, board {len(rows)} rows, rank 50 at {marks.get('50')}x")
    snapshot["overall_entries"] = len(api.leaderboard()["rows"])
    out = ROOT / "data" / "boards" / f"{snapshot['date']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snapshot, indent=1), encoding="utf-8", newline="\n")
    print(f"board snapshot: {out.relative_to(ROOT)}; overall board {snapshot['overall_entries']} teams")
    return 0


def parse_tests(task_md: str) -> list[dict]:
    import re
    m = re.search(r"must pass these \d+ tests[^\n]*\n\n```\n(.*?)```", task_md, re.S)
    tests = []
    for line in (m.group(1) if m else "").strip().splitlines():
        case = {}
        for tok in line.split(", "):
            k, _, v = tok.strip().partition(" ")
            case[k] = int(v) if re.fullmatch(r"-?\d+", v) else float(v) if re.fullmatch(r"-?\d*\.\d+", v) else v
        tests.append(case)
    return tests


def cmd_limits(a) -> int:
    rows = api.limits_table()
    tok = "with token" if api.token() else "no token: used/left unknown"
    print(f"daily caps ({tok}); reset 00:00 UTC")
    for r in rows:
        print(f"  {r['problem']:<22} scored {r['scored_used'] if r['scored_used'] is not None else '?'}/{r['scored_per_day']}"
              f"  checks {r['checks_used'] if r['checks_used'] is not None else '?'}/{r['checks_per_day']}")
    return 0


def cmd_queue(a) -> int:
    print(json.dumps(api.queue()))
    return 0


def cmd_board(a) -> int:
    b = api.leaderboard(a.problem)
    rows = b.get("rows", [])
    me = None
    if a.me and api.token():
        try:
            me = api.me()
        except api.ApiError as e:
            print(f"/me: {e}")
    names = {str(v) for v in (me or {}).values() if isinstance(v, str)} | {str(v) for d in (me or {}).values() if isinstance(d, dict) for v in d.values() if isinstance(v, str)}
    print(f"{a.problem}: {len(rows)} rows (board {b.get('board')}, per {b.get('sglang_per')})")
    for i, r in enumerate(rows[: a.top], 1):
        print(f"  {i:>4}  {r.get('speedup', 0):.4f}x  {r.get('team', '?'):<24} attempts {r.get('attempts', '?')}  {r.get('screening', '')}")
    if names:
        for i, r in enumerate(rows, 1):
            if r.get("team") in names:
                print(f"  you: rank {i} of {len(rows)} at {r.get('speedup'):.4f}x")
                break
        else:
            print("  you: not on this board")
    return 0


def cmd_lint(a) -> int:
    r = lint(a.kernel, a.problem)
    for e in r["errors"]:
        print(f"error   line {e['line']:>4}  {e['rule']:<8} {e['text']}")
    for w in r["warnings"]:
        print(f"warning line {w['line']:>4}  {w['rule']:<8} {w['text']}")
    print(("ok" if r["ok"] else "FAIL") + f": {len(r['errors'])} errors, {len(r['warnings'])} warnings; kernel_fn reaches {', '.join(r['reach']) or 'nothing'}")
    return 0 if r["ok"] else 1


def container_path(p: str) -> str:
    """A host path under the repo as the container sees it (/work/...)."""
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p


def kernel_list(a) -> list[str]:
    """`gate|bench <problem> k1.py [k2.py ...]`: the plain arguments ahead of the first option are more kernels."""
    kernels = [a.kernel]
    while a.rest and not a.rest[0].startswith("-"):
        kernels.append(a.rest.pop(0))
    missing = [k for k in kernels if not Path(k).is_file()]
    if missing:
        raise SystemExit(f"no such kernel file: {', '.join(missing)}")
    return kernels


def container_args(rest: list[str]) -> list[str]:
    """Pass-through arguments as the container sees them: a file under the repo (a --baseline kernel) goes repo-relative."""
    return [container_path(x) if not x.startswith("-") and Path(x).is_file() else x for x in rest]


def where_of(a) -> str:
    """`--where local|box`. `h200` was the Modal route (dropped Oct 29): it now means the box."""
    if a.where == "h200":
        print("--where h200 was Modal, which is retired; running on the box (--where box)")
        return "box"
    return a.where


def box_ready(kernels: list[str]) -> bool:
    """Checked before the ledger opens a run, so a refused run leaves no failed entries."""
    outside = [k for k in kernels if not Path(k).resolve().is_relative_to(ROOT)]
    if outside:
        print(f"kernels must be under the repo to reach the box (they sync with it): {', '.join(outside)}")
        return False
    return True


def cmd_gate(a) -> int:
    kernels = kernel_list(a)
    where = where_of(a)
    if where == "box" and not box_ready(kernels):
        return 2
    entries =[ledger.open_run("gate", a.problem, k, why=a.why, where=where) for k in kernels]
    if where == "local":
        rcs, results = [], []
        for e, k in zip(entries, kernels):
            out = f"runs/{e['id']}/gate.json"
            rcs.append(docker_run("gate", [a.problem, container_path(k), "--json", out, *container_args(a.rest)]))
            res = ROOT / out
            results.append(json.loads(res.read_text(encoding="utf-8")) if res.exists() else {})
    else:
        rc, jobs = boxmod.run_jobs("gate", a.problem, kernels, container_args(a.rest), ledger.RUNS / entries[0]["id"] / "box.json")
        rcs = [j["returncode"] for j in jobs] if len(jobs) == len(kernels) else [rc or 1] * len(kernels)
        results = [j.get("result") or {} for j in jobs] if len(jobs) == len(kernels) else [{}] * len(kernels)
        for e, j in zip(entries, jobs):
            ledger.artifact(e, "log.txt", j.get("log", ""))
            if j.get("result"):
                ledger.artifact(e, "gate.json", j["result"])
    for e, rc, r in zip(entries, rcs, results):
        ledger.close_run(e, status="done" if rc == 0 else "failed",
                         passed=sum(1 for c in r.get("cases", []) if c.get("ok")), cases=len(r.get("cases", [])),
                         graph_ok=all(g.get("ok") for g in r.get("graph", [])) if r.get("graph") else None, gpu=r.get("gpu"))
        print(f"ledger {e['id']}: {'PASS' if rc == 0 else 'FAIL'}" + (f"  {e['kernel']}" if len(kernels) > 1 else ""))
    history.write(a.problem)
    return 0 if all(rc == 0 for rc in rcs) else 1


def cmd_bench(a) -> int:
    kernels = kernel_list(a)
    where = where_of(a)
    if where == "box" and not box_ready(kernels):
        return 2
    entries =[ledger.open_run("bench", a.problem, kernels[0], why=a.why, expect=a.expect, where=where)]
    batch = entries[0]["id"]
    extra = {"batch_id": batch} if len(kernels) > 1 else {}  # the multi-kernel bench these rows came from
    entries += [ledger.open_run("bench", a.problem, k, why=a.why, expect=a.expect, where=where, **extra) for k in kernels[1:]]
    out = ledger.RUNS / batch / "bench.json"
    if where == "local":
        rc = docker_run("bench", [a.problem, *(container_path(k) for k in kernels), "--json", f"runs/{batch}/bench.json",
                                  *container_args(a.rest)])
        r = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    else:
        rc, jobs = boxmod.run_jobs("bench", a.problem, kernels, container_args(a.rest), ledger.RUNS / batch / "box.json")
        r = (jobs[0].get("result") if jobs else None) or {}
        if jobs:
            ledger.artifact(entries[0], "log.txt", jobs[0].get("log", ""))
        if r:
            ledger.artifact(entries[0], "bench.json", r)
    cands = r.get("candidates") or []
    for i, e in enumerate(entries):
        c = cands[i] if i < len(cands) else {}
        if len(entries) > 1 and c:
            ledger.artifact(e, "candidate.json", c)
        ledger.close_run(e, status="done" if c.get("ok") else "failed", speedup=c.get("speedup"), ci=c.get("ci"),
                         time_us=c.get("time_us"), reps=c.get("reps"), baseline=r.get("baseline"), gpu=r.get("gpu"), **extra)
        what = (f", speedup {c['speedup']:.4f}x vs {r.get('baseline')}" if c.get("speedup")
                else f", {c['time_us']:.1f} us" if c.get("time_us") else "")
        print(f"ledger {e['id']}: {'done' if c.get('ok') else 'FAILED'}{what}" + (f" on {r.get('gpu')}" if what else "")
              + (f"  {e['kernel']}" if len(entries) > 1 else ""))
    history.write(a.problem)
    return rc


SHAPE_NAMES = {"d1s": 0, "d1f": 1, "d16s": 2, "d16f": 3, "d32s": 4, "d32f": 5, "v1s": 6, "v1f": 7, "v16s": 8, "v16f": 9, "v32s": 10, "v32f": 11}


def parse_shapes(spec: str | None) -> list[int] | None:
    """`--shapes 0,3,5` or `--shapes d1s,d32f,v32f` (d/v = decode/verify, batch, s/f = sliding/full); None = all."""
    if not spec or spec == "all":
        return None
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok in SHAPE_NAMES:
            out.append(SHAPE_NAMES[tok])
        elif tok in ("full", "sliding", "decode", "verify", "b1", "b16", "b32"):
            out += [i for n, i in SHAPE_NAMES.items() if (tok == "full" and n.endswith("f")) or (tok == "sliding" and n.endswith("s"))
                    or (tok == "decode" and n.startswith("d")) or (tok == "verify" and n.startswith("v")) or (tok in ("b1", "b16", "b32") and n[1:-1] == tok[1:])]
        else:
            out.append(int(tok))
    return sorted(set(out))


def cmd_try(a) -> int:
    """One trial on the box's warm worker: the judge's tests, then timing; filed as rung `try`."""
    kernel = Path(a.kernel)
    if not kernel.is_file():
        print(f"no such file: {kernel}")
        return 2
    if not box_ready([str(kernel)]):
        return 2
    lint_result = lint(kernel, a.problem)
    for e in lint_result["errors"]:
        print(f"lint error line {e['line']}: {e['text']}  (the judge would reject this file; the trial runs anyway)")
    mode = "judge" if a.judge else "quick"
    shapes = parse_shapes(a.shapes)
    job = {"kernel": container_path(str(kernel)), "mode": mode, "shapes": shapes, "reps": a.reps, "tests": a.tests, "check": not a.no_check, "fresh": a.fresh}
    entry = ledger.open_run("try", a.problem, kernel, why=a.why, expect=a.expect, where="box", mode=mode, shapes=shapes)
    t0 = time.time()
    rc, output, r = boxmod.worker_run(a.problem, job, pool=a.pool)
    ledger.artifact(entry, "log.txt", output[-60000:])
    r = r or {}
    if r:
        ledger.artifact(entry, "try.json", r)
    sc = r.get("score") or {}
    tests = r.get("tests") or {}
    ledger.close_run(entry, status="done" if r.get("ok") else "failed", speedup=sc.get("speedup"), ci=sc.get("ci"),
                     shapes_timed=sc.get("shapes"), tests=(f"{tests['passed']}/{tests['total']}" if tests else None),
                     failed=[{"index": f["index"], "case": "", "message": f["msg"][:160]} for f in tests.get("failed", [])] or None,
                     gpu=r.get("gpu") or "NVIDIA H100 80GB HBM3", error=(str(r.get("error"))[:500] if r.get("error") else None), wall_s=round(time.time() - t0, 1))
    history.write(a.problem)
    if sc:
        n, of = sc.get("shapes"), sc.get("of")
        print(f"{mode}: {'all' if n == of else f'{n} of {of}'} shapes: speedup {sc['speedup']:.4f}x  95% [{sc['ci'][0]:.4f}, {sc['ci'][1]:.4f}]"
              + ("" if n == of else "  (the judge's formula over the loads measured; not the full score)")
              + ("  (a check FAILED: void)" if not r.get("ok") else ""))
        if a.expect:
            print(f"predicted {a.expect} vs measured {sc['speedup']:.4f} ({sc['speedup'] / a.expect:.2f}x of the prediction)")
    if tests:
        print(f"tests: {tests['passed']}/{tests['total']} ({tests.get('seeds')} seed{'s' if tests.get('seeds') != 1 else ''} x 16 cases)")
    if r.get("error"):
        print(f"error: {str(r['error'])[-600:]}")
    print(f"ledger {entry['id']}: {'done' if r.get('ok') else 'FAILED'}; {time.time() - t0:.0f} s wall" + (f", {r.get('s')} s in the worker" if r.get("s") else ""))
    return 0 if r.get("ok") else (rc or 1)


def cmd_worker(a) -> int:
    """`worker status|stop` on the box."""
    return boxmod.worker_cmd(a.rest or ["status"])


def box_job(rung: str, a, kernels: list[str], rest: list[str], **fields) -> int:
    """A non-bench rung on the box (profile, sanitize, table, sass), one ledger row per file."""
    if not box_ready(kernels):
        return 2
    entries = [ledger.open_run(rung, a.problem, k, why=getattr(a, "why", None), where="box", **fields) for k in kernels]
    rc, jobs = boxmod.run_jobs(rung, a.problem, kernels, rest, ledger.RUNS / entries[0]["id"] / "box.json")
    if len(jobs) != len(kernels):
        for e in entries:
            ledger.close_run(e, status="failed", error="the box run returned no result (see box.json)")
        history.write(a.problem)
        return rc or 1
    for e, j in zip(entries, jobs):
        res = j.get("result") or {}
        ledger.artifact(e, "log.txt", j.get("log", ""))
        if res:
            ledger.artifact(e, f"{rung}.json", res)
        ok = j["returncode"] == 0
        extra = {}
        if rung == "profile":
            ks = res.get("kernels") or []
            extra = {"shape": res.get("shape"), "kernel_time_us": round(sum(k.get("time_us") or 0 for k in ks), 1) if ks else None,
                     "dram_pct": max((k.get("dram_pct") or 0 for k in ks), default=None), "launches": len(ks)}
            if res.get("summary"):
                ledger.artifact(e, "summary.txt", res["summary"])
        elif rung == "sanitize":
            san = j.get("sanitizer") or {}
            extra = {"sanitizer": san.get("summary"), "passed": sum(1 for c in res.get("cases", []) if c.get("ok")), "cases": len(res.get("cases", []))}
            print(f"compute-sanitizer: {san.get('summary') or 'no ERROR SUMMARY line (the run died early?)'}")
            for line in (san.get("errors") or [])[:12]:
                if "ERROR SUMMARY" not in line:
                    print("  " + line[:220])
        elif rung == "table":
            r = res.get("batch")
            if r:
                ledger.artifact(e, "batch.json", r)
                extra["batch"] = r["variants"]
                print(batching.table(r))
            extra["measure_lines"] = len(res.get("measure_lines") or [])
            if res.get("output"):
                ledger.artifact(e, "table.txt", res["output"])
        ledger.close_run(e, status="done" if ok else "failed", gpu=res.get("gpu"), error=(str(res.get("error"))[:500] if res.get("error") else None), **extra)
        print(f"ledger {e['id']}: {'done' if ok else 'FAILED'}" + (f"  {e['kernel']}" if len(kernels) > 1 else ""))
    history.write(a.problem)
    return rc


def cmd_profile(a) -> int:
    rest = ["--shape", str(parse_shapes(a.shape)[0] if not str(a.shape).isdigit() else int(a.shape)), *container_args(a.rest)]
    return box_job("profile", a, kernel_list(a), rest, shape=rest[1])


def cmd_sanitize(a) -> int:
    return box_job("sanitize", a, kernel_list(a), container_args(a.rest))


def cmd_table(a) -> int:
    return box_job("table", a, kernel_list(a), container_args(a.rest))


def cmd_sass(a) -> int:
    """tools/sass_check.py in the judge image: locally (CPU only, the default) or on the box."""
    kernel = container_path(a.kernel)
    opts = [*sum([["--variant", v] for v in a.variant], []), *(["--fn", a.attn_fn] if a.attn_fn else []), *container_args(a.rest)]
    if where_of(a) == "local":
        return subprocess.call(docker_cmd(["python", "tools/sass_check.py", kernel, *opts]))
    rc, _, _ = boxmod.remote(["sass", "-", kernel, "--", *opts], extra=boxmod.outside_sync_dirs([a.kernel]))
    return rc


def cmd_batch(a) -> int:
    """build on the host (harness/batch.py); dry inside the image on the 5070."""
    if a.rest[:1] == ["dry"]:
        if len(a.rest) != 2 or not Path(a.rest[1]).is_file():
            print("usage: python -m harness batch dry <bundle.py>")
            return 2
        return docker_run("batch", ["dry", container_path(a.rest[1])])
    return batching.main(a.rest)


def cmd_status(a) -> int:
    """The judge's view of a job; a run sent with --no-wait is filed in the ledger once it is final
    (`--wait` polls until then)."""
    pending = [e for e in ledger.entries() if e.get("job_id") == a.job and e.get("status") in ("queued", "started")]
    t0 = time.time()
    while True:
        j = api.job(a.job)
        final = (j or {}).get("status") in api.FINAL
        if final or not a.wait:
            break
        print(f"  {j.get('status')} ... {int(time.time() - t0)} s", flush=True)
        time.sleep(a.every)
    if pending and final:
        return finish_judge(pending[-1], j)
    print_job(j)
    if pending:
        print(f"ledger {pending[-1]['id']} stays {pending[-1]['status']} until the job is final (run `status {a.job} --wait`)")
    if a.json:
        print(json.dumps(j, indent=1)[:20000])
    return 0


def cmd_jobs(a) -> int:
    js = api.jobs()
    rows = js if isinstance(js, list) else find_key(js, ("jobs", "rows")) or []
    for j in rows[: a.top]:
        s = summarize_job(j)
        print(f"  {s.get('job_id')}  {j.get('problem', '?'):<22} {j.get('mode', '')!s:<6} {s.get('status')!s:<10} {s.get('speedup') or ''}")
    return 0


def cmd_withdraw(a) -> int:
    print(json.dumps(api.withdraw(a.job)))
    return 0


def cmd_history(a) -> int:
    return history.main(([a.problem] if a.problem else []) + a.rest)


def cmd_ledger(a) -> int:
    rows = ledger.entries(a.problem)
    for e in rows[-a.top:]:
        sp = f"{e['speedup']:.4f}x" if isinstance(e.get("speedup"), (int, float)) else ""
        print(f"  {e['id']:<40} {e.get('status', ''):<8} {sp:<9} expect {e.get('expect') or '':<6} {e.get('kernel', '')}  {(e.get('why') or '')[:60]}")
    if not rows:
        print("empty ledger")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m harness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init"); s.add_argument("problems", nargs="*"); s.set_defaults(fn=cmd_init)
    s = sub.add_parser("limits"); s.set_defaults(fn=cmd_limits)
    s = sub.add_parser("queue"); s.set_defaults(fn=cmd_queue)
    s = sub.add_parser("board"); s.add_argument("problem"); s.add_argument("--top", type=int, default=10); s.add_argument("--me", action="store_true"); s.set_defaults(fn=cmd_board)
    s = sub.add_parser("lint"); s.add_argument("kernel"); s.add_argument("--problem"); s.set_defaults(fn=cmd_lint)
    # gate and bench pass unknown options through to harness.gate / harness.bench (after an optional --).
    s = sub.add_parser("gate"); s.add_argument("problem"); s.add_argument("kernel"); s.add_argument("--where", default="local", choices=["local", "box", "h200"]); s.add_argument("--why"); s.set_defaults(fn=cmd_gate, passthrough=True)
    s = sub.add_parser("bench"); s.add_argument("problem"); s.add_argument("kernel"); s.add_argument("--where", default="local", choices=["local", "box", "h200"]); s.add_argument("--why"); s.add_argument("--expect", type=float); s.set_defaults(fn=cmd_bench, passthrough=True)
    s = sub.add_parser("box", help="the box: up | status | sync | stop | kill [pattern] | ssh -- <cmd>"); s.add_argument("rest", nargs=argparse.REMAINDER); s.set_defaults(fn=lambda a: boxmod.main(a.rest))
    for name, mode in (("check", "check"), ("submit", "run")):
        s = sub.add_parser(name); s.add_argument("problem"); s.add_argument("kernel")
        s.add_argument("--why", help="the hypothesis"); s.add_argument("--expect", type=float, help="the predicted speedup")
        s.add_argument("--force", action="store_true"); s.add_argument("--no-wait", action="store_true")
        s.add_argument("--every", type=float, default=15.0, help="poll interval in seconds")
        s.set_defaults(fn=lambda a, m=mode: run_judge(a, m))
    s = sub.add_parser("try", help="one trial on the box's warm worker: the judge's tests, then timing (quick, or --judge paired)")
    s.add_argument("problem"); s.add_argument("kernel"); s.add_argument("--shapes", help="all (default), indices 0-11, or names d1s,d32f,v16s... / decode, verify, full, sliding, b1, b16, b32")
    g = s.add_mutually_exclusive_group(); g.add_argument("--quick", action="store_true", help="default: a few cold-L2 replays against SGLang's cached medians"); g.add_argument("--judge", action="store_true", help="paired with SGLang's graph, alternating, like bench and the judge")
    s.add_argument("--reps", type=int, default=0, help="replays per shape (quick 7, judge 30)"); s.add_argument("--tests", type=int, default=2, choices=[0, 1, 2], help="seeds per judge test case (default 2: 32 cases)")
    s.add_argument("--no-check", action="store_true", help="skip the reference check on the timed shapes' outputs"); s.add_argument("--fresh", action="store_true", help="a worker that has run nothing yet")
    s.add_argument("--pool", type=int, default=2); s.add_argument("--why"); s.add_argument("--expect", type=float); s.set_defaults(fn=cmd_try)
    s = sub.add_parser("worker", help="the box's warm worker pool: status | stop"); s.add_argument("rest", nargs=argparse.REMAINDER); s.set_defaults(fn=cmd_worker)
    s = sub.add_parser("profile", help="ncu on one scored shape, on the box (DRAM, issue, stalls, occupancy, registers, shared)"); s.add_argument("problem"); s.add_argument("kernel")
    s.add_argument("--shape", default="5", help="scored shape index or name (default 5 = d32f)"); s.add_argument("--why"); s.set_defaults(fn=cmd_profile, passthrough=True)
    s = sub.add_parser("sanitize", help="compute-sanitizer memcheck around the judge's tests, on the box (gate args pass through: --only 4, --max-ctx 100000)"); s.add_argument("problem"); s.add_argument("kernel"); s.add_argument("--why"); s.set_defaults(fn=cmd_sanitize, passthrough=True)
    s = sub.add_parser("table", help="a measure file or batch bundle run on the box instead of in a check"); s.add_argument("problem"); s.add_argument("kernel"); s.add_argument("--why"); s.set_defaults(fn=cmd_table, passthrough=True)
    s = sub.add_parser("sass", help="tools/sass_check.py: registers, spills, DEPBAR drains, the main loop's mix (CPU only; --where box to run it there)"); s.add_argument("kernel")
    s.add_argument("--variant", action="append", default=[]); s.add_argument("--fn", dest="attn_fn", help="the jitted function to compile (default _attn)"); s.add_argument("--where", default="local", choices=["local", "box", "h200"]); s.set_defaults(fn=cmd_sass, passthrough=True)
    s = sub.add_parser("status"); s.add_argument("job"); s.add_argument("--json", action="store_true"); s.add_argument("--wait", action="store_true", help="poll until the job is final, then file it in the ledger"); s.add_argument("--every", type=float, default=15.0); s.set_defaults(fn=cmd_status)
    s = sub.add_parser("jobs"); s.add_argument("--top", type=int, default=20); s.set_defaults(fn=cmd_jobs)
    s = sub.add_parser("withdraw"); s.add_argument("job"); s.set_defaults(fn=cmd_withdraw)
    s = sub.add_parser("history"); s.add_argument("problem", nargs="?"); s.set_defaults(fn=cmd_history, passthrough=True)
    s = sub.add_parser("ledger"); s.add_argument("problem", nargs="?"); s.add_argument("--top", type=int, default=30); s.set_defaults(fn=cmd_ledger)
    s = sub.add_parser("batch"); s.add_argument("rest", nargs=argparse.REMAINDER); s.set_defaults(fn=cmd_batch)
    s = sub.add_parser("run"); s.add_argument("rest", nargs=argparse.REMAINDER); s.set_defaults(fn=cmd_run)
    s = sub.add_parser("shell"); s.set_defaults(fn=cmd_shell)
    a, unknown = ap.parse_known_args(argv)
    if getattr(a, "passthrough", False):
        a.rest = [u for u in unknown if u != "--"]
    elif unknown:
        ap.error(f"unrecognized arguments: {' '.join(unknown)}")
    if hasattr(a, "rest") and a.rest and a.rest[0] == "--":
        a.rest = a.rest[1:]
    try:
        return a.fn(a)
    except api.ApiError as e:
        print(f"api: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
