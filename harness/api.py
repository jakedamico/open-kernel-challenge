"""HTTP client for the Open Kernel Challenge API, https://openkernelchallenge.dev/api/v1.

Read routes (problems, boards, queue, rules) need no token. Submissions, jobs and /me need
OKC_TOKEN: a person mints it once with `okc login` (which also accepts the rules; an agent
can't), prints it with `okc api token`, and puts it in .env at the repo root. The token is sent
on read routes too when present, which adds today's used/left counts to /problems.

Limits (data/llms.txt): 6 submissions a minute per token, 10 per account; per problem per day 10
scored runs and 20 check runs, reset at 00:00 UTC; the same code again returns its earlier result.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from . import ROOT

BASE = "https://openkernelchallenge.dev/api/v1"
# Job statuses that end a wait. The documented ones are done, failed, rejected and duplicate;
# the rest are guesses kept so an unknown terminal status can't spin forever past the timeout.
FINAL = {"done", "failed", "rejected", "duplicate", "timeout", "error", "cancelled", "withdrawn"}


class ApiError(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:600]}")
        self.status, self.body = status, body


def load_env(path=ROOT / ".env") -> dict:
    """KEY=value lines of .env (comments and blanks skipped, quotes stripped). Read only: the
    file is Jake's to edit."""
    env = {}
    if not path.exists():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def token() -> str | None:
    return os.environ.get("OKC_TOKEN") or load_env().get("OKC_TOKEN") or None


def request(method: str, path: str, body=None, auth: bool = False, timeout: int = 60):
    t = token()
    if auth and not t:
        raise ApiError(0, "OKC_TOKEN is not set: sign in once (CLAUDE.md, Sign-in) and put the token in .env")
    headers = {"Accept": "application/json", "User-Agent": "okc-harness/0.1"}
    if t:
        headers["Authorization"] = "Bearer " + t
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        raise ApiError(e.code, e.read().decode("utf-8", errors="replace")) from None
    return json.loads(raw) if raw else None


# Read routes.
def problems():
    return request("GET", "/problems")


def problem(name: str):
    return request("GET", f"/problems/{name}")


def leaderboard(name: str | None = None):
    return request("GET", "/leaderboard" + (f"/{name}" if name else ""))


def queue():
    return request("GET", "/queue")


def rules():
    return request("GET", "/rules")


# Token routes.
def me():
    return request("GET", "/me", auth=True)


def jobs():
    return request("GET", "/jobs", auth=True)


def job(job_id: str):
    return request("GET", f"/jobs/{job_id}", auth=True)


def submit(problem_name: str, code: str, mode: str = "run"):
    """mode "run" is a scored submission (on the board, counts an attempt); "check" is the same
    run kept off the board with its own daily cap. Returns {"job_id": ...}."""
    assert mode in ("run", "check"), mode
    return request("POST", f"/problems/{problem_name}/submissions", {"code": code, "mode": mode}, auth=True)


def withdraw(job_id: str):
    return request("POST", f"/jobs/{job_id}/withdraw", {}, auth=True)


def wait(job_id: str, every: float = 15.0, timeout: float = 40 * 60, on_tick=None) -> dict:
    """Poll a job until its status is final (or the timeout passes) and return its JSON."""
    t0 = time.time()
    while True:
        j = job(job_id)
        status = (j or {}).get("status")
        if status in FINAL or time.time() - t0 > timeout:
            return j
        if on_tick:
            on_tick(j)
        time.sleep(every)


def limits_table() -> list[dict]:
    """One row per problem: today's caps and, with a token, what is used and left."""
    rows = []
    for p in (problems() or {}).get("problems", []):
        lim = p.get("limits", {})
        rows.append({
            "problem": p["name"],
            "scored_per_day": lim.get("scored", {}).get("per_day"),
            "scored_used": lim.get("scored", {}).get("used"),
            "scored_left": lim.get("scored", {}).get("left"),
            "checks_per_day": lim.get("checks", {}).get("per_day"),
            "checks_used": lim.get("checks", {}).get("used"),
            "checks_left": lim.get("checks", {}).get("left"),
        })
    return rows
