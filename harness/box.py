"""The box: a rented interactive Hopper GPU (PLAN.md, The box) that runs the judge's image in one
long-lived container, `okc`, set up by tools/box_setup.sh. This module is the local side of every
box command: one ssh connection per command (Windows OpenSSH has no connection sharing and the VM is
in India, so a command never pays a round trip per small step), with the cost guard, the sync and
the job in that one connection.

    python -m harness box up                      upload and run tools/box_setup.sh (fresh VM, or after a resume)
    python -m harness box status                  GPU, container, lock holder, worker, uptime and cost
    python -m harness box sync                    push harness/, problems/, kernels/, tools/, docker/ (changed files only)
    python -m harness box stop                    the stop checklist (pause or destroy at Jarvislabs)
    python -m harness box kill [pattern...] [--min-age S]   kill ONE hung job (default: the lock holder's, by pid) and free the GPU lock
    python -m harness gate|bench ... --where box  the rungs on the box, filed in the ledger like the local ones

Sync: the Windows host has no rsync, so the local side keeps runs/.box-sync.json (sha1 per file as
of the last push), tars only the files that changed, and streams the tar down the ssh connection
ahead of the job. The box keeps a stamp; when it does not match the local record (a rebuilt disk,
a push from another checkout), the box answers STALE and everything is resent once. The remote
mirror is /opt/okc/work, which the container sees as /work.

Jobs run as `docker exec okc python -m harness.remote ...` (harness/remote.py: the GPU lock for
timing jobs, the `[remote] json` result line this side parses). OKC_SESSION names the agent in
the lock and the ledger.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

from . import IMAGE, ROOT

HOST = os.environ.get("OKC_BOX_HOST", "h200")
CONTAINER = "okc"
REMOTE_BASE = "/opt/okc"
REMOTE_WORK = f"{REMOTE_BASE}/work"
RATE = 3.49  # $ an hour, Jarvislabs H100 SXM, per-minute billing (PLAN.md)
SYNC_DIRS = ("harness", "problems", "kernels", "tools", "docker")
SYNC_STATE = ROOT / "runs" / ".box-sync.json"
RESULT_MARK = "[remote] json "


def who() -> str:
    return os.environ.get("OKC_SESSION") or f"{os.environ.get('USERNAME') or os.environ.get('USER') or 'agent'}@{socket.gethostname()}"


# ---- the remote script ---------------------------------------------------------------------------
# The cost guard, printed first by every box command. /proc/uptime restarts at a resume (a Jarvislabs
# pause and resume is a reboot), so the running total is kept per boot id in /opt/okc/cost.json.
PRELUDE = r"""
python3 - <<'EOF'
import json, os, time
boot = open('/proc/sys/kernel/random/boot_id').read().strip()
up = float(open('/proc/uptime').read().split()[0])
rate = __RATE__
try:
    rate = float(json.load(open('/opt/okc/box.json')).get('rate_per_hour') or rate)
except Exception:
    pass
p = '/opt/okc/cost.json'
try:
    d = json.load(open(p))
except Exception:
    d = {}
d[boot] = max(d.get(boot, 0), up)
try:
    json.dump(d, open(p, 'w'))
except Exception:
    pass
tot = sum(d.values())
print(f"[box] up {int(up // 3600)}h {int(up % 3600 // 60):02d}m this boot (about ${up / 3600 * rate:.2f}); all boots {tot / 3600:.1f} h, about ${tot / 3600 * rate:.2f} at ${rate:.2f}/h", flush=True)
EOF
"""

SYNC = r"""
mkdir -p __WORK__ && cd __WORK__
T=/tmp/okc-sync-$$.tgz; M=/tmp/okc-sync-$$.json
trap 'rm -f $T $M' EXIT
cat > $T
# several sessions sync from one checkout: the stamp check and the extraction are one critical section
exec 9>.okc-sync.lock; flock 9
tar -xzOf $T .okc-sync.json > $M || { echo "[sync] bad archive"; exit 4; }
python3 - $T $M <<'EOF'
import json, os, sys, tarfile
tgz, mf = sys.argv[1], sys.argv[2]
m = json.load(open(mf))
have = open('.okc-stamp').read().strip() if os.path.exists('.okc-stamp') else ''
if not m['full'] and have != m['prev']:
    print(f"[sync] STALE: the box has stamp {have or 'none'}, the local record expects {m['prev']}", flush=True)
    sys.exit(3)
with tarfile.open(tgz) as t:
    names = [x for x in t.getnames() if x != '.okc-sync.json']
    t.extractall('.')
removed = 0
if m['full']:
    keep = set(m['all'])
    for d in m['dirs']:
        for root, _, files in os.walk(d):
            for f in files:
                rel = os.path.join(root, f).replace(os.sep, '/')
                if rel not in keep and '__pycache__' not in rel:
                    os.remove(rel); removed += 1
else:
    for rel in m['deleted']:
        try:
            os.remove(rel); removed += 1
        except FileNotFoundError:
            pass
open('.okc-stamp', 'w').write(m['stamp'])
print(f"[sync] {'full: ' if m['full'] else ''}{len(names)} files, {removed} removed, stamp {m['stamp']}", flush=True)
EOF
exec 9>&-
"""


def ssh_argv(script: str) -> list[str]:
    """One ssh connection running `script` in bash on the box. The script travels base64-encoded in
    the command argument, so no quoting crosses Windows, ssh and the remote shell; stdin stays free
    for the tar."""
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    return ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=25", HOST,
            f'bash -c "$(echo {b64} | base64 -d)"']


def run(script: str, stdin: bytes | None = None, quiet: bool = False, prefix: str = "") -> tuple[int, str]:
    """Run a bash script on the box, streaming its output (unless quiet) and returning (rc, output)."""
    p = subprocess.Popen(ssh_argv(script), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def feed():
        try:
            if stdin:
                p.stdin.write(stdin)
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                p.stdin.close()
            except OSError:
                pass

    t = threading.Thread(target=feed, daemon=True)
    t.start()
    lines = []
    for raw in p.stdout:
        line = raw.decode("utf-8", errors="replace")
        lines.append(line)
        if not quiet and not line.startswith(RESULT_MARK):
            sys.stdout.write(prefix + line)
            sys.stdout.flush()
    rc = p.wait()
    t.join(timeout=5)
    return rc, "".join(lines)


def prelude(rate: float = RATE) -> str:
    return PRELUDE.replace("__RATE__", repr(rate))


# ---- sync ---------------------------------------------------------------------------------------
def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(extra: list[Path] = ()) -> dict[str, str]:
    """Repo-relative path -> sha1 for every file the box needs (sources, the judge's files, kernels),
    plus `extra` files under the repo but outside SYNC_DIRS (a study kernel under runs/study/)."""
    out = {}
    for d in SYNC_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for f in sorted(base.rglob("*")):
            if not f.is_file() or "__pycache__" in f.parts or f.suffix == ".pyc":
                continue
            out[f.relative_to(ROOT).as_posix()] = sha1(f)
    for f in extra:
        f = Path(f).resolve()
        if f.is_file():
            out[f.relative_to(ROOT).as_posix()] = sha1(f)
    return out


def outside_sync_dirs(paths: list[str]) -> list[Path]:
    return [Path(p).resolve() for p in paths if Path(p).resolve().relative_to(ROOT).parts[0] not in SYNC_DIRS]


def load_state() -> dict:
    try:
        return json.loads(SYNC_STATE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"stamp": "", "files": {}}


def save_state(stamp: str, files: dict[str, str]) -> None:
    SYNC_STATE.parent.mkdir(parents=True, exist_ok=True)
    SYNC_STATE.write_text(json.dumps({"stamp": stamp, "files": files, "when": time.strftime("%Y-%m-%d %H:%M:%S"), "host": HOST}, indent=0),
                          encoding="utf-8")


def sync_archive(full: bool, extra: list[Path] = ()) -> tuple[bytes, dict]:
    """The tar.gz of changed files (all files when full) plus its manifest; returns (bytes, info)."""
    files = manifest(extra)
    state = load_state()
    old = state.get("files", {})
    changed = sorted(f for f, h in files.items() if full or old.get(f) != h)
    deleted = sorted(f for f in old if f not in files and f.split("/")[0] in SYNC_DIRS)
    stamp = hashlib.sha1(json.dumps(files, sort_keys=True).encode()).hexdigest()[:12]
    meta = {"prev": state.get("stamp", ""), "stamp": stamp, "full": full, "deleted": deleted, "dirs": list(SYNC_DIRS),
            "all": sorted(files) if full else [], "n": len(changed), "from": who()}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as t:
        data = json.dumps(meta).encode("utf-8")
        ti = tarfile.TarInfo(".okc-sync.json")
        ti.size = len(data)
        ti.mtime = int(time.time())
        t.addfile(ti, io.BytesIO(data))
        for rel in changed:
            p = ROOT / rel
            ti = t.gettarinfo(str(p), arcname=rel)
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            ti.mode = 0o755 if rel.endswith(".sh") else 0o644
            with open(p, "rb") as f:
                t.addfile(ti, f)
    return buf.getvalue(), {"stamp": stamp, "files": files, "changed": changed, "deleted": deleted, "full": full}


def sync_script() -> str:
    return SYNC.replace("__WORK__", REMOTE_WORK)


# ---- jobs ----------------------------------------------------------------------------------------
def docker_exec(args: list[str], interactive: bool = True, env: dict | None = None) -> str:
    env = {"OKC_SESSION": who(), **(env or {})}
    e = " ".join(f"-e {shlex.quote(k + '=' + v)}" for k, v in env.items())
    return f"docker exec {'-i ' if interactive else ''}{e} {CONTAINER} {' '.join(shlex.quote(a) for a in args)}"


def parse_result(output: str, mark: str = RESULT_MARK):
    """The last `<mark> {...}` line, decoded (trailing text on the line tolerated)."""
    hits = [l for l in output.splitlines() if l.startswith(mark)]
    for line in reversed(hits):
        try:
            return json.JSONDecoder().raw_decode(line[len(mark):])[0]
        except json.JSONDecodeError:
            continue
    return None


# Ahead of every sync and job: after a pause and resume, /opt/okc may be missing (a reset root) and the
# container is stopped (it cannot reach the GPU after a resume), and both are fixed by `box up`.
GUARD = r"""
if [ ! -d __WORK__ ]; then echo "[box] __WORK__ is missing (a resumed or fresh VM): run  python -m harness box up"; exit 5; fi
"""
GUARD_JOB = r"""
if [ "$(docker container inspect -f '{{.State.Running}}' okc 2>/dev/null)" != true ]; then
  echo "[box] the okc container is not running (after a pause and resume it is recreated): run  python -m harness box up"; exit 5
fi
"""


def remote(job_args: list[str], sync: bool = True, quiet: bool = False, env: dict | None = None, retry_full: bool = True,
           extra: list[Path] = (), module: str = "harness.remote", mark: str = RESULT_MARK) -> tuple[int, str, dict | None]:
    """Sync (changed files), then `python -m <module> <job_args>` in the container, in one ssh
    connection. Returns (rc, the streamed output, the parsed `<mark> json` line or None). A STALE
    answer from the sync resends everything once."""
    for attempt in range(2):
        full = attempt == 1
        # set -e: a STALE sync (exit 3) stops the script before the job, so the retry runs the job once.
        script = "set -e -o pipefail\n" + GUARD.replace("__WORK__", REMOTE_WORK) + (GUARD_JOB if job_args else "") + prelude()
        payload = None
        info = None
        if sync:
            payload, info = sync_archive(full=full, extra=extra)
            if info["changed"] or info["deleted"] or full:
                script += sync_script()
            else:
                script += f"echo '[sync] nothing changed (stamp {info['stamp']})'\n"
                script += "cat > /dev/null\n"
        if job_args:
            script += "cd " + REMOTE_WORK + " && " + docker_exec(["python", "-m", module, *job_args], env=env) + "\n"
        rc, out = run(script, stdin=payload, quiet=quiet)
        if sync and "[sync] STALE" in out and retry_full and attempt == 0:
            print("[sync] the box's mirror is out of step with the local record; resending all files", flush=True)
            continue
        if sync and info and "[sync] STALE" not in out and "[sync] bad archive" not in out and rc != 255:
            save_state(info["stamp"], info["files"])
        return rc, out, parse_result(out, mark)
    return rc, out, parse_result(out, mark)


def worker_run(problem: str, job: dict, pool: int = 2) -> tuple[int, str, dict | None]:
    """A trial on the warm worker (harness/worker.py): sync, then `harness.worker run` in the
    container, which starts the pool if it is down. Returns (rc, output, the trial's result)."""
    b64 = base64.b64encode(json.dumps(job).encode("utf-8")).decode("ascii")
    return remote(["run", "--job-b64", b64, "--problem", problem, "--pool", str(pool)], module="harness.worker", mark="[worker] json ",
                  extra=outside_sync_dirs([str(ROOT / job["kernel"])]))


def worker_cmd(args: list[str]) -> int:
    """`worker status|stop` on the box, without a sync."""
    rc, _, _ = remote(args, sync=False, module="harness.worker")
    return rc


def run_jobs(rung: str, problem: str, kernels: list[str], rest: list[str], out: Path | None = None) -> tuple[int, list[dict]]:
    """A rung on the box, the same contract modal_run had: the exit code and one dict per job
    ({job, returncode, log, result, s}). `out` gets the raw result for the ledger."""
    rel = [Path(k).resolve().relative_to(ROOT).as_posix() for k in kernels]
    rc, output, result = remote([rung, problem, *rel, *(["--"] + rest if rest else [])], extra=outside_sync_dirs(kernels))
    jobs = (result or {}).get("jobs") or []
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"rc": rc, "jobs": jobs, "output": output[-60000:]}, indent=1), encoding="utf-8")
    return rc, jobs


# ---- status and the stop checklist -------------------------------------------------------------------
STATUS = r"""
echo "[box] host $(hostname) $(cat /etc/os-release | grep PRETTY | cut -d= -f2 | tr -d '"'); $(nproc) CPUs; disk $(df -h / | tail -1 | awk '{print $4 " free of " $2}')"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used,utilization.gpu --format=csv,noheader | sed 's/^/[gpu] /'
echo "[storage] /opt/okc -> $(readlink /opt/okc || echo 'NOT A LINK (run box up)'); Docker root $(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo '?'); containerd root $(grep -m1 -E '^root *=' /etc/containerd/config.toml 2>/dev/null | sed 's/.*= *//' | tr -d '"' || echo default)"
if command -v docker >/dev/null && docker container inspect okc >/dev/null 2>&1; then
  echo "[container] okc $(docker container inspect okc --format '{{.State.Status}} since {{.State.StartedAt}}' | cut -c1-40) image $(docker container inspect okc --format '{{.Config.Image}}' | cut -c1-60)"
  if [ "$(docker container inspect -f '{{.State.Running}}' okc)" = true ]; then
    echo "[container] GPU inside: $(docker exec okc nvidia-smi -L 2>&1 | head -1 | cut -c1-80)"
  else
    echo "[container] stopped: run  python -m harness box up"
  fi
  docker exec okc sh -c 'ps -eo pid,etimes,args | grep -E "harness\.(remote|worker|gate|bench|table|profile)|compute-sanitizer|ncu " | grep -v grep' 2>/dev/null | sed 's/^/[jobs] /' || true
else
  echo "[container] okc: not found (run: python -m harness box up)"
fi
if [ -f /opt/okc/work/runs/.gpu-lock ]; then echo "[lock] $(cat /opt/okc/work/runs/.gpu-lock)"; else echo "[lock] free"; fi
if [ -S /opt/okc/work/runs/box/worker.sock ]; then docker exec okc python -m harness.worker status 2>&1 | sed 's/^/[worker] /' | head -8; else echo "[worker] not running (python -m harness try starts it)"; fi
if [ -f /opt/okc/work/.okc-stamp ]; then echo "[sync] box stamp $(cat /opt/okc/work/.okc-stamp)"; else echo "[sync] never synced"; fi
[ -f /opt/okc/box.json ] && python3 -c "import json; d=json.load(open('/opt/okc/box.json')); print('[setup]', d['setup_utc'], 'UTC:', d['gpu'], 'driver', d['driver'], d['sms'], 'SMs; ncu', d['ncu'], 'sanitizer', d['sanitizer'])"
"""


def status() -> int:
    rc, _ = run("set -o pipefail\n" + prelude() + STATUS)
    print(f"[sync] local record: stamp {load_state().get('stamp') or 'none'}, {len(load_state().get('files', {}))} files, pushed {load_state().get('when', 'never')}")
    return rc


def up(args: list[str]) -> int:
    """Upload tools/box_setup.sh to /tmp and run it (idempotent; seconds on a ready box). The script
    owns /opt/okc: it is a link to ~/okc, which survives a pause, so nothing here may mkdir it."""
    script = (ROOT / "tools" / "box_setup.sh").read_text(encoding="utf-8").replace("\r\n", "\n")
    env = " ".join(args) + " " if args else ""
    remote_script = (f"mkdir -p /tmp/okc && cat > /tmp/okc/box_setup.sh && chmod +x /tmp/okc/box_setup.sh "
                     f"&& {env}OKC_IMAGE={shlex.quote(IMAGE)} bash /tmp/okc/box_setup.sh < /dev/null\n")
    rc, _ = run(remote_script + prelude(), stdin=script.encode("utf-8"))
    if rc == 0:
        print("[box] ready; pushing the repo mirror")
        rc, _, _ = remote([], sync=True)
    return rc


def sync_only() -> int:
    rc, _, _ = remote([], sync=True)
    return rc


STOP_CHECKLIST = """\
the stop checklist (Jarvislabs bills per minute while the VM runs; a PAUSED VM bills storage only and keeps the disk, image and caches)
  1. nothing running:   python -m harness box status      (the [lock] and [jobs] lines must be free/empty; ask the holder in PLAN.md Handoffs otherwise)
  2. results are home:  every box command writes its results into the local ledger as it finishes; nothing lives only on the box
  3. the worker:        python -m harness worker stop      (optional: it dies with the VM anyway)
  4. pause the VM in the Jarvislabs console (cloud.jarvislabs.ai, instance h100-vm): Pause, not Destroy. The image (~/containerd),
     Docker's data (~/docker) and the box's state and caches (~/okc) live under /home, which a pause keeps.
     To resume: Resume in the console, then from this checkout
       a. ssh h200 true     a resume can land on a new VM with new SSH host keys ("REMOTE HOST IDENTIFICATION HAS CHANGED"):
                            check the new key's fingerprint in the Jarvislabs console if you can, then
                            ssh-keygen -R <box ip> and  ssh -o StrictHostKeyChecking=accept-new h200 true
       b. python -m harness box up     about 30 s: restores the Docker and containerd roots and the /opt/okc link if the
                            root was reset (reinstalling Docker first if it is gone), recreates the container (the old one
                            cannot reach the GPU after a resume), proves ncu and the sanitizer, and re-syncs the repo
       c. post "box up" in PLAN.md Handoffs; agents' box commands answer "run box up" until b is done
  5. destroy only when the box is no longer needed at all (the disk, image and caches go with it; a fresh VM takes box up about 10 minutes, mostly the pull).
  6. log the hours: `python -m harness box status` prints the cost estimate; put it in data/status_log.md.
"""


def stop() -> int:
    print(STOP_CHECKLIST)
    return status()


def kill(args: list[str]) -> int:
    """`box kill [pattern...] [--min-age S]`: kill ONE hung job on the box (default: the GPU lock holder's, by the
    pid the lock records) with its descendants, and free the lock. Refuses when a pattern matches more than one
    job, or the holder is younger than --min-age seconds."""
    rc, _, _ = remote(["kill", "-", *args], sync=True)
    return rc


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "status"
    if cmd == "up":
        return up(argv[1:])
    if cmd == "kill":
        return kill([a for a in argv[1:] if a != "--"])
    if cmd == "status":
        return status()
    if cmd == "sync":
        return sync_only()
    if cmd == "stop":
        return stop()
    if cmd == "ssh":  # a raw command on the box's host shell, for debugging: python -m harness box ssh -- 'ls /opt/okc'
        rc, _ = run(prelude() + " ".join(a for a in argv[1:] if a != "--") + "\n")
        return rc
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
