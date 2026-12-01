"""The warm worker: trials in seconds on the box (PLAN.md, The box). Runs INSIDE the container.

A trial of a kernel file costs torch's import, the judge's reference and its inputs for 12 scored
shapes and 32 test cases, SGLang's graphs and medians, and only then the kernel's own compile and
run. The worker pays everything but the last part once, in a pool of warmed-up child processes, and
hands each trial to a warm child:

    python -m harness.worker serve --problem muse_attention_decode [--pool 2]    the manager (a daemon)
    python -m harness.worker run --job-b64 <base64 json>                         a trial: streams the child's output,
                                                                                 ends with `[worker] json {...}` and `[worker] exit N`
    python -m harness.worker status | stop                                      the pool, or shut it down
    python -m harness.worker child --problem p                                  one child (the manager starts these)

Fault isolation: a child takes one trial at a time; a trial that ends unhealthy (a CUDA error, a
hang past --timeout, a crash) kills the child and the manager warms a replacement in the
background, so a sticky CUDA error never poisons the next trial. A healthy child is reused (its
caches stay warm); --fresh asks for a child that has run nothing.

A trial (the job JSON): {"kernel": "kernels/<p>/vNNN.py", "mode": "quick"|"judge", "shapes": [indices],
"reps": N, "tests": 0|1|2 (seeds per test case), "check": bool, "fresh": bool}. Correctness first:
the judge's 16 test cases at `tests` seeds, exactly as harness.gate runs them. Then timing, under
the box GPU lock (harness/remote.py): quick mode times the kernel's graph at `reps` cold-L2
replays against SGLang's cached medians (measured at warm-up, 30 reps); judge mode pairs it with
SGLang's graph in alternating order at `reps` (default 30) like harness.bench, with the empty-graph
overhead subtracted from both. The result has one row per shape (ours, SGLang, ratio), the judge's
score formula over the shapes measured (harness.bench.score), and the test verdicts.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
BOX_DIR = WORK / "runs" / "box"
SOCK = BOX_DIR / "worker.sock"
LOG = BOX_DIR / "worker.log"
READY_MARK = "[worker] ready "
DONE_MARK = "[worker] done "
RESULT_MARK = "[worker] json "
EXIT_MARK = "[worker] exit "
TEST_SEED = 1000
SEED_OFFSETS = (0, 7919)  # the gate's test seeds, then its "fresh inputs" seeds
CUDA_WORDS = ("CUDA error", "illegal memory", "device-side assert", "unspecified launch failure", "cudaError", "CUDA out of memory", "misaligned address")


def log(msg: str) -> None:
    BOX_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


# ====================================================================================== the child
class Child:
    def __init__(self, problem: str):
        import torch
        from . import bench as B
        from .gate import load_problem, make_input, clone_tree
        self.torch, self.B = torch, B
        self.problem = problem
        self.ref, self.spec = load_problem(problem)
        self.has_weights = bool(self.spec.get("has_weights"))
        if self.has_weights:
            raise SystemExit("the worker handles problems without weights (attention); use bench for the others")
        self.clone, self.make_input = clone_tree, make_input
        self.flush = torch.empty(B.FLUSH_BYTES, dtype=torch.uint8, device="cuda")
        self.overhead = B.empty_graph_us(self.flush)
        base_mod, self.base_name = B.resolve_baseline("sglang", problem)
        if base_mod is None:
            raise SystemExit("SGLang's baseline does not run here")
        self.base_mod = base_mod
        self.shapes: dict[int, dict] = {}
        self.tests: dict[tuple[int, int], dict] = {}

    def warm(self, base_reps: int = 30) -> dict:
        torch, B = self.torch, self.B
        t0 = time.time()
        for i, case in enumerate(self.spec["benchmarks"]):
            seed = int(case.get("seed", 500 + i))
            data = self.make_input(self.ref, case, seed, "cuda", None)
            base_data = self.clone(data)
            g_b, _ = B.capture(self.base_mod.kernel_fn, base_data, None, False)
            times = [max(B.timed_replay(g_b, self.flush) - self.overhead, 0.01) for _ in range(base_reps)]
            self.shapes[i] = {"case": case, "data": data, "base_data": base_data, "graph": g_b,
                              "base_med_us": statistics.median(times), "base_min_us": min(times), "base_reps": base_reps}
            print(f"[child] shape {i} ready: SGLang {statistics.median(times):.1f} us", flush=True)
        t_shapes = time.time() - t0
        for i, case in enumerate(self.spec["tests"]):
            for off in SEED_OFFSETS:
                self.tests[(i, off)] = {"case": case, "data": self.make_input(self.ref, case, TEST_SEED + i + off, "cuda", None), "seed": TEST_SEED + i + off}
        free, total = torch.cuda.mem_get_info()
        info = {"pid": os.getpid(), "warm_s": round(time.time() - t0, 1), "shapes_s": round(t_shapes, 1), "overhead_us": round(self.overhead, 2),
                "gpu": torch.cuda.get_device_name(0), "mem_used_gb": round(torch.cuda.memory_reserved() / 1e9, 1), "device_used_gb": round((total - free) / 1e9, 1),
                "baseline": self.base_name,
                "base_med_us": {i: round(s["base_med_us"], 2) for i, s in self.shapes.items()}}
        return info

    @staticmethod
    def short(e: BaseException) -> str:
        lines = traceback.format_exception(type(e), e, e.__traceback__)
        return "".join(lines[-6:]).strip()[-1200:]

    def healthy(self) -> bool:
        try:
            self.torch.cuda.synchronize()
            x = self.torch.ones(4, device="cuda")
            return bool((x.sum() == 4).item())
        except Exception:
            return False

    def run(self, job: dict) -> dict:
        torch, B = self.torch, self.B
        from .gate import load_kernel, check
        from .remote import gpu_lock
        t0 = time.time()
        phases = {}
        res = {"kernel": job["kernel"], "mode": job.get("mode", "quick"), "ok": True, "healthy": True, "shapes": [], "tests": None}
        name = Path(job["kernel"]).stem
        try:
            t = time.time()
            mod = load_kernel(WORK / job["kernel"])
            phases["load_s"] = round(time.time() - t, 2)
        except Exception as e:
            res.update(ok=False, error="import: " + self.short(e))
            print(f"[child] FAIL import: {res['error'][-400:]}", flush=True)
            res["s"] = round(time.time() - t0, 1)
            return res
        fn = mod.kernel_fn

        # ---- correctness: the judge's test cases, `tests` seeds each ----
        n_seeds = int(job.get("tests", 2))
        if n_seeds:
            t = time.time()
            cases, failed = [], []
            for (i, off), tc in sorted(self.tests.items()):
                if SEED_OFFSETS.index(off) >= n_seeds:
                    continue
                label = ", ".join(f"{k} {v}" for k, v in tc["case"].items())
                t1 = time.time()
                try:
                    d = self.clone(tc["data"])
                    out = fn(d)
                    torch.cuda.synchronize()
                    ok, msg = check(self.ref, d, out, None)
                    del d, out
                except Exception as e:
                    ok, msg = False, "exception: " + self.short(e)
                    if any(w in msg for w in CUDA_WORDS):
                        res["healthy"] = False
                ok = bool(ok)
                cases.append({"index": i, "seed": tc["seed"], "ok": ok, "msg": str(msg)[:300], "s": round(time.time() - t1, 2)})
                if not ok:
                    failed.append(cases[-1])
                    print(f"  FAIL test[{i}] seed {tc['seed']} {label}: {str(msg)[:200]}", flush=True)
                if not res["healthy"]:
                    break
            res["tests"] = {"passed": len(cases) - len(failed), "total": len(cases), "failed": failed[:16], "seeds": n_seeds}
            res["ok"] &= not failed
            phases["tests_s"] = round(time.time() - t, 1)
            print(f"[child] tests {res['tests']['passed']}/{res['tests']['total']} ({n_seeds} seed{'s' if n_seeds > 1 else ''} x 16 cases) in {phases['tests_s']} s", flush=True)
            torch.cuda.empty_cache()
            if not res["healthy"]:
                res["s"] = round(time.time() - t0, 1)
                return res

        # ---- timing, under the box GPU lock ----
        want = job.get("shapes") or sorted(self.shapes)
        mode = job.get("mode", "quick")
        reps = int(job.get("reps") or (7 if mode == "quick" else 30))
        do_check = job.get("check", True)
        t_lock = time.time()
        with gpu_lock(f"try {name} ({mode}, {len(want)} shapes)"):
            phases["lock_wait_s"] = round(time.time() - t_lock, 1)
            for i in want:
                s = self.shapes[i]
                case = s["case"]
                entry = {"index": i, "case": case, "load": case.get("load", f"case {i}"), "weight": float(case.get("weight", 1)),
                         "base_med_us": s["base_med_us"]}
                t1 = time.time()
                try:
                    cand_data = self.clone(s["data"])
                    tc = time.time()
                    g_c, out_c = B.capture(fn, cand_data, None, False)
                    g_c.replay()
                    torch.cuda.synchronize()
                    entry["capture_s"] = round(time.time() - tc, 2)
                    if do_check:
                        ok, msg = check(self.ref, cand_data, out_c, None)
                        entry["check"] = {"ok": bool(ok), "msg": str(msg)[:300]}
                        res["ok"] &= bool(ok)
                    cand_t, base_t = [], []
                    if mode == "judge":
                        for r in range(reps):
                            first, second = (g_c, s["graph"]) if r % 2 == 0 else (s["graph"], g_c)
                            t_a = B.timed_replay(first, self.flush)
                            t_b = B.timed_replay(second, self.flush)
                            tcand, tbase = (t_a, t_b) if r % 2 == 0 else (t_b, t_a)
                            cand_t.append(max(tcand - self.overhead, 0.01))
                            base_t.append(max(tbase - self.overhead, 0.01))
                        entry["base_med_us"] = statistics.median(base_t)
                        entry["ratios"] = B.paired_ratios(base_t, cand_t)
                        entry["speedup"] = statistics.median(entry["ratios"]) if entry["ratios"] else float("nan")
                    else:
                        for _ in range(reps):
                            cand_t.append(max(B.timed_replay(g_c, self.flush) - self.overhead, 0.01))
                        entry["speedup"] = s["base_med_us"] / statistics.median(cand_t)
                        entry["ratios"] = [s["base_med_us"] / x for x in cand_t]
                    entry["cand_med_us"] = statistics.median(cand_t)
                    entry["cand_min_us"] = min(cand_t)
                    entry["reps"] = reps
                    del g_c, out_c, cand_data
                except Exception as e:
                    entry["error"] = self.short(e)
                    res["ok"] = False
                    if any(w in entry["error"] for w in CUDA_WORDS):
                        res["healthy"] = False
                entry["s"] = round(time.time() - t1, 2)
                res["shapes"].append(entry)
                lab = f"[{i}] {entry['load']:<10} {case.get('layer', ''):<8}"
                if "error" in entry:
                    print(f"  {lab} FAIL: {entry['error'][-300:]}", flush=True)
                else:
                    chk = entry.get("check", {}).get("ok", True)
                    print(f"  {lab} ours {entry['cand_med_us']:8.1f} us  SGLang {entry['base_med_us']:8.1f} us  ratio {entry['speedup']:.3f}x"
                          f"{'' if chk else '  CHECK FAILED'}  (capture {entry['capture_s']} s)", flush=True)
                torch.cuda.empty_cache()
                if not res["healthy"]:
                    break
        timed = [s for s in res["shapes"] if "speedup" in s]
        if timed:
            sc = B.score(timed)
            res["score"] = {"speedup": sc["speedup"], "ci": sc["ci"], "loads": sc["loads"], "shapes": len(timed), "of": len(self.spec["benchmarks"])}
        res["phases"] = phases
        res["s"] = round(time.time() - t0, 1)
        if res["healthy"]:
            res["healthy"] = self.healthy()
        return res


def child_main(a) -> int:
    sys.stdout.reconfigure(line_buffering=True)
    try:
        c = Child(a.problem)
        info = c.warm()
    except BaseException as e:  # noqa: BLE001
        print(f"[child] warm-up FAILED: {Child.short(e) if isinstance(e, Exception) else e}", flush=True)
        return 1
    print(READY_MARK + json.dumps(info), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            job = json.loads(line)
        except json.JSONDecodeError:
            print(DONE_MARK + json.dumps({"ok": False, "healthy": True, "error": "bad job json"}), flush=True)
            continue
        if job.get("cmd") == "quit":
            break
        try:
            res = c.run(job)
        except BaseException as e:  # noqa: BLE001
            res = {"ok": False, "healthy": False, "error": "worker: " + (Child.short(e) if isinstance(e, Exception) else str(e))}
        print(DONE_MARK + json.dumps(res), flush=True)
    return 0


# ==================================================================================== the manager
class Worker:
    def __init__(self, problem: str, n: int):
        self.n, self.problem = n, problem
        self.state = "warming"
        self.info: dict = {}
        self.started = time.time()
        self.jobs = 0
        self.q: queue.Queue | None = None
        self.lock = threading.Lock()
        self.proc = subprocess.Popen([sys.executable, "-m", "harness.worker", "child", "--problem", problem], cwd=WORK,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                     errors="replace", start_new_session=True)
        threading.Thread(target=self.reader, daemon=True).start()

    def reader(self):
        for line in self.proc.stdout:
            if line.startswith(READY_MARK):
                try:
                    self.info = json.loads(line[len(READY_MARK):])
                except json.JSONDecodeError:
                    self.info = {}
                self.state = "ready"
                log(f"worker {self.n} ready in {self.info.get('warm_s')} s, {self.info.get('mem_used_gb')} GB")
                continue
            q = self.q
            if q is not None:
                q.put(line)
            elif self.state == "warming":
                log(f"worker {self.n}: {line.rstrip()[:200]}")
        rc = self.proc.wait()
        self.state = "dead"
        log(f"worker {self.n} exited {rc}")
        q = self.q
        if q is not None:
            q.put(DONE_MARK + json.dumps({"ok": False, "healthy": False, "error": f"the worker process died (exit {rc})"}))

    def kill(self):
        self.state = "dead"
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def describe(self) -> dict:
        return {"n": self.n, "state": self.state, "pid": self.proc.pid, "age_s": round(time.time() - self.started), "jobs": self.jobs,
                "warm_s": self.info.get("warm_s"), "mem_gb": self.info.get("mem_used_gb")}


class Manager:
    def __init__(self, problem: str, pool: int, timeout: float):
        self.problem, self.pool, self.timeout = problem, pool, timeout
        self.workers: list[Worker] = []
        self.counter = 0
        self.stopping = False
        self.lock = threading.Lock()
        self.started = time.time()
        self.served = 0

    def spawner(self):
        while not self.stopping:
            with self.lock:
                self.workers = [w for w in self.workers if w.state != "dead"]
                live = [w for w in self.workers if w.state in ("warming", "ready", "busy")]  # the pool is the total alive (about 17 GB each)
                if len(live) < self.pool:
                    self.counter += 1
                    self.workers.append(Worker(self.problem, self.counter))
                    log(f"spawned worker {self.counter} ({len(live) + 1}/{self.pool} warm or warming)")
            time.sleep(1.0)

    def take_ready(self, fresh: bool) -> Worker | None:
        with self.lock:
            for w in self.workers:
                if w.state == "ready" and (not fresh or w.jobs == 0):
                    w.state = "busy"
                    return w
        return None

    def status(self) -> dict:
        with self.lock:
            return {"problem": self.problem, "pool": self.pool, "up_s": round(time.time() - self.started), "served": self.served,
                    "workers": [w.describe() for w in self.workers], "pid": os.getpid()}

    def handle(self, conn: socket.socket):
        f = conn.makefile("rwb", buffering=0)
        try:
            line = f.readline().decode("utf-8", errors="replace").strip()
            job = json.loads(line) if line else {}
        except (json.JSONDecodeError, OSError):
            job = {}

        def send(s: str):
            try:
                f.write((s if s.endswith("\n") else s + "\n").encode("utf-8"))
            except OSError:
                pass

        cmd = job.get("cmd")
        if cmd == "status":
            send(json.dumps(self.status()))
            conn.close()
            return
        if cmd == "stop":
            self.stopping = True
            with self.lock:
                for w in self.workers:
                    w.kill()
            send("stopping")
            conn.close()
            log("stop requested")
            os._exit(0)
        if not job.get("kernel"):
            send(RESULT_MARK + json.dumps({"ok": False, "error": "no kernel in the job"}))
            send(EXIT_MARK + "2")
            conn.close()
            return
        t0, last = time.time(), 0.0
        w = None
        while w is None:
            w = self.take_ready(bool(job.get("fresh")))
            if w is None:
                if time.time() - last >= 5:
                    st = self.status()["workers"]
                    send(f"[worker] waiting for a warm worker: {sum(1 for x in st if x['state'] == 'warming')} warming, "
                         f"{sum(1 for x in st if x['state'] == 'busy')} busy ({int(time.time() - t0)} s)")
                    last = time.time()
                if time.time() - t0 > self.timeout:
                    send(RESULT_MARK + json.dumps({"ok": False, "error": "no worker became ready in time"}))
                    send(EXIT_MARK + "3")
                    conn.close()
                    return
                time.sleep(0.25)
        send(f"[worker] trial on worker {w.n} (warm for {int(time.time() - w.started)} s, {w.jobs} earlier trial{'s' if w.jobs != 1 else ''})")
        q: queue.Queue = queue.Queue()
        w.q = q
        try:
            w.proc.stdin.write(json.dumps(job) + "\n")
            w.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            q.put(DONE_MARK + json.dumps({"ok": False, "healthy": False, "error": "could not hand the job to the worker"}))
        result = None
        t1 = time.time()
        while True:
            try:
                line = q.get(timeout=1.0)
            except queue.Empty:
                if time.time() - t1 > self.timeout:
                    result = {"ok": False, "healthy": False, "error": f"the trial ran past {self.timeout:.0f} s; the worker is killed"}
                    break
                continue
            if line.startswith(DONE_MARK):
                try:
                    result = json.loads(line[len(DONE_MARK):])
                except json.JSONDecodeError:
                    result = {"ok": False, "healthy": False, "error": "bad result json"}
                break
            send(line)
        w.q = None
        w.jobs += 1
        self.served += 1
        if result.get("healthy", False) and w.state == "busy":
            w.state = "ready"
        else:
            send(f"[worker] worker {w.n} is retired ({'unhealthy' if not result.get('healthy', False) else 'gone'}); a fresh one is warming")
            w.kill()
        result["worker"] = w.n
        send(RESULT_MARK + json.dumps(result))
        send(EXIT_MARK + ("0" if result.get("ok") else "1"))
        conn.close()

    def serve(self):
        BOX_DIR.mkdir(parents=True, exist_ok=True)
        if SOCK.exists():
            SOCK.unlink()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(SOCK))
        srv.listen(16)
        (BOX_DIR / "worker.pid").write_text(str(os.getpid()))
        log(f"serving {self.problem}, pool {self.pool}, pid {os.getpid()}")
        threading.Thread(target=self.spawner, daemon=True).start()
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=self.handle, args=(conn,), daemon=True).start()


# ===================================================================================== the client
def connect(wait_s: float = 30.0) -> socket.socket | None:
    t0 = time.time()
    while time.time() - t0 < wait_s:
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(str(SOCK))
            return s
        except OSError:
            time.sleep(0.5)
    return None


def request(obj: dict, stream: bool = True, wait_s: float = 30.0) -> tuple[int, dict | None, str]:
    s = connect(wait_s)
    if s is None:
        return 4, None, "no worker server"
    f = s.makefile("rwb", buffering=0)
    f.write((json.dumps(obj) + "\n").encode("utf-8"))
    rc, result, text = 0, None, []
    for raw in f:
        line = raw.decode("utf-8", errors="replace")
        if line.startswith(RESULT_MARK):
            try:
                result = json.loads(line[len(RESULT_MARK):])
            except json.JSONDecodeError:
                result = None
        elif line.startswith(EXIT_MARK):
            rc = int(line[len(EXIT_MARK):].strip() or 1)
        elif stream:
            sys.stdout.write(line)
            sys.stdout.flush()
        text.append(line)
    s.close()
    return rc, result, "".join(text)


def server_alive() -> bool:
    s = connect(wait_s=0.1)
    if s is None:
        return False
    s.close()
    return True


def ensure_server(problem: str, pool: int) -> bool:
    """Start the manager as a daemon if its socket is dead; True when it was started now."""
    if server_alive():
        return False
    BOX_DIR.mkdir(parents=True, exist_ok=True)
    if SOCK.exists():
        SOCK.unlink()
    out = open(BOX_DIR / "serve.out", "ab")
    subprocess.Popen([sys.executable, "-m", "harness.worker", "serve", "--problem", problem, "--pool", str(pool)], cwd=WORK,
                     stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the warm worker")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve"); s.add_argument("--problem", default="muse_attention_decode"); s.add_argument("--pool", type=int, default=2); s.add_argument("--timeout", type=float, default=900)
    s = sub.add_parser("child"); s.add_argument("--problem", default="muse_attention_decode")
    s = sub.add_parser("run"); s.add_argument("--job-b64", required=True); s.add_argument("--problem", default="muse_attention_decode"); s.add_argument("--pool", type=int, default=2)
    s = sub.add_parser("ensure"); s.add_argument("--problem", default="muse_attention_decode"); s.add_argument("--pool", type=int, default=2)
    sub.add_parser("status")
    sub.add_parser("stop")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        Manager(a.problem, a.pool, a.timeout).serve()
        return 0
    if a.cmd == "child":
        return child_main(a)
    if a.cmd == "ensure":
        started = ensure_server(a.problem, a.pool)
        print(f"[worker] {'started the server (workers warming, about 40 s)' if started else 'server up'}", flush=True)
        return 0
    if a.cmd == "run":
        job = json.loads(base64.b64decode(a.job_b64).decode("utf-8"))
        if ensure_server(a.problem, a.pool):
            print("[worker] server started; the first worker warms up (torch, the reference's inputs, SGLang's graphs: about 40 s)", flush=True)
        rc, result, _ = request(job)
        print(RESULT_MARK + json.dumps(result or {"ok": False, "error": "no result"}), flush=True)
        return rc
    if a.cmd == "status":
        if not server_alive():
            print("not running")
            return 1
        _, _, text = request({"cmd": "status"}, stream=False, wait_s=5)
        try:
            st = json.loads(text.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            print(text)
            return 1
        print(f"pool {st['pool']} for {st['problem']}, up {st['up_s']} s, {st['served']} trials served")
        for w in st["workers"]:
            print(f"  worker {w['n']}: {w['state']:<8} pid {w['pid']} age {w['age_s']} s, {w['jobs']} trials" + (f", warm in {w['warm_s']} s, {w['mem_gb']} GB" if w.get("warm_s") else ""))
        return 0
    if a.cmd == "stop":
        if not server_alive():
            print("not running")
            return 0
        request({"cmd": "stop"}, stream=False, wait_s=5)
        print("stopped")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
