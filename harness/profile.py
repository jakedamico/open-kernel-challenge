"""`profile`: Nsight Compute on one scored shape of a kernel, with a fixed metric set and a short
summary. Runs INSIDE the container (harness/remote.py starts it under the GPU lock):

    python -m harness.profile <problem> <kernel> --shape 5 [--sections ...] [--json out]

The driver runs `ncu` around a second copy of itself (--target), which builds the shape's inputs,
calls kernel_fn twice to compile and warm up, then once more inside an NVTX range `okc_profile`;
ncu profiles only the kernels in that range (--nvtx-include), replaying each for its sections with
the caches flushed between passes (cold L2, as the judge times) and the clocks left alone
(--clock-control none, so durations compare with bench; ncu's default would lock base clocks).

Sections: SpeedOfLight (DRAM, L2, L1 and SM throughput), LaunchStats (registers, shared memory,
grid, waves), Occupancy (achieved and theoretical, what limits it), WarpStateStats (the stall
reasons, cycles per issued instruction), SchedulerStats (issue active, eligible warps),
MemoryWorkloadAnalysis (bytes moved), InstructionStats (instructions executed). The raw CSV is
kept whole in the JSON; the summary picks the metrics named in SUMMARY.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
SECTIONS = ["SpeedOfLight", "LaunchStats", "Occupancy", "WarpStateStats", "SchedulerStats", "MemoryWorkloadAnalysis", "InstructionStats"]
STALLS = ["long_scoreboard", "short_scoreboard", "wait", "barrier", "math_pipe_throttle", "mio_throttle", "lg_throttle", "not_selected",
          "selected", "no_instruction", "dispatch_stall", "membar", "branch_resolving", "imc_miss", "drain", "misc", "sleeping", "tex_throttle", "gmma"]
EXTRA_METRICS = ["dram__bytes_read.sum", "dram__bytes_write.sum"]  # not in the sections; asked for explicitly
SUMMARY = {
    "time": "gpu__time_duration.sum",
    "dram_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_read": "dram__bytes_read.sum",
    "dram_write": "dram__bytes_write.sum",
    "dram_bps": "dram__bytes.sum.per_second",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "l2_pct": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1_pct": "l1tex__throughput.avg.pct_of_peak_sustained_active",
    "l2_hit": "lts__t_sector_hit_rate.pct",
    "spill_inst": "sass__inst_executed_register_spilling",
    "spill_local_bytes": "sass__inst_executed_register_spilling_mem_local",
    "issue_active": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "eligible": "smsp__warps_eligible.avg.per_cycle_active",
    "active_warps": "smsp__warps_active.avg.per_cycle_active",
    "no_eligible_pct": "smsp__issue_inst0.avg.pct_of_peak_sustained_active",
    "occ_achieved": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "occ_theoretical": "sm__maximum_warps_per_active_cycle_pct",
    "regs": "launch__registers_per_thread",
    "smem_static": "launch__shared_mem_per_block_static",
    "smem_dynamic": "launch__shared_mem_per_block_dynamic",
    "grid": "launch__grid_size",
    "block": "launch__block_size",
    "waves": "launch__waves_per_multiprocessor",
    "limit_regs": "launch__occupancy_limit_registers",
    "limit_smem": "launch__occupancy_limit_shared_mem",
    "limit_warps": "launch__occupancy_limit_warps",
    "cpi": "smsp__average_warp_latency_per_inst_issued.ratio",
    "inst": "smsp__inst_executed.sum",
    "sass_inst": "sm__sass_inst_executed.sum",
}


# ---- the target (inside ncu) -------------------------------------------------------------------
def target(problem: str, kernel: str, shape: int, warmups: int) -> int:
    import torch
    from .gate import load_problem, load_kernel, make_input, clone_tree
    ref, spec = load_problem(problem)
    case = spec["benchmarks"][shape]
    data = make_input(ref, case, int(case.get("seed", 500 + shape)), "cuda", None)
    mod = load_kernel(WORK / kernel)
    for _ in range(warmups):
        mod.kernel_fn(clone_tree(data))
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push("okc_profile")
    mod.kernel_fn(data)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    return 0


# ---- the CSV -----------------------------------------------------------------------------------------
def parse_raw_csv(text: str) -> list[dict]:
    """ncu --csv --page raw: a metric-name header, a unit row, then one row per profiled kernel."""
    lines = [l for l in text.splitlines() if l.startswith('"') or l.startswith("ID,")]
    if len(lines) < 3:
        return []
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    names, units, data = rows[0], rows[1], rows[2:]
    out = []
    for r in data:
        if len(r) != len(names):
            continue
        d = {}
        for n, u, v in zip(names, units, r):
            d[n] = {"value": v, "unit": u}
        out.append(d)
    return out


def num(cell) -> float | None:
    if not cell:
        return None
    v = str(cell["value"]).replace(",", "")
    try:
        return float(v)
    except ValueError:
        return None


def scaled(cell, to: str) -> float | None:
    """A value in `to` units (us for time, GB for bytes, GB/s for rates) from ncu's unit string."""
    if not cell:
        return None
    v = num(cell)
    if v is None:
        return None
    u = (cell["unit"] or "").lower()
    if to == "us":
        return v * {"ns": 1e-3, "nsecond": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3, "s": 1e6, "second": 1e6}.get(u, 1.0)
    if to == "mb":
        return v * {"byte": 1e-6, "kbyte": 1e-3, "mbyte": 1.0, "gbyte": 1e3, "kbyte/block": 1e-3, "byte/block": 1e-6}.get(u, 1e-6)
    if to == "tbps":
        return v * {"byte/s": 1e-12, "byte/second": 1e-12, "kbyte/s": 1e-9, "kbyte/second": 1e-9, "mbyte/s": 1e-6, "mbyte/second": 1e-6, "gbyte/s": 1e-3, "gbyte/second": 1e-3, "tbyte/s": 1.0, "tbyte/second": 1.0}.get(u, 1e-12)
    if to == "kb":
        return v * {"byte": 1e-3, "byte/block": 1e-3, "kbyte": 1.0, "kbyte/block": 1.0, "mbyte": 1e3}.get(u, 1e-3)
    return v


def summarize_kernel(d: dict) -> dict:
    g = lambda k: d.get(SUMMARY[k])  # noqa: E731
    s = {"kernel": (d.get("Kernel Name") or {}).get("value", "?"), "id": (d.get("ID") or {}).get("value")}
    s["time_us"] = scaled(g("time"), "us")
    s["dram_pct"] = num(g("dram_pct"))
    s["dram_read_mb"] = scaled(g("dram_read"), "mb")
    s["dram_write_mb"] = scaled(g("dram_write"), "mb")
    s["dram_tbps"] = scaled(g("dram_bps"), "tbps")
    for k in ("sm_pct", "l2_pct", "l2_hit", "l1_pct", "issue_active", "eligible", "active_warps", "no_eligible_pct", "occ_achieved", "occ_theoretical",
              "regs", "grid", "block", "waves", "limit_regs", "limit_smem", "limit_warps", "cpi", "inst", "sass_inst", "spill_inst", "spill_local_bytes"):
        s[k] = num(g(k))
    s["smem_static_kb"] = scaled(g("smem_static"), "kb")
    s["smem_dynamic_kb"] = scaled(g("smem_dynamic"), "kb")
    stalls = {}
    for r in STALLS:
        cell = d.get(f"smsp__average_warps_issue_stalled_{r}_per_issue_active.ratio")
        v = num(cell)
        if v is not None:
            stalls[r] = v
    s["stalls"] = dict(sorted(stalls.items(), key=lambda kv: -kv[1]))
    return s


def fmt(v, spec=".1f", suffix="") -> str:
    return "?" if v is None else f"{v:{spec}}{suffix}"


def render(shape_label: str, kernels: list[dict]) -> str:
    out = [f"profile {shape_label}: {len(kernels)} kernel launch{'es' if len(kernels) != 1 else ''} in the timed call"
           + (f", {sum(k['time_us'] or 0 for k in kernels):.1f} us of kernel time" if kernels else "")]
    for k in kernels:
        name = re.sub(r"\(.*", "", k["kernel"])[:60]
        # ncu can report spill instructions with no local-memory byte count (v063 and cuda-decode's kernel, Oct 29): print what exists
        spills = (f"  SPILLS {k['spill_inst']:.0f} inst" + (f", {k['spill_local_bytes']:.0f} B local" if k.get("spill_local_bytes") is not None else "")
                  if k.get("spill_inst") else "  no spills")
        out.append(f"  {name}  grid {fmt(k['grid'], '.0f')} x block {fmt(k['block'], '.0f')}  regs {fmt(k['regs'], '.0f')}{spills}  "
                   f"smem {fmt(k['smem_static_kb'])} KB static + {fmt(k['smem_dynamic_kb'])} dyn  waves {fmt(k['waves'], '.2f')}")
        out.append(f"    time {fmt(k['time_us'])} us | DRAM {fmt(k['dram_pct'])}% of peak ({fmt(k['dram_tbps'], '.2f')} TB/s: {fmt(k['dram_read_mb'])} MB read, "
                   f"{fmt(k['dram_write_mb'])} MB written) | L2 {fmt(k['l2_pct'])}% (hit {fmt(k['l2_hit'])}%) | L1 {fmt(k['l1_pct'])}% | SM {fmt(k['sm_pct'])}%")
        lim = []
        for key, what in (("limit_regs", "registers"), ("limit_smem", "shared"), ("limit_warps", "warps")):
            if k.get(key) is not None:
                lim.append(f"{what} {k[key]:.0f}")
        out.append(f"    issue active {fmt(k['issue_active'])}% | no eligible warp {fmt(k['no_eligible_pct'])}% of cycles | eligible {fmt(k['eligible'], '.2f')} of "
                   f"{fmt(k['active_warps'], '.2f')} active warps per scheduler | occupancy {fmt(k['occ_achieved'])}% achieved, {fmt(k['occ_theoretical'])}% theoretical"
                   + (f" (block limits: {', '.join(lim)})" if lim else ""))
        if k["stalls"]:
            top = list(k["stalls"].items())[:6]
            out.append(f"    stalls (warps stalled per issue): " + ", ".join(f"{r} {v:.1f}" for r, v in top)
                       + (f" | warp cycles per issued instruction {k['cpi']:.1f}" if k.get("cpi") else "")
                       + (f" | {k['inst']:.3g} warp instructions" if k.get("inst") else ""))
    return "\n".join(out)


# ---- the driver --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ncu on one shape of a kernel")
    ap.add_argument("problem")
    ap.add_argument("kernel")
    ap.add_argument("--shape", type=int, default=5, help="scored shape index (default 5: b32 full decode)")
    ap.add_argument("--sections", default=",".join(SECTIONS))
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--launch-count", type=int, default=12, help="at most this many kernels profiled in the range")
    ap.add_argument("--clock-control", default="none", choices=["none", "base"])
    ap.add_argument("--target", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--json", default="")
    ap.add_argument("--csv", default="", help="keep ncu's raw CSV here")
    a = ap.parse_args(argv)
    if a.target:
        return target(a.problem, a.kernel, a.shape, a.warmups)

    import torch
    from .gate import load_problem
    _, spec = load_problem(a.problem)
    case = spec["benchmarks"][a.shape]
    label = f"[{a.shape}] " + ", ".join(f"{k} {v}" for k, v in case.items() if k not in ("seed", "load", "weight", "repeats"))
    t0 = time.time()
    csv_path = Path(a.csv or f"/tmp/okc-profile-{a.shape}.csv")
    cmd = ["ncu", "--nvtx", "--nvtx-include", "okc_profile/", "--launch-count", str(a.launch_count), "--clock-control", a.clock_control,
           "--cache-control", "all", "--csv", "--page", "raw", "--log-file", str(csv_path),
           *sum([["--section", s] for s in a.sections.split(",") if s], []), "--metrics", ",".join(EXTRA_METRICS),
           sys.executable, "-m", "harness.profile", a.problem, a.kernel, "--shape", str(a.shape), "--warmups", str(a.warmups), "--target"]
    print(f"profile {a.kernel} {label} on {torch.cuda.get_device_name(0)}: ncu with {a.sections}", flush=True)
    p = subprocess.run(cmd, cwd=WORK, capture_output=True, text=True, errors="replace")
    text = csv_path.read_text(encoding="utf-8", errors="replace") if csv_path.exists() else ""
    kernels = [summarize_kernel(d) for d in parse_raw_csv(text)]
    res = {"problem": a.problem, "kernel": a.kernel, "shape": a.shape, "case": case, "gpu": torch.cuda.get_device_name(0), "ncu_rc": p.returncode,
           "kernels": kernels, "s": round(time.time() - t0, 1), "ok": p.returncode == 0 and bool(kernels)}
    err = [l for l in (p.stdout + p.stderr).splitlines() if "==ERROR==" in l or "==WARNING==" in l]
    if err:
        res["ncu_messages"] = err[:20]
    if not kernels:
        tail = (p.stdout + p.stderr)[-2000:]
        print(f"ncu returned no kernel rows (exit {p.returncode}):\n{tail}", flush=True)
        res["output_tail"] = tail
    else:
        res["summary"] = render(label, kernels)
        print(res["summary"], flush=True)
    print(f"time {res['s']} s (ncu replays every kernel for each section; cold caches between passes, clocks {a.clock_control})", flush=True)
    if a.json:
        res["csv"] = text[-400000:]
        Path(a.json).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
