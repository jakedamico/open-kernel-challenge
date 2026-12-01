"""Compare a box bench with a judge record, shape by shape, as ratios to SGLang (the box is an H100,
so absolute times differ; what should transfer is the ratio):

    python tools/box_calibrate.py runs/<bench id> runs/<check id> [--kernel name]

The bench id is a `bench --where box` run (runs/<id>/bench.json; with several kernels, --kernel
picks one, default the first). The check id is a judge run (runs/<id>/job.json, its benchmark
records: SGLang's median is baseline_us / ratio... no: the judge's records carry our runs_ns and
the paired ratios; SGLang's time per shape is ours x the median ratio). Prints, per shape: the
judge's ours/SGLang/ratio, the box's, and the box ratio over the judge ratio; a shape whose ratios
agree within 5 percent "transfers". Run ids may be given with or without the runs/ prefix.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def judge_shapes(job: dict) -> list[dict]:
    out = []
    for rec in (job.get("result") or {}).get("records") or []:
        if rec.get("event") != "benchmark":
            continue
        ratios = rec.get("ratios") or []
        # median_ns and baseline_ns are net of the replay overhead (replay_overhead.overhead_ns, about 4 us);
        # speedup is the judge's paired ratio for the shape. Older records: fall back to the raw runs.
        ours_us = rec["median_ns"] / 1000.0 if rec.get("median_ns") else (statistics.median(rec["runs_ns"]) / 1000.0 if rec.get("runs_ns") else None)
        ratio = rec.get("speedup") or (statistics.median(ratios) if ratios else None)
        sglang_us = rec["baseline_ns"] / 1000.0 if rec.get("baseline_ns") else (ours_us * ratio if ours_us and ratio else None)
        out.append({"index": rec.get("index"), "case": rec.get("case") or {}, "ours_us": ours_us, "ratio": ratio,
                    "sglang_us": sglang_us, "n": len(ratios), "overhead_us": (rec.get("replay_overhead") or {}).get("overhead_ns", 0) / 1000.0})
    return out


def bench_shapes(bench: dict, kernel: str | None) -> tuple[str, list[dict]]:
    cands = bench.get("candidates") or [bench]
    c = next((c for c in cands if kernel and kernel in c.get("name", c.get("kernel", ""))), cands[0])
    out = []
    for s in c.get("shapes", []):
        out.append({"index": s["index"], "case": s.get("case") or {}, "ours_us": s.get("cand_med_us"), "sglang_us": s.get("base_med_us"),
                    "ratio": s.get("speedup"), "n": len(s.get("ratios") or [])})
    return c.get("name") or Path(c.get("kernel", "?")).stem, out


def label(case: dict) -> str:
    kind = "verify" if case.get("q_len") else "decode"
    return f"{kind} b{case.get('batch')} {case.get('layer')}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("check")
    ap.add_argument("--kernel", default=None)
    ap.add_argument("--tol", type=float, default=0.05, help="a shape transfers when |box/judge - 1| is within this")
    a = ap.parse_args(argv)
    bdir = ROOT / "runs" / Path(a.bench).name
    cdir = ROOT / "runs" / Path(a.check).name
    bench = json.loads((bdir / "bench.json").read_text(encoding="utf-8"))
    job = json.loads((cdir / "job.json").read_text(encoding="utf-8"))
    name, box = bench_shapes(bench, a.kernel)
    judge = {s["index"]: s for s in judge_shapes(job)}
    gpu = bench.get("gpu", "?")
    jgpu = ((job.get("result") or {}).get("gpu")) or "judge"
    print(f"{name}: box {bdir.name} on {gpu}  vs  judge {cdir.name} on {jgpu} (times in us, net of overhead; ratio = SGLang / ours)\n")
    print(f"{'shape':<22} {'judge ours':>10} {'sglang':>8} {'ratio':>6} | {'box ours':>9} {'sglang':>8} {'ratio':>6} | {'box/judge':>9}  transfers")
    agree, total, box_ratios, judge_ratios = 0, 0, [], []
    for s in box:
        j = judge.get(s["index"])
        if not j or not s.get("ratio") or not j.get("ratio"):
            print(f"{label(s['case']):<22} (no pair)")
            continue
        rel = s["ratio"] / j["ratio"]
        ok = abs(rel - 1) <= a.tol
        agree += ok
        total += 1
        box_ratios.append(s["ratio"])
        judge_ratios.append(j["ratio"])
        print(f"{label(s['case']):<22} {j['ours_us']:>10.1f} {j['sglang_us']:>8.1f} {j['ratio']:>6.3f} | {s['ours_us']:>9.1f} {s['sglang_us']:>8.1f} {s['ratio']:>6.3f} | {rel:>9.3f}  "
              f"{'yes' if ok else 'NO'}  (ours {s['ours_us'] / j['ours_us']:.2f}x the judge's time, SGLang {s['sglang_us'] / j['sglang_us']:.2f}x)")
    if total:
        print(f"\n{agree} of {total} shapes transfer within {a.tol:.0%}; box geomean of the shape ratios "
              f"{statistics.geometric_mean(box_ratios):.3f} vs judge {statistics.geometric_mean(judge_ratios):.3f}; "
              f"box score {bench.get('speedup', float('nan')):.4f}x vs judge {(job.get('result') or {}).get('speedup', float('nan')):.4f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
