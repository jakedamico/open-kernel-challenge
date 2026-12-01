"""Wrap a kernel file into a measurement submission: the same kernel, plus an import-time block
that times the kernel's own tunables on synthetic inputs of the scored shapes and prints a table,
so ONE check run on the judge's H200 returns a tuning sweep in its log tail along with the score.

    python tools/measure_wrap.py kernels/muse_attention_decode/v004_swept.py \
        --grid "NUM_STAGES=2,3;BLOCK_DECODE=64,128" --shapes "32x1,32x8,1x1" --reps 8 \
        -o kernels/muse_attention_decode/v004_measure.py

Only for `check` runs (off the board), never scored ones: the measurement happens before the
judge's own timing and touches nothing of the harness (no reference import, no harness I/O, no
timing patches), but a board entry should be the plain kernel. The run's 15-minute limit
includes this block, so keep the grid small; each configuration recompiles the kernel.

The synthetic inputs copy the reference's layout (problems/muse_attention_decode/template.py)
with random contents: page size 1, scattered physical pages, lengths within 7.5% of 80K. They
are for timing, not correctness; the gate checks correctness.
"""
from __future__ import annotations

import argparse
from pathlib import Path

BLOCK = r'''

# ---- measurement at import (check runs only): tunables x shapes on this GPU, printed ----------
def _okc_measure():
    import itertools, statistics, math
    import torch
    dev = torch.device("cuda")
    grid_spec = __GRID__
    shapes = __SHAPES__
    reps = __REPS__
    names = [k for k, _ in grid_spec]
    defaults = {k: globals()[k] for k in names}
    combos = [dict(zip(names, vals)) for vals in itertools.product(*[v for _, v in grid_spec])] if grid_spec else [{}]
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    gen = torch.Generator(device=dev).manual_seed(1234)

    def inputs(batch, q_len, ctx, layer):
        hq, hkv, d, page = 16, 2, 64, 1
        spread = 0.075
        u = torch.rand((batch,), generator=gen, device=dev)
        seq = (ctx * (1 + spread * (2 * u - 1))).long().clamp(1, math.ceil(ctx * (1 + spread)))
        max_pages = math.ceil(ctx * (1 + spread)) + q_len
        total = batch * max_pages
        perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
        table = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)
        need = seq + q_len
        offs = torch.cumsum(need, 0) - need
        for b in range(batch):
            n, o = int(need[b]), int(offs[b])
            table[b, :n] = perm[o:o + n]
        k_cache = (torch.randn((total, page, hkv, d), generator=gen, device=dev)).to(torch.float8_e4m3fn)
        v_cache = (torch.randn((total, page, hkv, d), generator=gen, device=dev)).to(torch.float8_e4m3fn)
        qkv = torch.randn((batch, q_len, (2 * hq + 2 * hkv) * d), generator=gen, device=dev).to(torch.bfloat16)
        pos = (seq[:, None] + torch.arange(q_len, device=dev)).reshape(-1)
        loc = (torch.gather(table.long(), 1, pos.view(batch, q_len) // page) * page + pos.view(batch, q_len) % page).reshape(-1)
        return {
            "qkv": qkv, "positions": pos, "cache_loc": loc,
            "cache_seqlens": (seq + q_len).to(torch.int32),
            "cu_seqlens_q": torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=dev),
            "scheduler_metadata": None, "k_cache": k_cache, "v_cache": v_cache,
            "k_scale": torch.tensor(1.0, device=dev), "v_scale": torch.tensor(1.0, device=dev),
            "page_table": table, "seq_lens": seq.to(torch.int32),
            "config": {"batch": batch, "q_len": q_len, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": d,
                       "page_size": page, "window": 2048 if layer == "sliding" else 0,
                       "rope_theta": 500000.0 if layer == "sliding" else 0.0, "qk_scale_factor": 5.4730064863875,
                       "sm_scale": 0.125, "kv_scale": 1.0},
        }

    def replay_us(g):
        flush.sum()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        return s.elapsed_time(e) * 1000.0

    cases = []
    for spec in shapes:
        b, l = (int(x) for x in spec.split("x"))
        for layer in ("sliding", "full"):
            cases.append((f"b{b} L{l} {layer}", b, l, layer))
    print(f"[measure] {torch.cuda.get_device_name(0)}: {len(combos)} configs x {len(cases)} shapes x {reps} reps", flush=True)
    datas = {c[0]: inputs(c[1], c[2], 80000, c[3]) for c in cases}
    rows = []
    for combo in combos:
        for k, v in combo.items():
            globals()[k] = v
        us = {}
        for name, _, _, _ in cases:
            data = datas[name]
            try:
                for _ in range(2):
                    kernel_fn(data)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    kernel_fn(data)
                g.replay()
                torch.cuda.synchronize()
                us[name] = statistics.median(replay_us(g) for _ in range(reps))
                del g
            except Exception as e:
                us[name] = float("nan")
                print(f"[measure] {combo} {name}: {type(e).__name__}: {str(e)[:120]}", flush=True)
        rows.append((combo, us))
        print("[measure] " + str(combo) + "  " + "  ".join(f"{n}: {t:8.1f}" for n, t in us.items()), flush=True)
    for k, v in defaults.items():
        globals()[k] = v
    torch.cuda.synchronize()
    del datas, flush
    torch.cuda.empty_cache()


try:
    _okc_measure()
except Exception as _e:
    print(f"[measure] skipped: {type(_e).__name__}: {str(_e)[:200]}", flush=True)
'''


def parse_grid(spec: str) -> list[tuple[str, list]]:
    out = []
    for part in [p for p in spec.split(";") if p.strip()]:
        name, _, values = part.partition("=")
        vals = []
        for v in values.split(","):
            v = v.strip()
            vals.append(int(v) if v.lstrip("-").isdigit() else float(v) if v.replace(".", "", 1).lstrip("-").isdigit() else v)
        out.append((name.strip(), vals))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel")
    ap.add_argument("--grid", default="", help='"NAME=v1,v2;NAME2=v3" over the kernel\'s module globals')
    ap.add_argument("--shapes", default="32x1,32x8,1x1", help="comma-separated batch x q_len; each is timed sliding and full")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    src = Path(a.kernel).read_text(encoding="utf-8")
    block = (BLOCK.replace("__GRID__", repr(parse_grid(a.grid)))
             .replace("__SHAPES__", repr([s.strip() for s in a.shapes.split(",") if s.strip()]))
             .replace("__REPS__", str(a.reps)))
    Path(a.out).write_text(src.rstrip("\n") + "\n" + block, encoding="utf-8", newline="\n")
    print(f"wrote {a.out}: {Path(a.kernel).name} + import-time measurement of {a.grid or 'the defaults'} on {a.shapes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
