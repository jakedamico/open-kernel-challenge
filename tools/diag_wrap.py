"""Wrap a kernel file into a diagnostic submission: the same kernel, plus an import-time block that
checks kernel_fn against a plain-PyTorch reference (the starter's step, embedded) on cases shaped
like the judge's tests, under several settings of the kernel's module tunables, and prints one
line per (setting, case): relative L2 error per seed, the new cache rows' error, whether two runs
on the same inputs agree bitwise, and for the worst failure a per-(batch, head) error map. ONE
check run on the judge's H200 then localizes a failure that the 5070 cannot reproduce.

    python tools/diag_wrap.py kernels/muse_attention_decode/v004_swept.py \
        -o kernels/muse_attention_decode/v004_diag.py

Only for `check` runs (off the board), never scored ones. The block touches nothing of the
harness (no reference import, no harness I/O, no timing patches) and runs before the judge's own
tests; the run's 15-minute limit includes it. The reference is the starter's kernel_fn
(kernels/muse_attention_decode/v000_template.py), bf16 queries, so an FP8-query kernel shows
about 0.07 against it where a bf16 one shows about 0.001; the judge's bound is 0.15.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_CONFIGS = [
    {},
    {"NUM_STAGES": 1},
    {"NUM_WARPS": 8},
    {"MAX_SPLITS": 1},
    {"TARGET_PER_SM": 1},
    {"BLOCK_DECODE": 128, "BLOCK_VERIFY": 64},
]
# The judge's failing test shapes (Oct 29 2026) and two that pass, as controls.
DEFAULT_CASES = [
    {"batch": 4, "ctx": 3000, "heads": "tp8", "layer": "full", "q_len": 1, "page": 64},
    {"batch": 8, "ctx": 8192, "heads": "dp", "layer": "full", "q_len": 1, "page": 64, "spread": "mixed"},
    {"batch": 2, "ctx": 9000, "heads": "tp8", "layer": "full", "q_len": 1, "page": 64},
    {"batch": 1, "ctx": 10, "heads": "tp8", "layer": "sliding", "q_len": 1, "page": 64},
    {"batch": 4, "ctx": 6000, "heads": "tp8", "layer": "sliding", "q_len": 8, "page": 1},
    {"batch": 3, "ctx": 2047, "heads": "tp8", "layer": "sliding", "q_len": 1, "page": 64},
    {"batch": 2, "ctx": 20000, "heads": "tp8", "layer": "full", "q_len": 8, "page": 1},
]
DEFAULT_SEEDS = [11, 22, 33]

BLOCK = r'''

# ---- diagnostic at import (check runs only): kernel_fn against a plain-PyTorch reference ------
def _okc_ref_rms(x, eps=1e-5):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _okc_ref_rope(x, pos, theta):
    d = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device).float() / d))
    ang = pos.float()[..., None] * inv_freq
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _okc_ref_kernel(data):
    """The starter's plain-PyTorch step (kernels/muse_attention_decode/v000_template.py)."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
    pos = data["positions"].view(batch, length)
    q = _okc_ref_rms(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]
    k = _okc_ref_rms(k_in.reshape(batch, length, hkv, d))
    if cfg["rope_theta"]:
        q, k = _okc_ref_rope(q, pos, cfg["rope_theta"]), _okc_ref_rope(k, pos, cfg["rope_theta"])
    q = q.to(torch.bfloat16)
    table = data["page_table"].long()
    slots = data["cache_loc"].view(batch, length)
    k_cache = data["k_cache"].view(-1, hkv, d)
    v_cache = data["v_cache"].view(-1, hkv, d)
    k_scale, v_scale = data["k_scale"], data["v_scale"]
    k_cache[slots] = (k / k_scale).to(torch.float8_e4m3fn)
    v_cache[slots] = (v_in.reshape(batch, length, hkv, d).float() / v_scale).to(torch.float8_e4m3fn)
    t = torch.arange(table.shape[1] * page, device=q.device)
    out = torch.empty((batch, length, hq, d), dtype=torch.bfloat16, device=q.device)
    for b in range(batch):
        rows = table[b].clamp(min=0)[t // page] * page + t % page
        keys = k_cache[rows].float() * k_scale
        vals = v_cache[rows].float() * v_scale
        visible = t[None, :] <= pos[b][:, None]
        if cfg["window"]:
            visible &= t[None, :] > pos[b][:, None] - cfg["window"]
        att = torch.einsum("lkgd,skd->lkgs", q[b].view(length, hkv, hq // hkv, d).float(), keys) * cfg["sm_scale"]
        att = att.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1)
        out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(length, hq, d)
    out = _okc_ref_rms(out) * torch.sigmoid(gate.float()).view(batch, length, hq, d)
    return out.reshape(batch, length, hq * d).to(torch.bfloat16)


def _okc_diag():
    import torch
    import triton
    dev = torch.device("cuda")
    configs = __CONFIGS__
    cases = __CASES__
    seeds = __SEEDS__
    HEADS = {"tp8": (16, 2), "dp": (128, 16)}
    names = sorted({k for c in configs for k in c})
    defaults = {k: globals()[k] for k in names}

    def inputs(case, seed):
        gen = torch.Generator(device=dev).manual_seed(seed)
        hq, hkv = HEADS[case["heads"]]
        d, page, L, B, ctx = 64, case.get("page", 64), case.get("q_len", 1), case["batch"], case["ctx"]
        layer, spread, kv_scale = case["layer"], case.get("spread", "fixed"), float(case.get("kv_scale", 1.0))
        if spread == "fixed":
            seq, longest = torch.full((B,), ctx, dtype=torch.int64, device=dev), ctx
        else:
            z = torch.randn((B,), generator=gen, device=dev)
            seq, longest = (ctx * torch.exp(z - 0.5)).clamp(16, 4 * ctx).long(), 4 * ctx
        pages_per = (seq + L + page - 1) // page
        max_pages = (longest + L + page - 1) // page
        total = B * max_pages
        perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
        table = torch.full((B, max_pages), -1, dtype=torch.int32, device=dev)
        offs = torch.cumsum(pages_per, 0) - pages_per
        for b in range(B):
            n, o = int(pages_per[b]), int(offs[b])
            table[b, :n] = perm[o:o + n]
        k_cache = (torch.randn((total, page, hkv, d), generator=gen, device=dev) / kv_scale).to(torch.float8_e4m3fn)
        v_cache = (torch.randn((total, page, hkv, d), generator=gen, device=dev) / kv_scale).to(torch.float8_e4m3fn)
        q = (2 * torch.randn((B, L, hq, d), generator=gen, device=dev)).to(torch.bfloat16)
        k_new = (2 * torch.randn((B, L, hkv, d), generator=gen, device=dev)).to(torch.bfloat16)
        v_new = torch.randn((B, L, hkv, d), generator=gen, device=dev).to(torch.bfloat16)
        gate = torch.randn((B, L, hq * d), generator=gen, device=dev).to(torch.bfloat16)
        qkv = torch.cat([q.flatten(2), k_new.flatten(2), v_new.flatten(2), gate], -1)
        positions = (seq[:, None] + torch.arange(L, device=dev)).reshape(-1)
        pos = positions.view(B, L)
        cache_loc = (torch.gather(table.long(), 1, pos // page) * page + pos % page).reshape(-1)
        return {
            "qkv": qkv, "positions": positions, "cache_loc": cache_loc,
            "cache_seqlens": (seq + L).to(torch.int32),
            "cu_seqlens_q": torch.arange(0, B * L + 1, L, dtype=torch.int32, device=dev),
            "scheduler_metadata": None, "k_cache": k_cache, "v_cache": v_cache,
            "k_scale": torch.tensor(kv_scale, dtype=torch.float32, device=dev),
            "v_scale": torch.tensor(kv_scale, dtype=torch.float32, device=dev),
            "page_table": table, "seq_lens": seq.to(torch.int32),
            "config": {"batch": B, "q_len": L, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": d,
                       "page_size": page, "window": 2048 if layer == "sliding" else 0,
                       "rope_theta": 500000.0 if layer == "sliding" else 0.0, "qk_scale_factor": 5.4730064863875,
                       "sm_scale": 0.125, "kv_scale": kv_scale},
        }

    def clone(data):
        return {k: (v.clone() if isinstance(v, torch.Tensor) else (dict(v) if isinstance(v, dict) else v)) for k, v in data.items()}

    def rel(a, b):
        a, b = a.float(), b.float()
        return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()

    def label(case):
        return f"b{case['batch']} ctx{case['ctx']} {case['heads']} {case['layer'][:4]} q{case.get('q_len', 1)} p{case.get('page', 64)} {case.get('spread', 'fixed')[:3]}"

    print(f"[diag] {torch.cuda.get_device_name(0)} torch {torch.__version__} triton {triton.__version__} "
          f"SMs {torch.cuda.get_device_properties(0).multi_processor_count}; {len(configs)} configs x {len(cases)} cases x {len(seeds)} seeds", flush=True)
    refs = {}
    for ci, case in enumerate(cases):
        for seed in seeds:
            data = inputs(case, seed)
            rdata = clone(data)
            refs[(ci, seed)] = (data, _okc_ref_kernel(rdata), rdata)
    torch.cuda.synchronize()
    shown = {}  # (tag, case index) -> the first finite failure: (err, seed, output, reference)
    for combo in configs:
        for k, v in combo.items():
            globals()[k] = v
        tag = ",".join(f"{k}={v}" for k, v in combo.items()) or "defaults"
        for ci, case in enumerate(cases):
            errs, cerrs, det = [], [], True
            for seed in seeds:
                data, ref, rdata = refs[(ci, seed)]
                d1, d2 = clone(data), clone(data)
                try:
                    o1 = kernel_fn(d1)
                    o2 = kernel_fn(d2)
                    torch.cuda.synchronize()
                except Exception as e:
                    print(f"[diag] {tag} | {label(case)} | seed {seed}: {type(e).__name__}: {str(e)[:150]}", flush=True)
                    errs.append(float("nan"))
                    continue
                e = rel(o1, ref)
                errs.append(e)
                det = det and bool(torch.equal(o1, o2))
                loc = data["cache_loc"]
                hkv = data["config"]["num_kv_heads"]
                kc = rel(d1["k_cache"].view(-1, hkv, 64)[loc], rdata["k_cache"].view(-1, hkv, 64)[loc])
                vc = rel(d1["v_cache"].view(-1, hkv, 64)[loc], rdata["v_cache"].view(-1, hkv, 64)[loc])
                cerrs.append(max(kc, vc))
                if e > 0.15 and (tag, ci) not in shown:
                    shown[(tag, ci)] = (e, seed, o1.detach().clone(), ref)
            bad = any((x != x) or x > 0.15 for x in errs)
            print(f"[diag] {tag:30s} | {label(case):32s} | err " + " ".join(f"{x:.3g}" for x in errs)
                  + f" | cache {max(cerrs) if cerrs else float('nan'):.3g} | {'det' if det else 'NONDET'} | {'FAIL' if bad else 'ok'}", flush=True)
        for k, v in defaults.items():
            globals()[k] = v
    # Error maps for the first finite failure of up to four distinct cases (the defaults first).
    picked, seen = [], set()
    for (tag, ci), v in shown.items():
        if ci not in seen:
            seen.add(ci)
            picked.append((tag, ci, v))
    for tag, ci, (e, seed, o, ref) in picked[:4]:
        case = cases[ci]
        B, L = case["batch"], case.get("q_len", 1)
        hq = HEADS[case["heads"]][0]
        o, r = o.float().view(B, L, hq, 64), ref.float().view(B, L, hq, 64)
        per = (o - r).norm(dim=(1, 3)) / r.norm(dim=(1, 3)).clamp_min(1e-12)
        grouped = " group of 8" if hq > 16 else ""
        print(f"[diag] map: {tag} | {label(case)} seed {seed} err {e:.3g}; rel error per (batch, head{grouped}):", flush=True)
        for b in range(min(B, 4)):
            row = per[b] if hq <= 16 else per[b].view(16, hq // 16).amax(1)
            print(f"[diag]   b{b}: " + " ".join(f"{x:.2f}" for x in row.tolist()), flush=True)
        if L > 1:
            pert = (o - r).norm(dim=(2, 3)) / r.norm(dim=(2, 3)).clamp_min(1e-12)
            for b in range(min(B, 2)):
                print(f"[diag]   b{b} per token: " + " ".join(f"{x:.2f}" for x in pert[b].tolist()), flush=True)
        # Is the wrong output a plausible attention (unit-ish rows) or structurally off?
        print(f"[diag]   row norms: out mean {o.norm(dim=-1).mean().item():.3g} ref mean {r.norm(dim=-1).mean().item():.3g};"
              f" cosine mean {torch.nn.functional.cosine_similarity(o, r, dim=-1).mean().item():.3f}", flush=True)
    del refs
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


try:
    _okc_diag()
except Exception as _e:
    print(f"[diag] skipped: {type(_e).__name__}: {str(_e)[:200]}", flush=True)
'''


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel")
    ap.add_argument("--configs", default=None, help="JSON list of {TUNABLE: value} dicts (default: the built-in six)")
    ap.add_argument("--cases", default=None, help="JSON list of case dicts (default: the judge's failing shapes plus two controls)")
    ap.add_argument("--seeds", default=None, help="comma-separated seeds (default 11,22,33)")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    configs = json.loads(a.configs) if a.configs else DEFAULT_CONFIGS
    cases = json.loads(a.cases) if a.cases else DEFAULT_CASES
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else DEFAULT_SEEDS
    src = Path(a.kernel).read_text(encoding="utf-8")
    block = BLOCK.replace("__CONFIGS__", repr(configs)).replace("__CASES__", repr(cases)).replace("__SEEDS__", repr(seeds))
    Path(a.out).write_text(src.rstrip("\n") + "\n" + block, encoding="utf-8", newline="\n")
    print(f"wrote {a.out}: {Path(a.kernel).name} + import-time diagnostic, {len(configs)} configs x {len(cases)} cases x {len(seeds)} seeds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
