# ---- batch at import (check runs only): every variant checked and timed against SGLang's kernel ----
# Appended by `python -m harness batch build` (harness/batch.py) after the variants' renamed code.
# The two names below are filled in by the builder; everything else is local to _okc_batch so the
# bundle's module namespace stays the variants' own. The block imports nothing of the harness or the
# reference: the judge's check is copied here from problems/muse_attention_decode/reference.py and
# checks.py (the bound: 2.5 x the reference's own FP8-query error + 0.015, within [0.03, 0.15]; the
# new cache rows within 0.08), and the inputs follow its generate_input.
_OKC_BATCH = __OKC_BATCH__
_OKC_VARIANTS = __OKC_VARIANTS__


def _okc_batch():
    import math
    import statistics
    import time
    import torch
    T0 = time.time()
    B, variants = _OKC_BATCH, _OKC_VARIANTS
    G = globals()
    dev = torch.device("cuda")
    hopper = torch.cuda.get_device_capability(0)[0] == 9
    # SGLang's kernel, bundled from baseline.py with its imports guarded (_OKC_SGLANG); FA3 runs only on Hopper.
    baseline = G.get(B["baseline_fn"]) if hopper and B.get("baseline_fn") and G.get("_OKC_SGLANG", True) else None

    printed = [0]

    def log(s):
        printed[0] += len(s) + 9
        print("[batch] " + s, flush=True)

    def detail():
        """Room for a failing case's line or a head map: the judge appends its own profiler lines
        (about 2k characters) after ours, and the tail keeps 16,000; the JSON line comes last."""
        return printed[0] < B.get("detail_chars", 6000)

    def left():
        return B["budget_s"] - (time.time() - T0)

    # ---- the reference's math and inputs, copied (no import of the reference) ----
    HEAD_DIM, HEADS, SLIDING_WINDOW, ROPE_THETA = 64, {"tp8": (16, 2), "dp": (128, 16)}, 2048, 500000.0
    QK_SCALE_FACTOR, SM_SCALE, RMS_EPS, FP8 = 5.4730064863875, 64 ** -0.5, 1e-5, torch.float8_e4m3fn
    SOFT_C2, COHERENT_HEAD, COHERENT_ALPHA, AGENTIC_SPREAD = {"sliding": (0.3, 0.75), "full": (0.5, 0.62)}, 2048, 1.0, 0.075
    REL_L2_TOL, FP8_QUERY_FACTOR, FP8_QUERY_FLOOR, FP8_QUERY_SLACK, CACHE_TOL = 0.15, 2.5, 0.03, 0.015, 8e-2
    ROW_FACTOR, ROW_NORM_FLOOR = 5.0, 0.1

    def rms(x, eps=RMS_EPS):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)

    def rope(x, pos, theta):
        inv_freq = 1.0 / (theta ** (torch.arange(0, HEAD_DIM, 2, device=x.device).float() / HEAD_DIM))
        ang = pos.float()[..., None] * inv_freq
        cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)

    def quant(x, scale):
        return (x.float() / scale).to(FP8)

    def dequant(x, scale):
        return x.float() * scale

    def longest(ctx, spread):
        return ctx if spread == "fixed" else math.ceil(ctx * (1 + AGENTIC_SPREAD)) if spread == "agentic" else 4 * ctx

    def lengths(gen, batch, ctx, spread):
        if spread == "fixed":
            return torch.full((batch,), ctx, dtype=torch.int64, device=dev)
        if spread == "agentic":
            u = torch.rand((batch,), generator=gen, device=dev)
            return (ctx * (1 + AGENTIC_SPREAD * (2 * u - 1))).long().clamp(1, longest(ctx, spread))
        z = torch.randn((batch,), generator=gen, device=dev)
        return (ctx * torch.exp(z - 0.5)).clamp(16, 4 * ctx).long()

    def fill_cache(gen, shape, scale, seed, dist, layer):
        hkv = shape[-2]
        k_cache, v_cache = torch.empty(shape, dtype=FP8, device=dev), torch.empty(shape, dtype=FP8, device=dev)
        mix = None
        if dist in ("soft", "coherent"):
            soft = torch.Generator(device=dev).manual_seed(seed + 0x50F7)
            u = torch.randn((hkv, HEAD_DIM), generator=soft, device=dev)
            u = u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True))
            lo, hi = SOFT_C2[layer]
            c2 = lo + (hi - lo) * torch.rand((hkv, 1), generator=soft, device=dev)
            mix = (c2.sqrt() * u, (1 - c2).sqrt())
        for dst, keys in ((k_cache, True), (v_cache, False)):
            flat = dst.view(-1, hkv, HEAD_DIM)
            for at in range(0, flat.shape[0], 1 << 20):
                n = min(1 << 20, flat.shape[0] - at)
                x = torch.randn((n, hkv, HEAD_DIM), generator=gen, device=dev)
                if keys and mix is not None:
                    x = mix[0] + mix[1] * x
                flat[at:at + n] = quant(x, scale)
        return k_cache, v_cache

    def coherent_tail(v_cache, k_cache, q, seq_lens, page_table, layer, seed, page, scale):
        hkv, hq = v_cache.shape[-2], q.shape[-2]
        group = hq // hkv
        tail_gen = torch.Generator(device=dev).manual_seed(seed + 0xC0DE)
        u = torch.randn((hkv, HEAD_DIM), generator=tail_gen, device=dev)
        u = u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True))
        qn = rms(q) * QK_SCALE_FACTOR
        if layer == "sliding":
            pos = seq_lens.long()[:, None] + torch.arange(q.shape[1], device=dev)
            qn = rope(qn, pos, ROPE_THETA)
        k_flat, v_flat = k_cache.view(-1, hkv, HEAD_DIM), v_cache.view(-1, hkv, HEAD_DIM)
        for b in range(len(seq_lens)):
            seq = int(seq_lens[b])
            first = max(0, seq - SLIDING_WINDOW + 1) if layer == "sliding" else 0
            past = torch.arange(first, seq, device=dev)
            rows = page_table[b].long()[past // page] * page + past % page
            keys = dequant(k_flat[rows], scale)
            logits = torch.einsum("lkgd,skd->kgls", qn[b].view(-1, hkv, group, HEAD_DIM), keys)
            best = logits.flatten(1, 2).amax(1)
            if best.shape[1] <= COHERENT_HEAD:
                continue
            tail = best < best.topk(COHERENT_HEAD, -1).values[:, -1:]
            vals = dequant(v_flat[rows], scale) + COHERENT_ALPHA * tail.T[..., None] * u
            v_flat[rows] = quant(vals, scale)

    def scheduler_metadata(cache_seqlens, cu_seqlens_q, hq, hkv, page, q_len, layer):
        """FA3's schedule on full-attention decode steps, as the reference passes it; only where FA3 runs."""
        if layer != "full" or q_len != 1 or not hopper:
            return None
        try:
            from sgl_kernel.flash_attn import get_scheduler_metadata
        except ImportError:
            return None
        return get_scheduler_metadata(
            batch_size=cache_seqlens.shape[0], max_seqlen_q=1, max_seqlen_k=int(cache_seqlens.max()),
            num_heads=hq, num_heads_k=hkv, headdim=HEAD_DIM, cache_seqlens=cache_seqlens, qkv_dtype=FP8,
            cu_seqlens_q=cu_seqlens_q, page_size=page, causal=True, num_splits=0)

    def gen_input(case, seed, values=True):
        """The reference's generate_input. values=False skips the key/value distributions (timing only)."""
        batch, ctx, layer = case["batch"], case["ctx"], case["layer"]
        q_len, spread, page = case.get("q_len", 1), case.get("spread", "fixed"), case.get("page", 64)
        dist, kv_scale = case.get("dist", "normal") if values else "normal", float(case.get("kv_scale", 1.0))
        gen = torch.Generator(device=dev).manual_seed(seed)
        hq, hkv = HEADS[case["heads"]]
        seq_lens = lengths(gen, batch, ctx, spread)
        pages_per = (seq_lens + q_len + page - 1) // page
        max_pages = (longest(ctx, spread) + q_len + page - 1) // page
        total = batch * max_pages
        perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
        page_table = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)
        offsets = torch.cumsum(pages_per, 0) - pages_per
        for b in range(batch):
            n, o = int(pages_per[b]), int(offsets[b])
            page_table[b, :n] = perm[o:o + n]
        k_cache, v_cache = fill_cache(gen, (total, page, hkv, HEAD_DIM), kv_scale, seed, dist, layer)
        q = (2 * torch.randn((batch, q_len, hq, HEAD_DIM), generator=gen, device=dev)).to(torch.bfloat16)
        if dist == "coherent":
            coherent_tail(v_cache, k_cache, q, seq_lens, page_table, layer, seed, page, kv_scale)
        if dist == "edges":
            qn = rms(q[:, 0])
            if layer == "sliding":
                qn = rope(qn, seq_lens, ROPE_THETA)
            planted = quant(qn[:, :: hq // hkv], kv_scale)
            k_flat = k_cache.view(-1, hkv, HEAD_DIM)
            for b in range(batch):
                p = int(seq_lens[b])
                for t in ([p - SLIDING_WINDOW + 1, p - SLIDING_WINDOW] if layer == "sliding" else [0]):
                    if 0 <= t < p:
                        k_flat[int(page_table[b, t // page]) * page + t % page] = planted[b]
        k_new = (2 * torch.randn((batch, q_len, hkv, HEAD_DIM), generator=gen, device=dev)).to(torch.bfloat16)
        v_new = torch.randn((batch, q_len, hkv, HEAD_DIM), generator=gen, device=dev).to(torch.bfloat16)
        gate = torch.randn((batch, q_len, hq * HEAD_DIM), generator=gen, device=dev).to(torch.bfloat16)
        qkv = torch.cat([q.flatten(2), k_new.flatten(2), v_new.flatten(2), gate], -1)
        positions = (seq_lens[:, None] + torch.arange(q_len, device=dev)).reshape(-1)
        pos = positions.view(batch, q_len)
        cache_loc = (torch.gather(page_table.long(), 1, pos // page) * page + pos % page).reshape(-1)
        cache_seqlens = (seq_lens + q_len).to(torch.int32)
        cu_seqlens_q = torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=dev)
        return {
            "qkv": qkv, "positions": positions, "cache_loc": cache_loc, "cache_seqlens": cache_seqlens,
            "cu_seqlens_q": cu_seqlens_q,
            "scheduler_metadata": scheduler_metadata(cache_seqlens, cu_seqlens_q, hq, hkv, page, q_len, layer),
            "k_cache": k_cache, "v_cache": v_cache,
            "k_scale": torch.tensor(kv_scale, dtype=torch.float32, device=dev),
            "v_scale": torch.tensor(kv_scale, dtype=torch.float32, device=dev),
            "page_table": page_table, "seq_lens": seq_lens.to(torch.int32),
            "config": {"batch": batch, "q_len": q_len, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": HEAD_DIM,
                       "page_size": page, "window": SLIDING_WINDOW if layer == "sliding" else 0,
                       "rope_theta": ROPE_THETA if layer == "sliding" else 0.0, "qk_scale_factor": QK_SCALE_FACTOR,
                       "sm_scale": SM_SCALE, "kv_scale": kv_scale},
        }

    def split_qkv(data):
        cfg = data["config"]
        hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
        batch, length = cfg["batch"], cfg["q_len"]
        q, k, v, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
        return q.reshape(batch, length, hq, d), k.reshape(batch, length, hkv, d), v.reshape(batch, length, hkv, d), gate

    def new_slots(data):
        cfg = data["config"]
        size = cfg["page_size"]
        pos = data["seq_lens"].long()[:, None] + torch.arange(cfg["q_len"], device=dev)
        return torch.gather(data["page_table"].long(), 1, pos // size) * size + pos % size

    def ref_new_kv(data):
        cfg = data["config"]
        _, k_in, v_in, _ = split_qkv(data)
        k = rms(k_in)
        if cfg["rope_theta"]:
            pos = data["seq_lens"].long()[:, None] + torch.arange(cfg["q_len"], device=dev)
            k = rope(k, pos, cfg["rope_theta"])
        return quant(k, data["k_scale"]), quant(v_in, data["v_scale"])

    def ref_kernel(data, new_kv, query_dtype=torch.bfloat16):
        cfg = data["config"]
        batch, length = cfg["batch"], cfg["q_len"]
        hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
        q_in, _, _, gate = split_qkv(data)
        pos = data["seq_lens"].long()[:, None] + torch.arange(length, device=dev)
        q = rms(q_in) * cfg["qk_scale_factor"]
        if cfg["rope_theta"]:
            q = rope(q, pos, cfg["rope_theta"])
        if query_dtype == torch.bfloat16:
            q = q.to(torch.bfloat16).float()
        else:
            q = (q / cfg["qk_scale_factor"]).to(query_dtype).float() * cfg["qk_scale_factor"]
        k_new, v_new = new_kv
        k_flat, v_flat = data["k_cache"].view(-1, hkv, HEAD_DIM), data["v_cache"].view(-1, hkv, HEAD_DIM)
        group = hq // hkv
        out = torch.empty((batch, length, hq, HEAD_DIM), device=dev)
        for b in range(batch):
            seq = int(data["seq_lens"][b])
            past = torch.arange(seq, device=dev)
            size = cfg["page_size"]
            past_rows = data["page_table"][b].long()[past // size] * size + past % size
            keys = torch.cat([dequant(k_flat[past_rows], data["k_scale"]), dequant(k_new[b], data["k_scale"])])
            vals = torch.cat([dequant(v_flat[past_rows], data["v_scale"]), dequant(v_new[b], data["v_scale"])])
            for j in range(length):
                p = seq + j
                start = max(0, p - cfg["window"] + 1) if cfg["window"] else 0
                kb, vb = keys[start:p + 1], vals[start:p + 1]
                att = torch.einsum("kgd,tkd->kgt", q[b, j].view(hkv, group, HEAD_DIM), kb) * cfg["sm_scale"]
                out[b, j] = torch.einsum("kgt,tkd->kgd", att.softmax(-1), vb).reshape(hq, HEAD_DIM)
        out = rms(out) * torch.sigmoid(gate.float()).view(batch, length, hq, HEAD_DIM)
        return out.reshape(batch, length, hq * HEAD_DIM)

    def rel(a, b):
        return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))

    def compare(out, ref, tol):
        """checks.compare: (ok, message, relative L2 error)."""
        o, r = out.float(), ref.float()
        if not torch.isfinite(o).all():
            return False, "output contains NaN or Inf", float("nan")
        diff = o - r
        err = float(diff.norm() / r.norm().clamp(min=1e-12))
        if err > tol:
            return False, f"relative L2 error {err:.3e} > {tol:g}", err
        rows_diff, rows_ref = diff.reshape(-1, r.shape[-1]).norm(dim=-1), r.reshape(-1, r.shape[-1]).norm(dim=-1)
        floor = (ROW_NORM_FLOOR * rows_ref.mean()).clamp(min=1e-12)
        worst = float((rows_diff / torch.maximum(rows_ref, floor)).max())
        if worst > ROW_FACTOR * tol:
            return False, f"relative L2 error {err:.3e}, but a row is off by {worst:.3e} > {ROW_FACTOR:g} x {tol:g}", err
        return True, f"relative L2 error {err:.3e} (worst row {worst:.3e})", err

    def judge_check(data, out):
        """reference.check_implementation on the step's output and the cache rows it wrote:
        (ok, msg, err, tol, the reference output or None)."""
        cfg = data["config"]
        hkv = cfg["num_kv_heads"]
        shape = (cfg["batch"], cfg["q_len"], cfg["num_q_heads"] * HEAD_DIM)
        if type(out) is not torch.Tensor or out.dtype != torch.bfloat16 or tuple(out.shape) != shape:
            return False, f"expected a bfloat16 tensor of shape {shape}", float("nan"), float("nan"), None
        slots = new_slots(data)
        k, v = data["k_cache"].view(-1, hkv, HEAD_DIM)[slots], data["v_cache"].view(-1, hkv, HEAD_DIM)[slots]
        ref_k, ref_v = ref_new_kv(data)
        for name, got, want, scale in (("key", k, ref_k, data["k_scale"]), ("value", v, ref_v, data["v_scale"])):
            ok, msg, err = compare(dequant(got, scale), dequant(want, scale), CACHE_TOL)
            if not ok:
                return False, f"new {name} cache entries: {msg}", err, CACHE_TOL, None
        ref = ref_kernel(data, (k, v)).to(torch.bfloat16)
        e4m3 = rel(ref_kernel(data, (k, v), FP8).to(torch.bfloat16), ref)
        tol = min(REL_L2_TOL, max(FP8_QUERY_FLOOR, FP8_QUERY_FACTOR * e4m3 + FP8_QUERY_SLACK))
        ok, msg, err = compare(out, ref, tol)
        return ok, f"{msg} [bound {tol:.3f}]", err, tol, ref

    def heads_err(out, ref, case):
        """Relative error per query head over the batch and tokens (dp's 128 heads as 16 groups of 8, the max)."""
        hq = HEADS[case["heads"]][0]
        o, r = out.float().view(-1, hq, HEAD_DIM), ref.float().view(-1, hq, HEAD_DIM)
        per = (o - r).norm(dim=(0, 2)) / r.norm(dim=(0, 2)).clamp_min(1e-12)
        if hq > 16:
            per = per.view(16, hq // 16).amax(1)
        return " ".join(f"{x:.2f}" for x in per.tolist())

    # ---- helpers ----
    def clone(data):
        return {k: (v.clone() if isinstance(v, torch.Tensor) else dict(v) if isinstance(v, dict) else v) for k, v in data.items()}

    def label(case):
        return (f"b{case['batch']} ctx{case['ctx']} {case['heads']} {case['layer'][:4]} q{case.get('q_len', 1)}"
                f" p{case.get('page', 64)} {case.get('spread', 'fixed')[:3]} {case.get('dist', 'normal')[:4]}")

    def apply(v):
        v["saved"] = {k: G[k] for k in v["set"]}
        for k, val in v["set"].items():
            G[k] = val

    def restore(v):
        for k, val in v.pop("saved", {}).items():
            G[k] = val

    def exc(e):
        return f"{type(e).__name__}: {str(e)[:160]}"

    flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)

    def replay_us(g):
        flush.sum()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        return s.elapsed_time(e) * 1000.0

    def capture(fn, data):
        for _ in range(2):
            fn(data)
        torch.cuda.synchronize()
        g, s = torch.cuda.CUDAGraph(), torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.cuda.graph(g, stream=s):
                fn(data)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        return g

    def empty_graph_us():
        import warnings
        x = torch.zeros(1, device=dev)
        g = torch.cuda.CUDAGraph()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with torch.cuda.graph(g):
                    pass
        except Exception:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                x.add_(0)
        g.replay()
        torch.cuda.synchronize()
        return statistics.median(replay_us(g) for _ in range(20))

    def geomean(xs):
        return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")

    def score(rows, boot=200):
        """bench.score: a shape's speedup is the median of its paired ratios; a load's time the weighted
        sum; the problem's speedup the geometric mean over loads; the interval a bootstrap, at least +/-1.5%."""
        import random
        loads = {}
        for r in rows:
            l = loads.setdefault(r["load"], [0.0, 0.0])
            l[0] += r["weight"] * r["base_us"]
            l[1] += r["weight"] * r["base_us"] / r["speedup"]
        overall = geomean([b / c for b, c in loads.values()])
        rng, samples = random.Random(0), []
        for _ in range(boot):
            lt = {}
            for r in rows:
                rs = r["ratios"]
                med = statistics.median(rng.choice(rs) for _ in rs)
                l = lt.setdefault(r["load"], [0.0, 0.0])
                l[0] += r["weight"] * r["base_us"]
                l[1] += r["weight"] * r["base_us"] / med
            samples.append(geomean([b / c for b, c in lt.values()]))
        samples.sort()
        lo, hi = samples[int(0.025 * boot)], samples[int(0.975 * boot) - 1]
        return overall, [min(lo, overall * 0.985), max(hi, overall * 1.015)], {k: b / c for k, (b, c) in loads.items()}

    # ---- start ----
    props = torch.cuda.get_device_properties(0)
    log(f"{props.name}, {props.multi_processor_count} SMs, torch {torch.__version__}; {len(variants)} variants; "
        f"{len(B['cases'])} cases x {len(B['seeds'])} seeds, then {len(B['shapes'])} shapes x {B['screen']} reps, "
        f"the best {B['keep']} x {B['reps']}; baseline {'SGLang in-process' if baseline else 'none (' + ('no FA3 here' if not hopper else 'not bundled') + ')'};"
        f" budget {B['budget_s']} s; judge-tested kernel_fn: {B['judge']}")
    for v in variants:
        v.update(ok=None, cases="", worst=0.0, fails=[], speedup=None, ci=None, loads=None, time_us=None, reps=0, s=0.0, note="")

    # ---- A: correctness, the judge's own check on its test shapes ----
    t = time.time()
    inputs = {}
    for ci, case in enumerate(B["cases"]):
        for seed in B["seeds"]:
            try:
                inputs[(ci, seed)] = gen_input(case, seed)
            except Exception as e:
                log(f"inputs {label(case)} seed {seed}: {exc(e)}")
    torch.cuda.synchronize()
    log(f"inputs: {len(inputs)} in {time.time() - t:.1f} s")
    def check_fn(fn, name):
        """The judge's check on every (case, seed) for one function. Prints one line: pass count,
        the worst passing error as a share of its bound, and a mark per (case, seed) in order:
        . pass, d pass but not deterministic, F error over the bound, N NaN, C wrong cache rows,
        X exception; then (room permitting) the first failures and the first failing case's error
        per query head."""
        t = time.time()
        n_ok, n, worst, fails, marks, head_map = 0, 0, 0.0, [], [], None
        for ci, case in enumerate(B["cases"]):
            for seed in B["seeds"]:
                if (ci, seed) not in inputs:
                    marks.append("-")
                    continue
                n += 1
                d1, d2 = clone(inputs[(ci, seed)]), clone(inputs[(ci, seed)])
                try:
                    o1 = fn(d1)
                    o2 = fn(d2)
                    torch.cuda.synchronize()
                    ok, msg, err, tol, ref = judge_check(d1, o1)
                    det = bool(torch.equal(o1, o2))
                except Exception as e:
                    ok, msg, err, tol, ref, det = False, exc(e), float("nan"), float("nan"), None, True
                if ok:
                    n_ok += 1
                    if tol == tol:
                        worst = max(worst, err / tol)
                    marks.append("." if det else "d")
                else:
                    marks.append("X" if ref is None and "cache" not in msg else "C" if "cache" in msg else "N" if "NaN" in msg else "F")
                    fails.append(f"{label(case)} s{seed}: {msg[:90]}{'' if det else ' NONDET'}")
                    if head_map is None and ref is not None:
                        head_map = f"{label(case)} s{seed} per head: {heads_err(o1, ref, case)}"
                del d1, d2
        torch.cuda.empty_cache()
        row = {"ok": n_ok == n and n > 0, "cases": f"{n_ok}/{n}", "worst": round(worst, 3), "fails": fails,
               "marks": "".join(marks), "s": round(time.time() - t, 1)}
        log(f"A {name:<44} {'ok  ' if row['ok'] else 'FAIL'} {row['cases']:>5}  worst {worst:.2f} of bound  {row['marks']}  {row['s']:5.1f} s")
        if B["show_fails"] and detail():
            for f in fails[:B["show_fails"]]:
                log(f"    {f}")
            if head_map:
                log(f"    {head_map}")
        return row

    if baseline is not None:  # the control: SGLang's own kernel through this copy of the judge's check
        check_fn(baseline, "baseline (SGLang; the check's control)")
    for v in variants:
        if left() < 30:
            v.update(ok=False, note="skipped: budget")
            continue
        apply(v)
        row = check_fn(G[v["fn"]], v["name"])
        restore(v)
        v.update(row)
    del inputs
    torch.cuda.empty_cache()

    # ---- B and C: timing on the scored shapes, paired against the baseline's graph ----
    timed = [v for v in variants if v["ok"] or B["time_failing"]]
    no_timing = bool(B.get("no_timing"))  # the correctness matrix only: no captures, no replays
    overhead = 0.0 if no_timing else empty_graph_us()
    t = time.time()
    tdata, base_g, base_rows = {}, {}, {}
    for i, shape in enumerate([] if no_timing else B["shapes"]):
        try:
            tdata[i] = gen_input(shape, int(shape.get("seed", 500 + i)), values=False)
            if baseline is not None:
                base_g[i] = capture(baseline, clone(tdata[i]))
        except Exception as e:
            log(f"shape [{i}] {label(shape)}: {exc(e)}")
    torch.cuda.synchronize()
    log(f"timing inputs{' and baseline graphs' if baseline else ''}: {len(tdata)} shapes in {time.time() - t:.1f} s; "
        f"empty graph {overhead:.2f} us")

    def time_variant(v, reps):
        t = time.time()
        fn = G[v["fn"]]
        apply(v)
        rows, err = [], None
        try:
            for i, shape in enumerate(B["shapes"]):
                if i not in tdata:
                    continue
                g = capture(fn, tdata[i])
                cand_t, base_t = [], []
                for r in range(reps):
                    gb = base_g.get(i)
                    first, second = (g, gb) if r % 2 == 0 else (gb, g)
                    t1 = replay_us(first) if first is not None else None
                    t2 = replay_us(second) if second is not None else None
                    tc, tb = (t1, t2) if r % 2 == 0 else (t2, t1)
                    cand_t.append(max(tc - overhead, 0.01))
                    if tb is not None:
                        base_t.append(max(tb - overhead, 0.01))
                row = {"load": shape["load"], "weight": float(shape.get("weight", 1)), "cand_us": statistics.median(cand_t)}
                if base_t:
                    ratios = [(base_t[j] + base_t[j + 1]) / (cand_t[j] + cand_t[j + 1]) for j in range(0, len(base_t) - 1, 2)]
                    row.update(base_us=statistics.median(base_t), ratios=ratios, speedup=statistics.median(ratios))
                rows.append(row)
                del g
        except Exception as e:
            err = exc(e)
        restore(v)
        torch.cuda.empty_cache()
        v["reps"], v["s"] = reps, round(v["s"] + time.time() - t, 1)
        if err or len(rows) != len(tdata):
            v.update(speedup=None, ci=None, note=f"timing: {err or 'incomplete'}")
            log(f"B {v['name']:<44} FAIL {v['note'][:100]}")
            return
        lt = {}
        for r in rows:
            lt[r["load"]] = lt.get(r["load"], 0.0) + r["weight"] * r["cand_us"]
        v["time_us"] = round(geomean(list(lt.values())), 1)
        v["shape_us"] = [round(r["cand_us"], 1) for r in rows]
        if all("speedup" in r for r in rows):
            sp, ci, loads = score(rows)
            v.update(speedup=round(sp, 4), ci=[round(ci[0], 4), round(ci[1], 4)], loads={k: round(x, 3) for k, x in loads.items()})
            log(f"B {v['name']:<44} {sp:.4f}x [{ci[0]:.3f}, {ci[1]:.3f}]  " + " ".join(f"{k.replace(' ', '')}:{x:.2f}" for k, x in loads.items())
                + f"  ({reps} reps, {time.time() - t:.1f} s)")
        else:
            log(f"B {v['name']:<44} time {v['time_us']:.1f} us  " + " ".join(f"{x:.0f}" for x in v["shape_us"]) + f"  ({reps} reps, {time.time() - t:.1f} s)")

    def key(v):
        done = v["time_us"] is not None
        return (not done, -(v["speedup"] or 0.0) if v["speedup"] is not None else (v["time_us"] or float("inf")))

    for v in timed:
        if no_timing:
            v["note"] = "not timed (no_timing)"
            continue
        if left() < 45:
            v["note"] = "timing skipped: budget"
            continue
        time_variant(v, B["screen"])
    finalists = [v for v in sorted(timed, key=key) if v["time_us"] is not None][: B["keep"]]
    if B["reps"] > B["screen"] and finalists:
        log(f"screened at {B['screen']} reps; the best {len(finalists)} again at {B['reps']}: " + ", ".join(v["name"] for v in finalists))
        for v in finalists:
            if left() < 45:
                v["note"] = f"kept the {B['screen']}-rep number: budget"
                continue
            time_variant(v, B["reps"])
    del tdata, base_g, flush
    torch.cuda.empty_cache()

    # ---- summary, last so it survives the log tail ----
    n_ok = sum(1 for v in variants if v["ok"])
    log(f"== {len(variants)} variants, {n_ok} pass the judge's check; {time.time() - T0:.0f} s of the {B['budget_s']} s budget; "
        f"{props.name}; judge-tested kernel_fn: {B['judge']}")
    for n, v in enumerate(sorted(variants, key=key), 1):
        num = (f"{v['speedup']:.4f}x [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] at {v['reps']} reps" if v["speedup"] is not None
               else f"{v['time_us']:.1f} us at {v['reps']} reps" if v["time_us"] is not None else "not timed")
        log(f"#{n:<3} {v['name']:<44} {'ok  ' if v['ok'] else 'FAIL'} {v['cases']:>5}  {num}  {v['note']}")
    import json
    out = [{k: v[k] for k in ("name", "sha", "ok", "cases", "marks", "worst", "speedup", "ci", "loads", "time_us", "reps", "s", "note") if v.get(k) not in (None, "", [])}
           for v in variants]
    log("json " + json.dumps({"gpu": props.name, "baseline": bool(baseline), "judge": B["judge"], "s": round(time.time() - T0, 1),
                              "variants": out}, separators=(",", ":")))


try:
    _okc_batch()
except Exception as _e:
    print(f"[batch] aborted: {type(_e).__name__}: {str(_e)[:300]}", flush=True)
