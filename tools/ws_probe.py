"""Probe v022's MERGE 2 (atomic workspace merge) on the 5070: run judge-shaped cases from a fresh state,
check the invariants after each call (every counter back to 0, every workspace copy back to 0), and
compare the output per query head against the plain merge (MERGE 1) of the same module.
    python -m harness run -- python tools/ws_probe.py kernels/muse_attention_decode/v022_fused.py
"""
import importlib.util, sys
from pathlib import Path
import torch

sys.path.insert(0, "/work/problems/muse_attention_decode")
sys.path.insert(0, "/work")
from harness.gate import shim_fa3  # noqa: E402
shim_fa3()  # the 5070 has no FA3; the metadata field reads None, as on every non-full case
import reference as R  # noqa: E402

path = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location(path.stem, str(path))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

CASES = [
    dict(batch=4, ctx=3000, heads="tp8", layer="full", q_len=1, spread="fixed", page=64),
    dict(batch=8, ctx=8192, heads="dp", layer="full", q_len=1, spread="mixed", page=64),
    dict(batch=2, ctx=20000, heads="tp8", layer="full", q_len=8, spread="fixed", page=1),
]


def run(cfg, data):
    for k, v in cfg.items():
        setattr(mod, k, v)
    out = mod.kernel_fn(data)
    torch.cuda.synchronize()
    return out.clone()


def residue():
    c = mod._CNT
    nz = (c != 0).nonzero().flatten()
    wo = mod._WS_O.view(-1, 16 * 64)  # copy-sized blocks (M=16); verify shapes use M=64 but are a multiple
    nzo = (wo != 0).any(1).nonzero().flatten()
    return nz.tolist()[:12], len(nz), nzo.tolist()[:12], len(nzo), (mod._WS_L != 0).sum().item()



def expected_from_merge1(data):
    """MERGE 1 stores per-split partials: acc*v_scale [B,HQ,L,S,D], m and l [B,HQ,L,S]; the atomic merge's
    sums are osum = sum_s acc_s 2^m_s and lsum = sum_s l_s 2^m_s per (b, hq, j)."""
    run(dict(MERGE=1, DEBUG_WS=1), data)
    acc, m, l, S, heads, M = mod._DBG
    w = torch.exp2(m.double())
    osum = (acc.double() * w[..., None]).sum(3)   # [B, HQ, L, D]
    lsum = (l.double() * w).sum(3)                # [B, HQ, L]
    return osum, lsum, heads, M



def rows_map(cfg, heads, M):
    hq, hkv, L = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["q_len"]
    G = hq // hkv; GL = G * L
    rows = torch.arange(M, device="cuda")
    bd = heads != hkv
    if bd:
        hsel = rows // GL; g = (rows % GL) // L; ok = rows < 2 * GL
    else:
        hsel = rows * 0; g = rows // L; ok = rows < GL
    return bd, hsel, g, rows % L, ok, G


def compare(tag, osum, lsum, osum_e, lsum_e, cfg, heads, M):
    bd, hsel, g, j, ok, G = rows_map(cfg, heads, M)
    B = cfg["batch"]
    bad_l, bad_o, worst = [], [], 0.0
    for b in range(B):
        for hp in range(heads):
            hq_row = (hp * (2 if bd else 1) + hsel) * G + g
            for r in range(M):
                if not ok[r]: continue
                le = lsum_e[b, hq_row[r], j[r]].item(); lg = lsum[b, hp, r].item()
                oe = osum_e[b, hq_row[r], j[r]]; og = osum[b, hp, r]
                rl = abs(lg - le) / max(abs(le), 1e-30); ro = ((og - oe).norm() / oe.norm().clamp_min(1e-30)).item()
                worst = max(worst, rl, ro)
                if rl > 1e-3: bad_l.append((b, hp, r, round(lg / le, 4)))
                if ro > 1e-3: bad_o.append((b, hp, r, round(ro, 4)))
    print(f"{tag} | worst rel {worst:.2e} | lsum wrong rows {len(bad_l)}: {bad_l[:5]} | osum wrong rows {len(bad_o)}: {bad_o[:6]}")


for case in CASES:
    data = R.generate_input(seed=11, **case)
    cfg = data["config"]; hq = cfg["num_q_heads"]; B = cfg["batch"]
    mod._CNT.zero_(); mod._WS_O.zero_(); mod._WS_L.zero_()
    osum_e, lsum_e, heads, M = expected_from_merge1(data)
    for ncopy, zm in ((8, 0), (8, 1), (8, 2), (1, 1), (4, 2)):
        for rep in range(4):
            mod._CNT.zero_(); mod._WS_O.zero_(); mod._WS_L.zero_()
            run(dict(MERGE=2, NCOPY=ncopy, COPY_SEL=1, DEBUG_WS=1, LOADK=0, BAR_PRE=0, ZERO_MODE=zm), data)
            acc, m, l, S, heads, M = mod._DBG
            osum = acc.double().view(B, heads, M, 64); lsum = m.double().view(B, heads, M)
            res = residue()
            tag = f"{case['batch']}x{case['ctx']} {case['heads']} q{case['q_len']} S={S} | NCOPY={ncopy} ZERO_MODE={zm} rep {rep} | residue cnt {res[1]} ws_o {res[3]} ws_l {res[4]}"
            compare(tag, osum, lsum, osum_e, lsum_e, cfg, heads, M)
