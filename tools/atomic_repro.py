"""Standalone repro of the MERGE 2 fault: a [16, 128] fp32 dot accumulator (mma layout) atomically added
into a buffer by many programs. Variants: the mask pattern of v022 (each row owns one 64-column half),
no mask, a barrier before the add, plain stores instead of atomics, and unaligned pointers (no v4).
    python -m harness run -- python tools/atomic_repro.py
"""
import torch, triton, triton.language as tl

@triton.jit
def k(q_ptr, k_ptr, out_ptr, zoff_ptr, scale,
      MODE: tl.constexpr, MASK: tl.constexpr, BAR: tl.constexpr, UNALIGNED: tl.constexpr, NW: tl.constexpr,
      ROWSCALE: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.arange(0, 16)
    kk = tl.arange(0, 32)
    dd = tl.arange(0, 128)
    q = tl.load(q_ptr + rows[:, None] * 32 + kk[None, :])              # [16, 32] f16
    kt = tl.load(k_ptr + kk[:, None] * 128 + dd[None, :])              # [32, 128] f16
    acc = tl.dot(q, kt)                                                # [16, 128] f32, mma layout
    hsel = rows // 8
    own = (dd[None, :] // 64) == hsel[:, None]
    col = dd % 64
    if UNALIGNED:
        col = col + tl.load(zoff_ptr)                                  # a runtime 0: alignment unknown, no v4
    ptr = out_ptr + rows[:, None] * 64 + col[None, :]
    if ROWSCALE:
        rs = tl.sum(q.to(tl.float32) * 0.0, 1) + 1.0                   # a per-row factor from a reduction (slice layout), == 1
        val = acc * (rs * scale)[:, None]
    else:
        val = acc * (scale * (1.0 + pid * 0.0))
    if BAR:
        tl.debug_barrier()
    if MASK:
        m = own
    else:
        m = (rows[:, None] >= 0) & (dd[None, :] >= 0)
        ptr = out_ptr + rows[:, None] * 128 + dd[None, :]
    if MODE == 0:
        tl.atomic_add(ptr, val, mask=m, sem="relaxed")
    elif MODE == 1:
        tl.store(ptr + pid * 16 * 128, val, mask=m)                      # one slot per program (no race)
    else:
        tl.atomic_add(ptr, val, mask=m, sem="acq_rel")


def run(mode, mask, bar, unaligned, nw, rowscale, G=512):
    torch.manual_seed(0)
    q = torch.randn(16, 32, device="cuda", dtype=torch.float16)
    kt = torch.randn(32, 128, device="cuda", dtype=torch.float16)
    ref = (q.float() @ kt.float())                                     # [16, 128]
    zoff = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.zeros((G if mode == 1 else 1) * 16 * 128, device="cuda")
    k[(G,)](q, kt, out, zoff, 1.0, MODE=mode, MASK=mask, BAR=bar, UNALIGNED=unaligned, NW=nw, ROWSCALE=rowscale, num_warps=nw)
    torch.cuda.synchronize()
    if mask:
        exp = torch.zeros(16, 64, device="cuda")
        exp[:8] = ref[:8, :64]; exp[8:] = ref[8:, 64:]
        slot = 16 * 64
    else:
        exp = ref
        slot = 16 * 128
    if mode == 1:
        got = out.view(G, 16 * 128)[:, :slot].view(G, 16, -1).sum(0)
    else:
        got = out[:slot].view(16, -1)
    exp = exp * G
    rel = ((got - exp).norm(dim=1) / exp.norm(dim=1)).cpu()
    bad = (rel > 1e-3).nonzero().flatten().tolist()
    return bad, rel.max().item()


print("mode 0 atomic relaxed / 1 plain store per program / 2 atomic acq_rel; MASK: v022 own-half mask; ROWSCALE: per-row factor from a reduction")
for nw in (2, 4):
    for mode in (0, 1, 2):
        for mask in (1, 0):
            for rowscale in (0, 1):
                for ua in (0, 1):
                    worst = []
                    for rep in range(3):
                        bad, mx = run(mode, mask, 0, ua, nw, rowscale)
                        worst.append((len(bad), bad[:8], round(mx, 4)))
                    print(f"nw={nw} MODE={mode} MASK={mask} ROWSCALE={rowscale} UNALIGNED={ua} | per rep (bad rows, which, worst rel): {worst}")
