"""Builds selftest.cu with both backends of okc_hopper.cuh (CUTLASS, then inline PTX), runs the one-CTA kernel on
the box and checks every block against torch. Inside the judge image on an sm_90 device:

    python kernels/muse_attention_decode/cuda/common/selftest.py            # both backends
    python kernels/muse_attention_decode/cuda/common/selftest.py --ptx-only

Prints one line per check and backend; exits non-zero on any failure. A hang (never prints "producer finished")
means the mbarrier blocks are broken; run it under `timeout 300`.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build  # noqa: E402

DECL = """
#include <torch/extension.h>
void selftest(torch::Tensor a, torch::Tensor b, torch::Tensor vt, double pscale, torch::Tensor out_s, torch::Tensor out_o,
              torch::Tensor out_vt, torch::Tensor out_mma, torch::Tensor out_cvt, torch::Tensor out_ex2,
              torch::Tensor out_red, torch::Tensor out_ticket, torch::Tensor out_flags);
"""
E4M3 = torch.float8_e4m3fn


def key_of_pv_column(k: int) -> int:
    s, rem = divmod(k, 32)
    hh, rem = divmod(rem, 16)
    c, j = divmod(rem, 4)
    return 8 * (4 * s + 2 * hh + (j >> 1)) + 2 * c + (j & 1)


def f8(x: torch.Tensor) -> torch.Tensor:
    """x rounded to E4M3 and back to fp32 (torch's cast: round to nearest even)."""
    return x.to(E4M3).float()


def run(with_cutlass: bool, verbose: bool) -> bool:
    dev = torch.device("cuda")
    src = build.embed((HERE / "selftest.cu").read_text(encoding="utf-8"))
    t0 = time.time()
    flags = [] if with_cutlass else ["-DOKC_HOPPER_CUTLASS=0"]
    mod = build.load("okc_hopper_selftest" + ("_cutlass" if with_cutlass else "_ptx"), src, DECL, ["selftest"],
                     extra_cuda_cflags=flags, verbose=verbose, with_cutlass=with_cutlass)
    print(f"[{'cutlass' if with_cutlass else 'ptx'}] built in {time.time() - t0:.1f} s", flush=True)
    g = torch.Generator(device=dev).manual_seed(7)
    a = f8(torch.randn((64, 128), generator=g, device=dev)).to(E4M3).view(torch.uint8).contiguous()
    b = f8(torch.randn((64, 128), generator=g, device=dev)).to(E4M3).view(torch.uint8).contiguous()
    vt_f = f8(torch.randn((72, 128), generator=g, device=dev))
    vt_f[64:72] = 1.0
    vt = vt_f.to(E4M3).view(torch.uint8).contiguous()
    pscale = 0.05
    out_s = torch.zeros((2, 64, 64), device=dev)
    out_o = torch.zeros((2, 64, 72), device=dev)
    out_vt = torch.full((2, 72, 128), 0xEE, dtype=torch.uint8, device=dev)
    out_mma = torch.zeros((16, 8), device=dev)
    out_cvt = torch.zeros(256, device=dev)
    out_ex2 = torch.zeros(64, device=dev)
    out_red = torch.zeros(8, device=dev)
    out_ticket = torch.zeros(4, dtype=torch.int32, device=dev)
    out_flags = torch.zeros(4, dtype=torch.int32, device=dev)
    mod.selftest(a, b, vt, pscale, out_s, out_o, out_vt, out_mma, out_cvt, out_ex2, out_red, out_ticket, out_flags)
    torch.cuda.synchronize()
    ok_all = True

    def check(name, ok, detail=""):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"[{'cutlass' if with_cutlass else 'ptx'}] {name}: {'pass' if ok else 'FAIL'} {detail}", flush=True)

    af = a.view(E4M3).float()
    bf = b.view(E4M3).float()
    bf[60:64] = 0.0   # the producer zero-fills rows 60..63
    check("backend flag", int(out_flags[0]) == (1 if with_cutlass else 0), f"flag {int(out_flags[0])}")
    check("producer finished (mbarrier empty/full)", int(out_flags[1]) == 1)
    for h in range(2):
        s_ref = af[:, h * 64:(h + 1) * 64] @ bf[:, h * 64:(h + 1) * 64].T
        err = float((out_s[h] - s_ref).abs().max())
        check(f"SS wgmma head {h} (A/B descriptors, C layout)", err < 1e-2 * max(1.0, float(s_ref.abs().max())), f"max abs err {err:.3e}")
        rows = torch.arange(64, device=dev)[:, None]
        ks = torch.arange(64, device=dev)[None, :]
        p = f8(pscale * ((rows * 7 + ks * 13) % 61).float())
        o_ref = p @ vt_f[:, h * 64:(h + 1) * 64].T   # [64, 72]
        err = float((out_o[h] - o_ref).abs().max())
        check(f"RS wgmma head {h} (A fragment, V^T descriptor, ones rows)", err < 1e-2 * max(1.0, float(o_ref.abs().max())), f"max abs err {err:.3e}")
        sums = p.sum(1)
        err = float((out_o[h][:, 64:72] - sums[:, None]).abs().max())
        check(f"row sums head {h}", err < 1e-2 * max(1.0, float(sums.max())), f"max abs err {err:.3e}")
        perm = torch.tensor([key_of_pv_column(k) for k in range(64)], device=dev)
        vt_ref = torch.zeros((72, 128), dtype=torch.uint8, device=dev)
        b_eff = b.clone()
        b_eff[60:64] = 0
        vt_ref[:64, h * 64:(h + 1) * 64] = b_eff[perm][:, h * 64:(h + 1) * 64].T
        got = out_vt[h].clone()
        got[:, :h * 64] = 0
        got[:, (h + 1) * 64:] = 0
        bad = int((got != vt_ref).sum())
        check(f"ldmatrix.trans + prmt + stmatrix transpose head {h}", bad == 0, f"{bad} bytes differ")
    rows = torch.arange(16, device=dev)[:, None].float()
    ks = torch.arange(16, device=dev)[None, :].float()
    a16 = ((rows + ks) / 16).half().float()
    b16 = ((torch.arange(16, device=dev)[:, None].float() - torch.arange(8, device=dev)[None, :].float()) / 8).half().float()
    mma_ref = a16 @ b16
    err = float((out_mma - mma_ref).abs().max())
    check("mma.sync m16n8k16 f16", err < 1e-3 * max(1.0, float(mma_ref.abs().max())), f"max abs err {err:.3e}")
    cvt_ref = torch.arange(256, dtype=torch.uint8, device=dev).view(E4M3).float()
    same = torch.isclose(out_cvt, cvt_ref, equal_nan=True) | (torch.isnan(out_cvt) & torch.isnan(cvt_ref))
    check("e4m3x2 -> f16x2 for every byte", bool(same.all()), f"{int((~same).sum())} differ")
    ex_ref = torch.exp2(torch.arange(64, device=dev).float() / 8 - 4)
    err = float(((out_ex2 - ex_ref).abs() / ex_ref).max())
    check("ex2.approx", err < 1e-3, f"max rel err {err:.2e}")
    check("red.add v2/v4", torch.equal(out_red[:2].cpu(), torch.tensor([256.0, 512.0])) and torch.equal(out_red[4:8].cpu(), torch.tensor([256.0, 512.0, 768.0, 1024.0])), f"{out_red.tolist()}")
    t = out_ticket.tolist()
    check("acq_rel ticket", t[0] == 2 and sorted(t[1:3]) == [0, 1], f"{t}")
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptx-only", action="store_true")
    ap.add_argument("--cutlass-only", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if torch.cuda.get_device_capability(0) != (9, 0):
        raise SystemExit("needs an sm_90 device")
    ok = True
    if not a.ptx_only:
        ok &= run(True, a.verbose)
    if not a.cutlass_only:
        ok &= run(False, a.verbose)
    print("SELFTEST", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
