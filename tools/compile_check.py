"""Ahead-of-time compile a muse_attention_decode kernel's Triton functions for the judge's GPU
(H200, sm_90) on a machine that cannot run them, and look at the PTX. Runs inside the image:

    python -m harness run -- python tools/compile_check.py kernels/muse_attention_decode/v005_fp8qk.py [--cap 90]

Why: the 5070 (sm_120) lowers tl.dot to mma.sync; Hopper lowers it to wgmma, whose FP8 operand
layouts are stricter, so a kernel that runs here can still fail to compile there, and a judge run
spent on a compile error is a run lost. Every (q_len, layer, page size, split or final) variant
the scored shapes and tests need is compiled; a line per variant says ok or the error, and
whether the PTX uses wgmma and FP8 MMA.

The signatures are this problem's kernels' (names ending in _ptr are pointers, typed by name);
constexprs come from the problem's shapes, as kernel_fn would set them.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import traceback

sys.path.insert(0, "/work")
import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

from harness.gate import load_kernel  # noqa: E402

PTR_TYPES = {
    "qkv_ptr": "*bf16", "loc_ptr": "*i64", "pos_ptr": "*i64", "k_cache_ptr": "*fp8e4nv", "v_cache_ptr": "*fp8e4nv",
    "table_ptr": "*i32", "seqlens_ptr": "*i32", "k_scale_ptr": "*fp32", "v_scale_ptr": "*fp32", "inv_freq_ptr": "*fp32",
    "acc_ptr": "*fp32", "m_ptr": "*fp32", "l_ptr": "*fp32", "out_ptr": "*bf16", "q_ptr": "*bf16", "q_out_ptr": "*bf16",
}
SCALAR_TYPES = {"qk_scale": "fp32", "scale_log2": "fp32", "eps": "fp32", "max_pages": "i32", "keys_per_split": "i32",
                "num_splits": "i32"}


def compile_one(fn, constexprs: dict, cap: int, num_warps: int, num_stages: int, final: bool):
    params = [p for p in fn.params]
    signature = {}
    cexpr = {}
    for p in params:
        if p.is_constexpr:
            if p.name not in constexprs:
                raise KeyError(f"no value for constexpr {p.name}")
            cexpr[p.name] = constexprs[p.name]
            signature[p.name] = "constexpr"
        elif p.name in PTR_TYPES:
            t = PTR_TYPES[p.name]
            if final and p.name in ("acc_ptr", "m_ptr", "l_ptr"):
                t = "*bf16"
            signature[p.name] = t
        elif p.name in SCALAR_TYPES:
            signature[p.name] = SCALAR_TYPES[p.name]
        else:
            raise KeyError(f"no type for parameter {p.name}")
    src = ASTSource(fn=fn, signature=signature, constexprs=cexpr)
    target = GPUTarget("cuda", cap, 32)
    return triton.compile(src, target=target, options={"num_warps": num_warps, "num_stages": num_stages})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel")
    ap.add_argument("--cap", type=int, default=90)
    a = ap.parse_args(argv)
    mod = load_kernel(a.kernel)
    attn = getattr(mod, "_attn", None)
    comb = getattr(mod, "_combine", None)
    if attn is None:
        raise SystemExit("this tool knows the v002+ layout: a module-level _attn JIT function (and _combine)")
    stages = getattr(mod, "NUM_STAGES", 3)
    warps = getattr(mod, "NUM_WARPS", 4)
    knew = getattr(mod, "KN", 16)
    ok = fails = 0
    for L, layer, page, final, hkv in itertools.product((1, 8), ("sliding", "full"), (1, 64), (False, True), (2, 16)):
        if hkv == 16 and (page == 64 or final):
            continue  # the dp-heads tests only run page 1 and, on an H200, split
        G = 8
        M = max(16, triton.next_power_of_2(G * L))
        block = (getattr(mod, "BLOCK_DECODE", None) if M <= 16 else getattr(mod, "BLOCK_VERIFY", None)) or getattr(mod, "BLOCK_N", 64)
        c = {"L": L, "G": G, "HKV": hkv, "D": 64, "PAGE": page, "WINDOW": 2048 if layer == "sliding" else 0,
             "BLOCK": block, "M": M, "KNEW": knew, "ROPE": layer == "sliding", "FINAL": final,
             "STRIDE": (2 * G * hkv + 2 * hkv) * 64}
        label = f"_attn L={L} {layer:<7} page={page:<2} final={int(final)} hkv={hkv:<2} block={block} M={M}"
        try:
            k = compile_one(attn, c, a.cap, warps, stages, final)
            ptx = k.asm.get("ptx", "")
            flags = []
            if "wgmma" in ptx:
                flags.append("wgmma")
            if "e4m3" in ptx or "f8" in ptx:
                flags.append("fp8")
            n_regs = getattr(k, "n_regs", None) or getattr(getattr(k, "metadata", None), "num_regs", None)
            spill = getattr(k, "n_spills", None) or getattr(getattr(k, "metadata", None), "num_spills", None)
            print(f"ok   {label}  {' '.join(flags) or 'mma'}  regs={n_regs} spills={spill}")
            ok += 1
        except Exception as e:
            fails += 1
            msg = str(e).strip().splitlines()
            print(f"FAIL {label}: {type(e).__name__}: {(msg[-1] if msg else '')[:200]}")
            if "--verbose" in sys.argv:
                traceback.print_exc()
    if comb is not None:
        for L, hq in ((1, 16), (8, 16), (1, 128), (8, 128)):
            c = {"L": L, "HQ": hq, "D": 64, "QKV_STRIDE": 2 * hq * 64 + 4 * (hq // 8) * 64, "GATE_OFF": (hq + 2 * (hq // 8)) * 64,
                 "CHUNK": getattr(mod, "S_CHUNK", 16)}
            label = f"_combine L={L} HQ={hq}"
            try:
                compile_one(comb, c, a.cap, 1, 1, False)
                print(f"ok   {label}")
                ok += 1
            except Exception as e:
                fails += 1
                print(f"FAIL {label}: {type(e).__name__}: {str(e).strip().splitlines()[-1][:200]}")
    print(f"{'PASS' if not fails else 'FAIL'}: {ok} variants compiled for sm_{a.cap}, {fails} failed")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
