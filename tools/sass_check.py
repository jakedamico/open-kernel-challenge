"""Compile a kernel file's _attn for sm_90 on the CPU (nothing is launched) and report what its main
loop does in SASS: the DEPBAR waits (a `DEPBAR.LE SB0, 0x0` means the loop drains every outstanding
copy each iteration, the pathology the Oct 29 research report found in v021), the instruction mix,
registers and shared memory. Adapted from research_notes/H200 attention decode techniques/artifacts/
compile_tool/. Runs inside the judge image, which has the same Triton 3.8 and ptxas as the judge:

    python -m harness run -- python tools/sass_check.py kernels/muse_attention_decode/v022_fused.py \
        --variant "decode:L=1,M=16,BLOCK=64:nw=2,ns=2" --variant "decode_s4:L=1,M=16,BLOCK=64:nw=2,ns=4" \
        --variant "verify:L=8,M=64,BLOCK=128:nw=4,ns=2"

Each --variant is name:constexpr overrides:launch options. Unlisted constexprs take the kernel file's
module defaults where the names match, else the base table below. Prints one block per variant and
writes the TTGIR, PTX, cubin and SASS to --out (default /tmp/sass_check/<file stem>/).
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/sass_check_cache")
import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

PTR_TYPES = {
    "qkv_ptr": "*bf16", "loc_ptr": "*i64", "k_cache_ptr": "*fp8e4nv", "v_cache_ptr": "*fp8e4nv",
    "table_ptr": "*i32", "seqlens_ptr": "*i32", "k_scale_ptr": "*fp32", "v_scale_ptr": "*fp32",
    "lo_cos_ptr": "*fp32", "lo_sin_ptr": "*fp32", "hi_cos_ptr": "*fp32", "hi_sin_ptr": "*fp32",
    "acc_ptr": "*fp32", "m_ptr": "*fp32", "l_ptr": "*fp32", "out_ptr": "*bf16", "cnt_ptr": "*i32", "ws_o_ptr": "*fp32", "ws_l_ptr": "*fp32",
    "qk_scale": "fp32", "scale_log2": "fp32", "eps": "fp32",
    "max_pages": "i32", "keys_per_split": "i32", "num_splits": "i32", "heads": "i32",
}
BASE = dict(L=1, G=8, HKV=2, D=64, PAGE=1, WINDOW=0, BLOCK=64, M=16, KNEW=16, ROPE=False, FINAL=False, STRIDE=2304,
            LO_BITS=12, HI=1024, SC=4)
SASS_KEYS = ("LDGSTS", "LDGDEPBAR", "DEPBAR", "LDG", "LDS", "STS", "LDSM", "BAR", "HMMA", "QMMA", "HGMMA", "MUFU", "SHFL",
             "F2FP", "I2F", "F2F", "BRA", "RED", "ATOM")


def parse_variant(spec: str):
    parts = spec.split(":")
    name, over, launch = parts[0], {}, {"num_warps": 2, "num_stages": 2}
    if len(parts) > 1 and parts[1]:
        for kv in parts[1].split(","):
            k, v = kv.split("=")
            over[k.strip()] = {"True": True, "False": False}.get(v.strip(), int(v) if v.strip().lstrip("-").isdigit() else v.strip())
    if len(parts) > 2 and parts[2]:
        for kv in parts[2].split(","):
            k, v = kv.split("=")
            launch[{"nw": "num_warps", "ns": "num_stages", "maxnreg": "maxnreg"}.get(k.strip(), k.strip())] = int(v)
    return name, over, launch


def main_loop(sass: str):
    """The largest backward-branch loop in the SASS (cuobjdump prints `BRA 0x...` targets): its
    instructions, the DEPBAR operands and the opcode mix."""
    insts = []  # (address, text)
    for ln in sass.splitlines():
        m = re.match(r"^\s*/\*([0-9a-f]{4,})\*/\s+(.*?);", ln)
        if m:
            insts.append((int(m.group(1), 16), m.group(2).strip()))
    index = {addr: i for i, (addr, _) in enumerate(insts)}
    loops = []
    for i, (addr, text) in enumerate(insts):
        if re.search(r"\bBRA\b", text):
            t = re.search(r"\bBRA\s+(?:0x)?([0-9a-f]+)", text)
            if t:
                target = int(t.group(1), 16)
                if target < addr and target in index:
                    body = [x for _, x in insts[index[target]:i + 1]]
                    loops.append((len(body), body))
    if not loops:
        return None
    n, body = max(loops, key=lambda x: x[0])
    ops = collections.Counter()
    for inst in body:
        op = re.sub(r"^@!?U?P[T0-9]+\s+", "", inst).split()[0]
        ops[op.split(".")[0]] += 1
    depbars = [re.sub(r"^@!?U?P[T0-9]+\s+", "", x) for x in body if "DEPBAR" in x]
    return n, ops, depbars


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel")
    ap.add_argument("--variant", action="append", default=[], help="name:K=V,...:nw=2,ns=2")
    ap.add_argument("--fn", default="_attn")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    path = Path(a.kernel).resolve()
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, a.fn)
    names = fn.arg_names
    out = Path(a.out or f"/tmp/sass_check/{path.stem}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"triton {triton.__version__} | {path.name}.{a.fn} | sm_90 | out {out}")
    variants = [parse_variant(v) for v in a.variant] or [("decode", {}, {"num_warps": 2, "num_stages": 2}),
                                                           ("verify", {"L": 8, "M": 64, "BLOCK": 128}, {"num_warps": 4, "num_stages": 2})]
    for name, over, launch in variants:
        cfg = dict(BASE)
        for k in names:  # the file's own module-level tunables fill constexprs of the same name
            if k not in cfg and hasattr(mod, k) and isinstance(getattr(mod, k), (int, bool, str)) and getattr(mod, k) is not None:
                cfg[k] = getattr(mod, k)
        cfg.update(over)
        sig, consts, attrs = {}, {}, {}
        for i, k in enumerate(names):
            if k in cfg:
                sig[k] = "constexpr"
                consts[k] = cfg[k]
            elif k in PTR_TYPES:
                sig[k] = PTR_TYPES[k]
                if PTR_TYPES[k].startswith("*") or k in ("max_pages", "keys_per_split"):
                    attrs[(i,)] = [["tt.divisibility", 16]]
            else:
                raise SystemExit(f"{k}: no type known; add it to PTR_TYPES or BASE")
        print(f"\n== {name}: {', '.join(f'{k}={v}' for k, v in over.items()) or 'defaults'} | {launch}")
        try:
            src = ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs)
            k = triton.compile(src, target=GPUTarget("cuda", 90, 32), options=launch)
        except Exception as e:  # noqa: BLE001
            print("   COMPILE FAILED:", str(e).strip().splitlines()[-1][:300])
            continue
        for ext in ("ttgir", "ptx"):
            (out / f"{name}.{ext}").write_text(k.asm[ext], encoding="utf-8")
        cub = out / f"{name}.cubin"
        cub.write_bytes(k.asm["cubin"])
        res = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-res-usage", str(cub)], capture_output=True, text=True)
        m = re.search(r"REG:(\d+).*?LOCAL:(\d+)", res.stdout + res.stderr, flags=re.S)
        regs = int(m.group(1)) if m else -1
        shared = getattr(k.metadata, "shared", None)
        print(f"   registers {regs} | spill/local {m.group(2) if m else '?'} B | dynamic shared {shared} B | "
              f"CTAs/SM by registers {65536 // max(1, regs * 32 * launch['num_warps'])}, by shared {(228 * 1024) // max(1, shared or 1)}")
        sass = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-sass", str(cub)], capture_output=True, text=True).stdout
        (out / f"{name}.sass").write_text(sass, encoding="utf-8")
        ml = main_loop(sass)
        if not ml:
            print("   no loop found in SASS")
            continue
        n, ops, depbars = ml
        drain = any(re.search(r"DEPBAR\.LE\s+SB0,\s*0x0\b", x) for x in depbars)
        print(f"   main loop: {n} instructions | {'DRAINS every copy (DEPBAR.LE SB0, 0x0)' if drain else 'keeps copies in flight'}")
        print("   DEPBARs:", "; ".join(sorted(set(depbars))) or "none")
        print("   opcodes:", ", ".join(f"{k}:{v}" for k, v in ops.most_common(18)))
        print("   key ops:", ", ".join(f"{k}:{ops[k]}" for k in SASS_KEYS if ops.get(k)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
