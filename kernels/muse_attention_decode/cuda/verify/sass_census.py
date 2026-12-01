"""Per-kernel census of a cuobjdump SASS dump: registers, spills (from -res-usage), instruction counts for
the opcodes that matter in this kernel (QGMMA, LDGSTS, LDSM/STSM, MUFU, F2FP, DEPBAR, BAR, SYNCS/mbarrier,
RED/ATOM), the largest backward-branch loop and its opcode mix. CPU only; takes the paths written by
compile.sh.

    python3 -I sass_census.py verify_kernel.sass verify_kernel.res
"""
from __future__ import annotations

import collections
import re
import sys

KEYS = ("QGMMA", "HGMMA", "HMMA", "LDGSTS", "LDG", "LDS", "STS", "LDSM", "STSM", "MUFU", "F2FP", "PRMT", "FFMA", "FMUL",
        "FMNMX", "SHFL", "DEPBAR", "BAR", "SYNCS", "RED", "ATOM", "WARPSYNC", "BRA", "USETMAXREG", "STG", "EXIT")


def demangle(name: str) -> str:
    m = re.search(r"verify_kernel.*?(\d+)EL?b?(\d)?", name)
    return name[:90]


def opcode(text: str) -> str:
    text = re.sub(r"^@!?U?P[T0-9]+\s+", "", text)
    op = text.split()[0] if text.split() else text
    return op


def loops(insts):
    index = {addr: i for i, (addr, _) in enumerate(insts)}
    found = []
    for i, (addr, text) in enumerate(insts):
        t = re.search(r"\bBRA\s+(?:0x)?([0-9a-f]+)", text)
        if t:
            target = int(t.group(1), 16)
            if target < addr and target in index:
                found.append((i - index[target] + 1, index[target], i))
    return sorted(found, reverse=True)


def main(sass_path: str, res_path: str):
    res = {}
    cur = None
    for ln in open(res_path, encoding="utf-8", errors="replace"):
        m = re.search(r"Function (\S+):", ln)
        if m:
            cur = m.group(1)
        m = re.search(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", ln)
        if m and cur:
            res[cur] = tuple(int(x) for x in m.groups())
    funcs = collections.OrderedDict()
    name = None
    for ln in open(sass_path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*Function : (\S+)", ln)
        if m:
            name = m.group(1)
            funcs[name] = []
            continue
        m = re.match(r"^\s*/\*([0-9a-f]{4,})\*/\s+(.*?);", ln)
        if m and name:
            funcs[name].append((int(m.group(1), 16), m.group(2).strip()))
    for fn, insts in funcs.items():
        reg, stack, shared, local = res.get(fn, (-1, -1, -1, -1))
        ops = collections.Counter(opcode(t).split(".")[0] for _, t in insts)
        print(f"\n== {fn[:100]}")
        print(f"   {len(insts)} instructions | REG {reg} | STACK {stack} | LOCAL {local} B | static shared {shared} B")
        print("   " + ", ".join(f"{k}:{ops[k]}" for k in KEYS if ops[k]))
        qg = collections.Counter(opcode(t) for _, t in insts if opcode(t).startswith("QGMMA"))
        if qg:
            print("   wgmma: " + ", ".join(f"{k} x{v}" for k, v in qg.items()))
        lp = loops(insts)
        # The tile loops: the tightest backward branch around each group of wgmmas (one per inlined copy),
        # and the producer's copy loop (the tightest around the first LDGSTS of each copy).
        seen = set()
        for tag, pred in (("consumer tile loop", lambda t: opcode(t).startswith(("QGMMA", "HGMMA"))),
                          ("producer tile loop", lambda t: opcode(t).startswith("LDGSTS"))):
            marks = [i for i, (_, t) in enumerate(insts) if pred(t)]
            for q in marks:
                enc = sorted([(hi - lo, lo, hi) for n, lo, hi in lp if lo <= q <= hi])
                if not enc:
                    continue
                _, lo, hi = enc[0]
                if (lo, hi) in seen:
                    continue
                seen.add((lo, hi))
                body = [t for _, t in insts[lo:hi + 1]]
                mix = collections.Counter(opcode(t).split(".")[0] for t in body)
                dep = sorted(set(re.sub(r"^@!?U?P[T0-9]+\s+", "", t) for t in body if "DEPBAR" in t))
                spills = sum(1 for t in body if opcode(t).startswith(("STL", "LDL")))
                print(f"   {tag}: {hi - lo + 1} instructions at 0x{insts[lo][0]:x}-0x{insts[hi][0]:x}, {spills} spill ops: "
                      + ", ".join(f"{k}:{v}" for k, v in mix.most_common(18)))
                if dep:
                    print("      DEPBARs: " + "; ".join(dep))
        spills = [a for a, t in insts if opcode(t).startswith(("STL", "LDL"))]
        if spills:
            print(f"   spill ops in the function: {len(spills)} at " + ", ".join(f"0x{a:x}" for a in spills[:12]) + (" ..." if len(spills) > 12 else ""))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
