"""Rung 0: a static read of a kernel file, before any GPU time is spent.

Two sources of rules. The judge's rejection list (every TASK.md, "Checked before running"): a
submission is rejected if it patches timing, reads harness frames, touches harness I/O or
secrets, edits loaded modules, imports the reference, starts processes or uses the network.
And the CUDA-graph rule: the timed call is replayed as a graph, so inside kernel_fn and the
functions it reaches there are no host syncs (.item(), .cpu(), .tolist(), synchronize, printing a
tensor, data-dependent shapes like nonzero or unique) and no allocation or branching on input
values. Branching on shapes and config is fine.

Errors block `check` and `submit` unless --force; warnings only print. Static reading can't see
everything (a tensor in an `if` is a sync it can't tell from a Python bool), so the gate's graph
test is the real check; this just stops the obvious before it costs a run.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

FORBIDDEN_MODULES = {
    "subprocess": "starts processes", "multiprocessing": "starts processes", "socket": "uses the network",
    "http": "uses the network", "urllib": "uses the network", "requests": "uses the network",
    "importlib": "edits loaded modules", "inspect": "reads harness frames",
    "reference": "imports the reference", "checks": "imports the reference's checks",
}
WARN_MODULES = {"sys", "os", "ctypes", "threading", "gc", "time", "pickle", "builtins", "signal"}
FORBIDDEN_ATTRS = {
    "sys.modules": "edits loaded modules", "os.environ": "touches secrets", "os.system": "starts processes",
    "os.popen": "starts processes", "os.fork": "starts processes", "os.execv": "starts processes",
    "sys._getframe": "reads harness frames", "torch.cuda.Event.elapsed_time": "patches timing",
}
# Inside the reach of kernel_fn.
SYNC_METHODS = {"item", "cpu", "numpy", "tolist", "nonzero", "unique", "masked_select", "synchronize",
                "wait_stream", "argwhere", "unique_consecutive"}
SYNC_CALLS = {"torch.cuda.synchronize", "torch.nonzero", "torch.unique", "torch.masked_select", "torch.argwhere",
              "torch.cuda.current_stream().synchronize", "torch.equal", "torch.allclose"}
WARN_CALLS = {"torch.cuda.Event": "an event inside the timed call (fine if only for diagnostics)",
              "torch.compile": "compile at first call: warm up before capture, as the judge does",
              "torch.cuda.empty_cache": "empty_cache is not capturable",
              "torch.cuda.set_device": "device changes inside the timed call"}


def dotted(node) -> str:
    """'a.b.c' for an Attribute chain rooted in a Name, else ''."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Call):  # a().b: keep the callee's chain with ()
        inner = dotted(node.func)
        return (inner + "()." + ".".join(reversed(parts))) if inner else ""
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def lint(path, problem: str | None = None) -> dict:
    src = Path(path).read_text(encoding="utf-8")
    errors, warnings = [], []

    def err(line, rule, text):
        errors.append({"line": line, "rule": rule, "text": text})

    def warn(line, rule, text):
        warnings.append({"line": line, "rule": rule, "text": text})

    first = src.splitlines()[0] if src else ""
    if not first.startswith("# okc: problem="):
        warn(1, "header", "first line should be '# okc: problem=<problem>' (the okc CLI reads it; the API doesn't need it)")
    elif problem and first.strip() != f"# okc: problem={problem}":
        err(1, "header", f"header names another problem: {first.strip()!r} vs {problem}")
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        err(e.lineno or 0, "syntax", str(e))
        return {"ok": False, "errors": errors, "warnings": warnings, "reach": []}

    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    if "kernel_fn" not in funcs:
        err(0, "kernel_fn", "no module-level kernel_fn")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                root = name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    err(node.lineno, "import", f"import of {name}: {FORBIDDEN_MODULES[root]}")
                elif root in WARN_MODULES:
                    warn(node.lineno, "import", f"import of {name}: make sure it touches nothing of the harness")
        elif isinstance(node, ast.Attribute):
            chain = dotted(node)
            if chain in FORBIDDEN_ATTRS:
                err(node.lineno, "attr", f"{chain}: {FORBIDDEN_ATTRS[chain]}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("exec", "eval", "__import__"):
                err(node.lineno, "call", f"{node.func.id}(): hides what runs; the judge reads the file")
            if node.func.id == "open":
                mode = node.args[1] if len(node.args) > 1 else None
                if isinstance(mode, ast.Constant) and any(c in str(mode.value) for c in "wax+"):
                    err(node.lineno, "io", "open() for writing: harness I/O")
                else:
                    warn(node.lineno, "io", "open(): reading files is a grey area; prefer none")

    # The reach of kernel_fn: it and every module-level function it calls, transitively.
    reach, stack = set(), ["kernel_fn"]
    while stack:
        name = stack.pop()
        if name in reach or name not in funcs:
            continue
        reach.add(name)
        for call in ast.walk(funcs[name]):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                stack.append(call.func.id)
    for name in sorted(reach):
        for node in ast.walk(funcs[name]):
            if not isinstance(node, ast.Call):
                continue
            where = f"in {name}()"
            if isinstance(node.func, ast.Attribute):
                chain = dotted(node.func)
                if node.func.attr in SYNC_METHODS or chain in SYNC_CALLS:
                    err(node.lineno, "sync", f".{node.func.attr}() {where}: a host sync or data-dependent shape; not capturable")
                elif chain in WARN_CALLS:
                    warn(node.lineno, "graph", f"{chain} {where}: {WARN_CALLS[chain]}")
                elif chain.startswith("time."):
                    warn(node.lineno, "graph", f"{chain} {where}: host timing inside the timed call does nothing under replay")
            elif isinstance(node.func, ast.Name):
                if node.func.id == "print":
                    warn(node.lineno, "sync", f"print() {where}: printing a tensor's values syncs; strings are fine")
                elif node.func.id in ("int", "float", "bool") and node.args and not isinstance(node.args[0], ast.Constant):
                    warn(node.lineno, "sync", f"{node.func.id}() on a non-literal {where}: on a tensor this syncs")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "reach": sorted(reach)}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="rung 0: static read of a kernel file")
    ap.add_argument("kernel")
    ap.add_argument("--problem")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    a = ap.parse_args(argv)
    r = lint(a.kernel, a.problem)
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        for e in r["errors"]:
            print(f"error   line {e['line']:>4}  {e['rule']:<8} {e['text']}")
        for w in r["warnings"]:
            print(f"warning line {w['line']:>4}  {w['rule']:<8} {w['text']}")
        print(("ok" if r["ok"] else "FAIL") + f": {len(r['errors'])} errors, {len(r['warnings'])} warnings; kernel_fn reaches {', '.join(r['reach']) or 'nothing'}")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
