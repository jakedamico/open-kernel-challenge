"""A batch for one judge check: many variants in one file, checked and timed on the judge's H200.

The judge runs a check as: import the file (untimed, prints allowed), its 16 tests on kernel_fn,
timing of kernel_fn if they pass; 15 minutes in all, the last 16,000 characters of stdout back as
the log tail. It rejects imports of the reference, importlib and inspect, so a check can't load
other files: the variants have to be IN the file. The builder here puts them there:

    python -m harness batch build muse_attention_decode kernels/muse_attention_decode/v005_fp8qk.py \
        kernels/muse_attention_decode/v009_rope_tables.py --grid "v009_rope_tables:M_MIN=16,64;NUM_WARPS_DECODE=1,4" \
        --judge baseline -o kernels/muse_attention_decode/b001_first.py
    python -m harness batch dry kernels/muse_attention_decode/b001_first.py      # on the 5070: runs, fits?
    python -m harness check muse_attention_decode kernels/muse_attention_decode/b001_first.py --why ... --expect 1

Each variant file is parsed and every name it binds at module level gets a suffix (kernel_fn ->
kernel_fn__v0, BLOCK_DECODE -> BLOCK_DECODE__v0, _attn -> _attn__v0), consistently through its code,
so the variants coexist as plain module-level code: Triton sees real source in a real file, nothing
is exec'd or imported dynamically. SGLang's baseline.py goes in the same way (suffix __base), so on
the H200 the block times every variant paired against SGLang's kernel in-process, the way the
judge does. A --grid turns one file into several variants that differ in module globals, set
through globals() before each one runs, as tools/measure_wrap.py does.

Then harness/batch_block.py is appended: at import it runs the judge's own correctness check
(copied from reference.py and checks.py, on the judge's 16 test shapes) on every variant, times
the passing ones on the 12 scored shapes (a screen at few reps, the best again at more), stops
starting work at --budget seconds, and prints a summary and a JSON line last, so they survive the
log tail. The file's own kernel_fn, the one the judge tests and times, is --judge: SGLang's
baseline (passes; the judge's own number then reads about 1.0x, which calibrates the block's
timing against it) or a variant. The bundle is marked `# okc: batch` on line 2: `submit` refuses
it, `check` parses its log into the ledger.

Only muse_attention_decode for now: the inputs and the check in the block are that problem's.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARK = "# okc: batch"
LOG_TAIL = 16000
DEFAULT_SEEDS = [11, 22]
GUARDED_IMPORTS = ("sgl_kernel", "sglang", "flashinfer")  # the baseline's; absent or aborting off Hopper


# ---- renaming ----
def _scan(nodes, names: set, stores: bool):
    """Names a scope binds in ways that can't be renamed consistently with uses (parameters are the
    caller's business, except/import/match names are strings) plus nested defs, and with stores=True
    (class bodies) every stored name; never descends into nested scopes."""
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            continue
        if isinstance(node, ast.Lambda):
            continue
        if isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names.add(node.rest)
        elif stores and isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        _scan(ast.iter_child_nodes(node), names, stores)


def _params(args: ast.arguments) -> set:
    return {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs + [x for x in (args.vararg, args.kwarg) if x]}


class _Renamer(ast.NodeTransformer):
    """Rename module-level names consistently; a name a function or class rebinds in a way that can't
    follow (a parameter, an except/import/match name, a nested def, a class attribute) shadows the
    module's inside that scope and stays."""

    def __init__(self, mapping: dict):
        self.map = mapping
        self.scopes: list[tuple[str, set]] = []

    def _shadowed(self, name: str) -> bool:
        for i in range(len(self.scopes) - 1, -1, -1):
            kind, names = self.scopes[i]
            if kind == "class" and i != len(self.scopes) - 1:
                continue  # a class body's names are invisible to the functions inside it
            if name in names:
                return True
        return False

    def _new(self, name: str) -> str:
        return self.map[name] if name in self.map and not self._shadowed(name) else name

    def visit_Name(self, node):
        node.id = self._new(node.id)
        return node

    def visit_Global(self, node):
        node.names = [self.map.get(n, n) for n in node.names]
        return node

    def visit_Nonlocal(self, node):
        node.names = [self._new(n) for n in node.names]
        return node

    def _arguments(self, args: ast.arguments):
        for a in args.posonlyargs + args.args + args.kwonlyargs + [x for x in (args.vararg, args.kwarg) if x]:
            if a.annotation:
                a.annotation = self.visit(a.annotation)
        args.defaults = [self.visit(d) for d in args.defaults]
        args.kw_defaults = [self.visit(d) if d else d for d in args.kw_defaults]

    def _function(self, node):
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        self._arguments(node.args)
        if node.returns:
            node.returns = self.visit(node.returns)
        node.name = self._new(node.name)
        local = _params(node.args)
        _scan(node.body, local, stores=False)
        self.scopes.append(("function", local))
        node.body = [self.visit(s) for s in node.body]
        self.scopes.pop()
        return node

    visit_FunctionDef = visit_AsyncFunctionDef = _function

    def visit_Lambda(self, node):
        self._arguments(node.args)
        self.scopes.append(("function", _params(node.args)))
        node.body = self.visit(node.body)
        self.scopes.pop()
        return node

    def visit_ClassDef(self, node):
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        node.bases = [self.visit(b) for b in node.bases]
        node.keywords = [self.visit(k) for k in node.keywords]
        node.name = self._new(node.name)
        local: set = set()
        _scan(node.body, local, stores=True)
        self.scopes.append(("class", local))
        node.body = [self.visit(s) for s in node.body]
        self.scopes.pop()
        return node


def module_bindings(tree: ast.Module) -> tuple[set, list]:
    """(names the module binds at top level, through if/try/for/with blocks too, plus names any
    function declares global; the top-level import statements)."""
    bound, imports = set(), []

    def top(stmts):
        for s in stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(s.name)
            elif isinstance(s, (ast.Import, ast.ImportFrom)):
                imports.append(s)
            elif isinstance(s, (ast.If, ast.For, ast.While, ast.With, ast.Try)):
                for field in ("body", "orelse", "finalbody"):
                    top(getattr(s, field, []) or [])
                for h in getattr(s, "handlers", []):
                    top(h.body)
                if isinstance(s, ast.For):
                    bound.update(n.id for n in ast.walk(s.target) if isinstance(n, ast.Name))
                if isinstance(s, ast.With):
                    for item in s.items:
                        if item.optional_vars:
                            bound.update(n.id for n in ast.walk(item.optional_vars) if isinstance(n, ast.Name))
            else:
                for n in ast.walk(s):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        bound.add(n.id)
                    elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                        break
    top(tree.body)
    for n in ast.walk(tree):
        if isinstance(n, ast.Global):
            bound.update(n.names)
    return bound, imports


def rename_module(src: str, suffix: str, filename: str) -> dict:
    """The module's code with every module-level name suffixed: {"code", "map", "imports", "future",
    "doc", "warnings"}."""
    tree = ast.parse(src, filename)
    doc = ast.get_docstring(tree, clean=True) or ""
    body = tree.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    future, rest, warnings = [], [], []
    for s in body:
        if isinstance(s, ast.ImportFrom) and s.module == "__future__":
            future.append(ast.unparse(s))
        elif isinstance(s, ast.If) and "__name__" in ast.unparse(s.test):
            continue
        else:
            rest.append(s)
    tree.body = rest
    bound, imports = module_bindings(tree)
    bound -= {(a.asname or a.name).split(".")[0] for i in imports for a in i.names}
    mapping = {n: f"{n}__{suffix}" for n in bound}
    for s in rest:
        if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)):
            warnings.append(f"line {s.lineno}: module-level {type(s).__name__} runs at import")
    tree = _Renamer(mapping).visit(tree)
    ast.fix_missing_locations(tree)
    return {"code": ast.unparse(tree), "map": mapping, "imports": [ast.unparse(i) for i in imports],
            "future": future, "doc": doc, "warnings": warnings}


# ---- the bundle ----
def parse_grid(spec: str) -> list[dict]:
    """"NAME=v1,v2;NAME2=v3" -> every combination as a dict (values int, float or str)."""
    import itertools
    axes = []
    for part in [p for p in spec.split(";") if p.strip()]:
        name, _, values = part.partition("=")
        vals = []
        for v in values.split(","):
            v = v.strip()
            vals.append(int(v) if re.fullmatch(r"-?\d+", v) else float(v) if re.fullmatch(r"-?\d*\.\d+", v) else v)
        axes.append([(name.strip(), v) for v in vals])
    return [dict(c) for c in itertools.product(*axes)] if axes else [{}]


def variant_name(stem: str, point: dict) -> str:
    return stem + ("[" + ",".join(f"{k}={v}" for k, v in point.items()) + "]" if point else "")


def parse_variant_name(s: str) -> tuple[str, dict]:
    m = re.fullmatch(r"([^\[\]]+)(?:\[(.*)\])?", s.strip())
    if not m:
        raise SystemExit(f"bad variant name {s!r}: stem or stem[K=V,...]")
    point = {}
    for kv in (m.group(2) or "").split(","):
        if kv.strip():
            k, _, v = kv.partition("=")
            point[k.strip()] = parse_grid(f"{k}={v}")[0][k.strip()]
    return m.group(1), point


def guard_imports(code: str) -> str:
    """The baseline's imports of SGLang's kernels, wrapped: absent or aborting on a non-Hopper GPU,
    and the block skips the baseline when _OKC_SGLANG is False."""
    lines = code.splitlines()
    guarded = [i for i, l in enumerate(lines) if re.match(r"(from|import) (" + "|".join(GUARDED_IMPORTS) + r")[\s.]", l)]
    if not guarded:
        return code + "\n_OKC_SGLANG = True\n"
    body = ["try:"] + ["    " + lines[i] for i in guarded] + ["    _OKC_SGLANG = True",
            "except Exception as _okc_e:", "    _OKC_SGLANG = False",
            "    print(f'[batch] SGLang kernels unavailable here: {type(_okc_e).__name__}: {str(_okc_e)[:120]}', flush=True)"]
    kept = [l for i, l in enumerate(lines) if i not in guarded]
    return "\n".join(body + [""] + kept) + "\n"


def build(problem: str, kernels: list[str], out: str, grids: list[str], judge: str, budget: int, screen: int,
          reps: int, keep: int, seeds: list[int], cases: str, shapes: str, baseline: bool, show_fails: int,
          time_failing: bool, note: str, detail_chars: int = 6000, no_timing: bool = False) -> dict:
    if problem != "muse_attention_decode":
        raise SystemExit("batch build: only muse_attention_decode for now (the block's inputs and check are its)")
    spec = json.loads((ROOT / "problems" / problem / "spec.json").read_text(encoding="utf-8"))
    files = [Path(k) for k in kernels]
    stems = [f.stem for f in files]
    if len(set(stems)) != len(stems):
        raise SystemExit("batch build: kernel files need distinct names")
    per_stem: dict[str, list[dict]] = {s: [{}] for s in stems}
    for g in grids:
        target, _, grid = g.partition(":")
        if not grid:
            raise SystemExit(f'--grid needs "<stem or *>:NAME=v1,v2;..." , got {g!r}')
        for s in ([*stems] if target.strip() == "*" else [target.strip()]):
            if s not in per_stem:
                raise SystemExit(f"--grid names {s!r}, not one of {', '.join(stems)}")
            per_stem[s] = [{**a, **b} for a in per_stem[s] for b in parse_grid(grid)]

    sections, variants, imports_seen, future, shas = [], [], {}, [], {}
    for n, f in enumerate(files):
        src = f.read_text(encoding="utf-8")
        shas[f.stem] = hashlib.sha256(src.encode("utf-8")).hexdigest()
        r = rename_module(src, f"v{n}", str(f))
        if "kernel_fn" not in r["map"]:
            raise SystemExit(f"{f}: no module-level kernel_fn")
        for w in r["warnings"]:
            print(f"  note {f.name}: {w}")
        for imp in r["imports"]:
            for alias in re.findall(r"(?:import|,)\s+([\w.]+)(?:\s+as\s+(\w+))?", imp):
                name = (alias[1] or alias[0]).split(".")[0]
                if imports_seen.setdefault(name, imp) != imp and name not in ("TypedDict",):
                    raise SystemExit(f"{f}: `{imp}` binds {name}, which another variant binds with `{imports_seen[name]}`")
        future += [x for x in r["future"] if x not in future]
        for point in per_stem[f.stem]:
            missing = [k for k in point if k not in r["map"]]
            if missing:
                raise SystemExit(f"{f}: --grid names {', '.join(missing)}, not module globals of it")
            variants.append({"name": variant_name(f.stem, point), "fn": r["map"]["kernel_fn"], "sha": shas[f.stem][:12],
                             "set": {r["map"][k]: v for k, v in point.items()}})
        head = [f"# {'=' * 24} variant v{n}: {f.as_posix()}  sha256 {shas[f.stem]}  {len(per_stem[f.stem])} variant(s) {'=' * 8}"]
        head += [f"#   {l}" for l in r["doc"].splitlines()[:10]]
        sections.append("\n".join(head) + "\n" + r["code"] + "\n")

    base_fn = None
    if baseline:
        bp = ROOT / "problems" / problem / "baseline.py"
        bsrc = bp.read_text(encoding="utf-8")
        r = rename_module(bsrc, "base", str(bp))
        base_fn = r["map"]["kernel_fn"]
        sections.append(f"# {'=' * 24} baseline: {bp.relative_to(ROOT).as_posix()}  sha256 {hashlib.sha256(bsrc.encode()).hexdigest()}  "
                        f"(SGLang's kernel, timed against in-process on Hopper) {'=' * 8}\n" + guard_imports(r["code"]))

    jstem, jpoint = parse_variant_name(judge)
    if jstem == "baseline":
        if not baseline:
            raise SystemExit("--judge baseline needs the baseline bundled")
        judge_fn, judge_set = base_fn, {}
    else:
        if jstem not in stems:
            raise SystemExit(f"--judge {judge!r}: not one of baseline, {', '.join(stems)}")
        v = next(v for v in variants if v["name"] == variant_name(jstem, jpoint))
        judge_fn, judge_set = v["fn"], v["set"]
    judge_section = (f"# {'=' * 24} the kernel the judge tests and times: {judge} {'=' * 8}\n"
                     f"def kernel_fn(data):\n    return {judge_fn}(data)\n")

    want_cases = spec["tests"] if cases == "all" else [spec["tests"][int(i)] for i in cases.split(",") if i.strip()]
    want_shapes = spec["benchmarks"] if shapes == "all" else [spec["benchmarks"][int(i)] for i in shapes.split(",") if i.strip()]
    batch = {"problem": problem, "judge": judge, "baseline_fn": base_fn, "budget_s": budget, "screen": screen, "reps": reps,
             "keep": keep, "seeds": seeds, "cases": want_cases, "shapes": want_shapes, "show_fails": show_fails,
             "time_failing": time_failing, "detail_chars": detail_chars, "no_timing": no_timing}
    block = (ROOT / "harness" / "batch_block.py").read_text(encoding="utf-8")
    block = block.replace("__OKC_BATCH__", repr(batch)).replace("__OKC_VARIANTS__", repr(variants))
    tail = "".join(f"\n{k} = {v!r}  # the judge-tested variant's setting" for k, v in judge_set.items())

    cmd = "python -m harness batch build " + " ".join(sys.argv[3:]) if sys.argv[1:3] == ["batch", "build"] else ""
    doc = [f"A batch for one judge check of {problem}: {len(variants)} variant(s) from {len(files)} file(s), checked and timed",
           "at import against SGLang's kernel; kernel_fn (what the judge tests) is " + judge + ".",
           f"Built {time.strftime('%Y-%m-%d %H:%M')} by harness/batch.py" + (f":\n    {cmd}" if cmd else "") + (f"\n{note}" if note else ""),
           "", "Variants:"] + [f"  {v['name']}  ({v['sha']})" for v in variants]
    text = (f"# okc: problem={problem}\n{MARK}: {len(variants)} variants; a check-run bundle, never submit it\n"
            + '"""\n' + "\n".join(doc) + '\n"""\n' + "".join(x + "\n" for x in future) + "\n"
            + "\n".join(sections) + "\n" + judge_section + "\n" + block + tail + "\n")
    compile(text, out, "exec")
    Path(out).write_text(text, encoding="utf-8", newline="\n")
    return {"out": out, "variants": [v["name"] for v in variants], "bytes": len(text.encode("utf-8")), "judge": judge}


# ---- results ----
def is_batch(path) -> bool:
    try:
        with open(path, encoding="utf-8") as f:
            f.readline()
            return f.readline().startswith(MARK)
    except OSError:
        return False


def parse_log(log: str) -> dict | None:
    """The block's JSON line, the last one that decodes. The judge's Kineto profiler lines
    (`USDT:... profiler_start`) can follow the JSON on the same line or be spliced ahead of the
    marker, so the marker is searched anywhere in a line and trailing text is tolerated."""
    mark = "[batch] json "
    hits = [l[l.index(mark) + len(mark):] for l in log.splitlines() if mark in l]
    dec = json.JSONDecoder()
    for text in reversed(hits):
        try:
            obj, _ = dec.raw_decode(text.strip())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "variants" in obj:
            return obj
    return None


def ranked(variants: list[dict]) -> list[dict]:
    """Best first, as the block's summary orders them: by speedup, else by time; untimed last."""
    def key(v):
        timed = v.get("time_us") is not None
        return (not timed, -v["speedup"] if v.get("speedup") is not None else v.get("time_us") or float("inf"))
    return sorted(variants, key=key)


def table(r: dict) -> str:
    rows = [f"batch on {r.get('gpu')}: {len(r.get('variants', []))} variants, {r.get('s')} s, baseline {'in-process' if r.get('baseline') else 'none'}, judge-tested {r.get('judge')}"]
    for n, v in enumerate(ranked(r.get("variants", [])), 1):
        num = (f"{v['speedup']:.4f}x [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] at {v.get('reps')} reps" if v.get("speedup")
               else f"{v['time_us']:.1f} us at {v.get('reps')} reps" if v.get("time_us") else "not timed")
        rows.append(f"  #{n:<3} {v['name']:<44} {'ok  ' if v.get('ok') else 'FAIL'} {v.get('cases', ''):>5}  {num}  {v.get('note', '')}")
    return "\n".join(rows)


def dry(path: str) -> int:
    """Inside the image: import the bundle (which runs the block) and report what a check would see."""
    import importlib.util
    import io

    class Tee(io.TextIOBase):
        def __init__(self, *outs):
            self.outs = outs

        def write(self, s):
            for o in self.outs:
                o.write(s)
            return len(s)

        def flush(self):
            for o in self.outs:
                o.flush()

    buf = io.StringIO()
    real = sys.stdout
    sys.stdout = Tee(real, buf)
    t = time.time()
    try:
        spec = importlib.util.spec_from_file_location("okc_batch_dry", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.stdout = real
    s = time.time() - t
    log = buf.getvalue()
    r = parse_log(log)
    print(f"dry run: import took {s:.0f} s (the check has 900 s for this plus the judge's 16 tests and timing); "
          f"printed {len(log)} characters (the log tail keeps the last {LOG_TAIL})"
          + ("" if len(log) <= LOG_TAIL else f": {len(log) - LOG_TAIL} would be cut from the front"))
    if r is None:
        print("no [batch] json line: the block did not finish (see above)")
        return 1
    print(table(r))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("problem")
    b.add_argument("kernels", nargs="+")
    b.add_argument("-o", "--out", required=True)
    b.add_argument("--grid", action="append", default=[], help='"<stem or *>:NAME=v1,v2;NAME2=v3", repeatable')
    b.add_argument("--judge", default="baseline", help="the kernel the judge tests: baseline, <stem> or <stem>[K=V,...]")
    b.add_argument("--budget", type=int, default=540, help="seconds after which the block starts no new work")
    b.add_argument("--screen", type=int, default=6, help="reps per shape for every variant (even)")
    b.add_argument("--reps", type=int, default=20, help="reps per shape for the best --keep")
    b.add_argument("--keep", type=int, default=4)
    b.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    b.add_argument("--cases", default="all", help="judge test indices for the correctness check, or all")
    b.add_argument("--shapes", default="all", help="scored shape indices for timing, or all")
    b.add_argument("--no-baseline", action="store_true", help="leave SGLang's kernel out (no speedups, times only)")
    b.add_argument("--show-fails", type=int, default=3, help="failing cases printed per variant")
    b.add_argument("--time-failing", action="store_true", help="time variants that fail the check too")
    b.add_argument("--no-timing", action="store_true", help="the correctness matrix only: no graph captures or replays (the phase that ran only in the two checks that faulted, Oct 29)")
    b.add_argument("--detail-chars", type=int, default=6000,
                   help="stop printing failing cases and head maps past this many characters (the judge appends about 2k of its own lines; the tail keeps 16,000; the JSON line comes last)")
    b.add_argument("--note", default="", help="a line for the bundle's docstring")
    d = sub.add_parser("dry")
    d.add_argument("bundle")
    a = ap.parse_args(argv)
    if a.cmd == "dry":
        return dry(a.bundle)
    r = build(a.problem, a.kernels, a.out, a.grid, a.judge, a.budget, a.screen, a.reps, a.keep,
              [int(s) for s in a.seeds.split(",")], a.cases, a.shapes, not a.no_baseline, a.show_fails, a.time_failing, a.note,
              a.detail_chars, no_timing=a.no_timing)
    print(f"wrote {r['out']}: {len(r['variants'])} variants, {r['bytes'] // 1024} KB, judge-tested {r['judge']}")
    for v in r["variants"]:
        print(f"  {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
