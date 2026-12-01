"""v076 = v075 with programmatic dependent launch (PDL) between the Triton attention kernel and its combine kernel: the
attention kernel lets its dependents launch as soon as every one of its programs has started, the combine kernel loads
its gate values, then waits (griddepcontrol.wait) for the attention grid to finish before it reads the partials. Its
launch, scheduling and prologue overlap the attention kernel's tail instead of following it.

    python tools/build_v076.py
"""
from __future__ import annotations

import pathlib

K = pathlib.Path(__file__).resolve().parent.parent / "kernels" / "muse_attention_decode"
src = (K / "v075_b1sdecode.py").read_text(encoding="utf-8")


def rep(a: str, b: str) -> None:
    global src
    assert src.count(a) == 1, (a[:90], src.count(a))
    src = src.replace(a, b)


rep('"""v075: ', '"""v076: v075 with programmatic dependent launch between the attention kernel and its combine kernel (the '
    'two-launch shapes: b16/b32 sliding decode and verify): the combine grid launches once every attention program has '
    'started, loads its gate values, and waits (griddepcontrol.wait) for the attention grid before reading the partials, '
    'so its launch and scheduling overlap the attention tail; and COMBINE_CHUNK 8. Box, one process (runs/study/sv_sweep/m011): '
    'b16/b32 sliding decode 13.7/17.0 -> 12.0/15.7 us, b16/b32 sliding verify 16.3/21.9 -> 15.8/21.0.\n\nv075: ')
rep('import triton.language as tl\n', 'import triton.language as tl\nfrom triton.language.extra.cuda import gdc_launch_dependents, gdc_wait\n')
rep('''          NCOPY: tl.constexpr, SUM_DOT: tl.constexpr):
    b = tl.program_id(0)''', '''          NCOPY: tl.constexpr, SUM_DOT: tl.constexpr, PDL: tl.constexpr):
    if PDL:
        gdc_launch_dependents()   # the combine kernel may launch once every program here has started
    b = tl.program_id(0)''')
rep('''    t = tl.program_id(0)
    hq = tl.program_id(1)
    b = t // L
    j = t % L
    base = ((b * HQ + hq) * L + j) * num_splits
    offs = tl.arange(0, CHUNK)
    d = tl.arange(0, D)
''', '''    t = tl.program_id(0)
    hq = tl.program_id(1)
    b = t // L
    j = t % L
    base = ((b * HQ + hq) * L + j) * num_splits
    offs = tl.arange(0, CHUNK)
    d = tl.arange(0, D)
    gate = tl.load(qkv_ptr + t * QKV_STRIDE + GATE_OFF + hq * D + d).to(tl.float32)   # an input: before the wait
    gdc_wait()   # the attention grid's partials (a no-op without programmatic dependent launch)
''')
rep('''    gate = tl.load(qkv_ptr + t * QKV_STRIDE + GATE_OFF + hq * D + d).to(tl.float32)
    y = o * r * tl.sigmoid(gate)''', '''    y = o * r * tl.sigmoid(gate)''')
rep('COMBINE_CHUNK = 16\n', 'COMBINE_CHUNK = 8   # box, one process: 8 beats 16 by 0.2 to 1.3 us on the four combine shapes\n'
    'PDL_COMBINE = 1     # programmatic dependent launch of the combine kernel after the attention kernel (box: -0.25 to -0.4 us)\n')
rep('''                         SUM_DOT=int(SUM_DOT),
''', '''                         SUM_DOT=int(SUM_DOT), PDL=bool(PDL_COMBINE) and S > 1 and merge == 0,
''')
rep('''                          GATE_OFF=(HQ + 2 * HKV) * D, CHUNK=COMBINE_CHUNK, num_warps=COMBINE_WARPS)''',
    '''                          GATE_OFF=(HQ + 2 * HKV) * D, CHUNK=COMBINE_CHUNK, num_warps=COMBINE_WARPS,
                          launch_pdl=bool(PDL_COMBINE))''')
(K / "v076_pdlcombine.py").write_text(src, encoding="utf-8", newline="\n")
print("wrote", K / "v076_pdlcombine.py")
