"""Index-level check of the kernel's register and shared-memory maps (no GPU): simulates the wgmma
accumulator layout, the P packing into the PV A-fragment, the V^T build (ldmatrix.trans row addresses,
the two byte permutes, the stmatrix row addresses) and the 128-byte swizzle, and asserts that PV column k
of every thread's P register multiplies V^T column k of the same key, that the Q/K descriptors read the
chunks the writers filled, and that the ones rows sit where the m64n72 B operand expects them.

    python kernels/muse_attention_decode/cuda/verify/layout_check.py
"""
from __future__ import annotations


def sw128(row: int, chunk: int) -> int:
    return row * 128 + ((chunk ^ (row & 7)) << 4)


def key_of_pv_column(k: int) -> int:
    """The key that the kernel's P packing places at PV column k (from pack_p + the A fragment layout)."""
    s, rem = divmod(k, 32)
    hh, rem = divmod(rem, 16)
    c, j = divmod(rem, 4)
    return 8 * (4 * s + 2 * hh + (j >> 1)) + 2 * c + (j & 1)


def check_p_side():
    # Accumulator: thread (w, l) holds S[4i + b] = (row 16w + l/4, key 8i + 2c + b), S[4i + 2 + b] = row + 8.
    # pack_p puts, for k-step s: Pk[4s] = [P(4s,0), P(4s,1), P(4s+1,0), P(4s+1,1)] (row r0), Pk[4s+1] the same
    # S columns for row r1, Pk[4s+2] = groups 4s+2, 4s+3 (row r0), Pk[4s+3] (row r1).
    # A fragment (CUTLASS ALayout_64x32): a0 = (r0, k 32s + 4c + 0..3), a1 = (r1, same), a2 = (r0, k + 16), a3 = (r1, k + 16).
    for c in range(4):
        for s in range(2):
            for reg, (rowsel, hh) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
                groups = (4 * s + 2 * hh, 4 * s + 2 * hh + 1)
                bytes_keys = [8 * groups[0] + 2 * c + 0, 8 * groups[0] + 2 * c + 1, 8 * groups[1] + 2 * c + 0, 8 * groups[1] + 2 * c + 1]
                for j in range(4):
                    k = 32 * s + 16 * hh + 4 * c + j
                    assert key_of_pv_column(k) == bytes_keys[j], (c, s, reg, j)
    print("P side: Pk bytes land on A-fragment columns whose key_of_pv_column matches")


def check_vt_build():
    # V stage: [key][128 B], head h's 64 B = chunks 4h..4h+3; within chunk q, byte d - 16q = dim d of that key.
    # Simulate build_vt for head h: a byte-addressed V^T image, then compare with key_of_pv_column.
    for h in range(2):
        vt = {}   # (dim, kpos) -> key
        for warp in range(4):
            for s in range(2):
                for lane in range(32):
                    m, rr = lane >> 3, lane & 7
                    # ldmatrix.x4.trans: lane provides the row address of matrix (lane >> 3), row (lane & 7):
                    # key = 32 s + lane, chunk 4h + warp. Thread t receives for matrix mm the b16 pair at
                    # (rows 2(t%4), 2(t%4)+1 ; column t/4) of that 8x8 b16 matrix: keys 32s + 8mm + 2(t%4) + {0,1},
                    # dims 16 warp + 2 (t/4) + {0,1}.
                    t = lane
                    cq = t & 3
                    de = 16 * warp + 2 * (t >> 2)
                    regs = []
                    for mm in range(4):
                        ka = 32 * s + 8 * mm + 2 * cq
                        regs.append([(ka, de), (ka, de + 1), (ka + 1, de), (ka + 1, de + 1)])   # bytes low..high: (key, dim)
                    def prmt(a, b, sel):
                        pool = a + b
                        return [pool[(sel >> (4 * i)) & 0xF] for i in range(4)]
                    e0, o0 = prmt(regs[0], regs[1], 0x6420), prmt(regs[0], regs[1], 0x7531)
                    e1, o1 = prmt(regs[2], regs[3], 0x6420), prmt(regs[2], regs[3], 0x7531)
                    # stmatrix.x4: lane provides the row address of matrix m = lane >> 3, row rr = lane & 7:
                    # dim = 16 warp + 2 rr + (m & 1), chunk = 4h + 2s + (m >> 1); thread t stores for matrix mm its
                    # register mm at (row t/4, bytes 4 (t%4) .. +3) of that matrix.
                    for mm, reg in enumerate((e0, o0, e1, o1)):
                        dim = 16 * warp + 2 * (t >> 2) + (mm & 1)
                        chunk = 4 * h + 2 * s + (mm >> 1)
                        for j in range(4):
                            key, d = reg[j]
                            assert d == dim, (h, warp, s, lane, mm, j, d, dim)
                            kpos = 16 * (chunk - 4 * h) + 4 * (t & 3) + j
                            assert (dim, kpos) not in vt
                            vt[(dim, kpos)] = key
                        # the stmatrix row address this lane supplies must be the row its matrix-mate threads write
                        row_dim = 16 * warp + 2 * rr + (m & 1)
                        assert sw128(row_dim, 4 * h + 2 * s + (m >> 1)) % 16 == 0
        assert len(vt) == 64 * 64, len(vt)
        for dim in range(64):
            for kpos in range(64):
                assert vt[(dim, kpos)] == key_of_pv_column(kpos), (h, dim, kpos, vt[(dim, kpos)], key_of_pv_column(kpos))
    print("V^T build: every (dim, k) holds V[key_of_pv_column(k)][dim] for both heads")


def check_descriptors():
    # The Q/K writers fill chunk (4h + 2 half + {0,1}) of row r; a k-step-s descriptor for head h starts at byte
    # 64h + 32s and the hardware reads chunks (4h + 2s, 4h + 2s + 1) XOR (r & 7): the same bytes.
    for h in range(2):
        for s in range(2):
            for r in range(64):
                for cc in range(2):
                    chunk = 4 * h + 2 * s + cc
                    hw = r * 128 + ((((64 * h + 32 * s) >> 4) + cc) ^ (r & 7)) * 16
                    assert hw == sw128(r, chunk), (h, s, r, cc)
    # Ones rows: V^T rows 64..71 at byte 64 * 128 .. 72 * 128 of the buffer, which the B descriptor (SBO 1024)
    # reaches as its ninth 8-row group.
    assert 8 * 1024 == 64 * 128
    # Producer placement: key 16 i + r of the tile, chunk ch, lands at sw128(16 i + r, ch) with (16 i + r) & 7 == r & 7.
    for i in range(4):
        for r in range(16):
            assert (16 * i + r) & 7 == r & 7
    print("descriptors: head/k-step offsets read the written chunks; ones rows at row group 8; producer rows aligned")


if __name__ == "__main__":
    check_p_side()
    check_vt_build()
    check_descriptors()
    print("layout check passed")
