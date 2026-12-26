import random

from certified_intervals.fast_matrix import (
    _matrix_max_bits,
    _whole_signknown_gemm_profitable,
    interval_matmul_block_hull_raw,
    interval_matmul_signknown_hull_raw,
)


def _signknown_square(n, nominal_bits, seed):
    rng = random.Random(seed)
    base = 1 << (nominal_bits - 4)

    def one():
        lo, hi = [], []
        for _ in range(n):
            lr, hr = [], []
            for _ in range(n):
                mag = base + rng.getrandbits(max(8, nominal_bits - 6))
                width = rng.randrange(0, 5)
                if rng.getrandbits(1):
                    l, h = mag, mag + width
                else:
                    l, h = -(mag + width), -mag
                lr.append(l); hr.append(h)
            lo.append(lr); hi.append(hr)
        return lo, hi

    alo, ahi = one(); blo, bhi = one()
    return alo, ahi, blo, bhi


def _signknown_rect(nr, inner, nc, nominal_bits, seed):
    rng = random.Random(seed)
    base = 1 << (nominal_bits - 4)

    def one(rows, cols):
        lo, hi = [], []
        for _ in range(rows):
            lr, hr = [], []
            for _ in range(cols):
                mag = base + rng.getrandbits(max(8, nominal_bits - 6))
                width = rng.randrange(0, 5)
                if rng.getrandbits(1):
                    l, h = mag, mag + width
                else:
                    l, h = -(mag + width), -mag
                lr.append(l); hr.append(h)
            lo.append(lr); hi.append(hr)
        return lo, hi

    alo, ahi = one(nr, inner); blo, bhi = one(inner, nc)
    return alo, ahi, blo, bhi


def test_whole_signknown_gate_boundaries():
    cases = [
        (256, 64, False), (256, 96, True),
        (320, 32, False), (320, 64, True),
        (384, 64, False), (384, 96, True),
        (512, 128, False),
    ]
    for bits, n, expected in cases:
        raw = _signknown_square(n, bits, 700000 + bits + n)
        assert _matrix_max_bits(raw[0] + raw[1], raw[2] + raw[3]) > 0
        assert _whole_signknown_gemm_profitable(*raw) is expected


def test_whole_signknown_gate_rejects_rectangular_even_in_winning_bit_band():
    raw = _signknown_rect(64, 96, 64, 320, 800001)
    assert not _whole_signknown_gemm_profitable(*raw)


def test_whole_signknown_integrated_exact_hull_320_64():
    raw = _signknown_square(64, 320, 900001)
    assert _whole_signknown_gemm_profitable(*raw)
    got = interval_matmul_block_hull_raw(*raw, block=32)
    ref = interval_matmul_signknown_hull_raw(*raw)
    assert got == ref


def test_whole_signknown_integrated_exact_hull_256_96():
    raw = _signknown_square(96, 256, 900002)
    assert _whole_signknown_gemm_profitable(*raw)
    got = interval_matmul_block_hull_raw(*raw, block=32)
    ref = interval_matmul_signknown_hull_raw(*raw)
    assert got == ref
