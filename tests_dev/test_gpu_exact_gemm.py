"""Stage 39 exact-GPU interval GEMM certification tests.

Prepared only. Do not claim PASS until executed on real CUDA hardware.
"""
from fractions import Fraction

from certified_intervals import Interval, Matrix
from certified_intervals.gpu_exact import gpu_interval_gemm_256


def assert_contains_matrix(outer, inner):
    assert outer.shape == inner.shape
    for i in range(inner.nrows):
        for j in range(inner.ncols):
            assert outer[i, j].contains_interval(inner[i, j])


def test_point_integer_exactness():
    bits = 256
    A = Matrix([[3, -2, 1], [5, 4, -1]], bits=bits)
    B = Matrix([[2, 7], [-3, 1], [4, -5]], bits=bits)
    cpu = A @ B
    gpu = gpu_interval_gemm_256(A, B)
    assert gpu.shape == cpu.shape
    for i in range(cpu.nrows):
        for j in range(cpu.ncols):
            assert gpu[i, j].lo == cpu[i, j].lo
            assert gpu[i, j].hi == cpu[i, j].hi


def test_interval_containment_dynamic_scaling():
    bits = 256
    e = Fraction(1, 10**30)
    A = Matrix([
        [Interval.bounds(Fraction(10**6)-e, Fraction(10**6)+e, bits), Interval.bounds('-0.25','0.5',bits)],
        [Interval.bounds('-3.5','-3.25',bits), Interval.bounds(Fraction(10**4)-e, Fraction(10**4)+e, bits)],
    ], bits=bits)
    B = Matrix([
        [Interval.bounds('1.0','1.000000000000000000000000000001',bits)],
        [Interval.bounds('-2.0','-1.999999999999999999999999999999',bits)],
    ], bits=bits)
    cpu = A @ B
    gpu = gpu_interval_gemm_256(A, B)
    assert_contains_matrix(gpu, cpu)


def test_row_slice_matches_full_enclosure():
    bits = 192
    A = Matrix([[7,1,0],[1,8,2],[0,2,9],[1,0,1]], bits=bits)
    B = Matrix([[1,2],[3,4],[5,6]], bits=bits)
    full = gpu_interval_gemm_256(A, B)
    part = gpu_interval_gemm_256(A, B, row_start=1, row_end=3)
    for i in range(2):
        for j in range(B.ncols):
            assert part[i,j].lo == full[i+1,j].lo
            assert part[i,j].hi == full[i+1,j].hi


def test_precision_above_256_fails_closed():
    A = Matrix([[1]], bits=320)
    B = Matrix([[2]], bits=320)
    try:
        gpu_interval_gemm_256(A, B)
    except ValueError as exc:
        assert '256' in str(exc)
    else:
        raise AssertionError('precision >256 must fail closed in Stage 39')


if __name__ == '__main__':
    tests = [
        test_point_integer_exactness,
        test_interval_containment_dynamic_scaling,
        test_row_slice_matches_full_enclosure,
        test_precision_above_256_fails_closed,
    ]
    for test in tests:
        test()
        print('PASS', test.__name__)
    print('STAGE39_GPU_EXACT_GEMM=4/4 PASS')
