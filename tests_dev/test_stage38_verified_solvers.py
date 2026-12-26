from fractions import Fraction

from certified_intervals import (
    Interval, Matrix, detect_solver_capabilities,
    recommended_precision_bits, solve_linear_verified, solve_nonlinear_verified,
)


def test_precision_policy():
    assert recommended_precision_bits(60, 1, 8) >= 226
    assert recommended_precision_bits(60, 1, 8) <= 256


def test_linear_exact_2x2():
    bits = 160
    A = Matrix([[3, 1], [1, 2]], bits=bits)
    b = [9, 8]
    cert = solve_linear_verified(A, b, backend='cpu', use_mpi=False)
    assert cert.status == 'CERTIFIED'
    assert cert.family_invertible
    assert cert.gamma < 1
    assert cert.enclosure[0].contains(2)
    assert cert.enclosure[1].contains(3)
    assert cert.proof_method == 'preconditioned_neumann_residual'


def test_linear_interval_family():
    bits = 160
    q = Fraction(1, 10_000)
    A = Matrix([
        [Interval.bounds(3-q, 3+q, bits), Interval.bounds(1-q, 1+q, bits)],
        [Interval.bounds(1-q, 1+q, bits), Interval.bounds(2-q, 2+q, bits)],
    ], bits=bits)
    b = [Interval.bounds(9-q, 9+q, bits), Interval.bounds(8-q, 8+q, bits)]
    cert = solve_linear_verified(A, b, backend='cpu', use_mpi=False)
    assert cert.status == 'CERTIFIED'
    assert cert.gamma < 1
    assert cert.enclosure[0].contains(2)
    assert cert.enclosure[1].contains(3)


def test_nonlinear_krawczyk_unique():
    bits = 160
    X = (Interval.bounds('0.6', '0.8', bits), Interval.bounds('0.6', '0.8', bits))

    def f(v):
        x, y = v
        return (x*x + y*y - 1, x-y)

    def j(v):
        x, y = v
        return Matrix([[2*x, 2*y], [1, -1]], bits=bits)

    cert = solve_nonlinear_verified(f, j, X, backend='cpu', use_mpi=False,
                                    max_iterations=8, max_subdivisions=8)
    assert cert.status == 'UNIQUE'
    assert cert.unique
    # sqrt(1/2) is approximately 0.70710678, only used as a containment probe.
    for z in cert.enclosure:
        assert z.contains('0.7071067811865475')



def test_gpu_request_fails_closed_without_gpu():
    caps = detect_solver_capabilities()
    if caps.gpu_available:
        return
    bits = 96
    A = Matrix([[2, 0], [0, 3]], bits=bits)
    try:
        solve_linear_verified(A, [2, 3], backend='gpu', use_mpi=False)
    except RuntimeError as exc:
        assert 'GPU backend requested' in str(exc)
    else:
        raise AssertionError('explicit unavailable GPU request must fail closed')


def test_backend_capability_shape():
    caps = detect_solver_capabilities()
    assert caps.mpi_size >= 1
    assert caps.mpi_rank >= 0
    assert isinstance(caps.numpy_available, bool)
    assert isinstance(caps.gpu_available, bool)


if __name__ == '__main__':
    tests = [
        test_precision_policy,
        test_linear_exact_2x2,
        test_linear_interval_family,
        test_nonlinear_krawczyk_unique,
        test_gpu_request_fails_closed_without_gpu,
        test_backend_capability_shape,
    ]
    for t in tests:
        t()
        print('PASS', t.__name__)
    print('STAGE38_SOLVER_TESTS=6/6 PASS')
