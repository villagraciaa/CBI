"""Stage 39 development exact-GPU solver proof tests. Prepared, not executed."""
from certified_intervals import Interval, Matrix, solve_linear_verified, solve_nonlinear_verified


def test_linear_gpu_dev_matches_cpu_certificate_containment():
    bits = 256
    A = Matrix([[10,2,0,1],[2,9,1,0],[0,1,8,2],[1,0,2,7]], bits=bits)
    x = [1,2,3,4]
    b = A @ x
    cpu = solve_linear_verified(A, b, backend='cpu', proof_backend='cpu', use_mpi=False)
    gpu = solve_linear_verified(A, b, backend='gpu', proof_backend='gpu_dev', use_mpi=False)
    assert cpu.status == 'CERTIFIED'
    assert gpu.status == 'DEV_GPU_PROOF_PENDING'
    assert not gpu.backend.verification_certified
    assert gpu.backend.verification_backend == 'gpu_exact_dev'
    for cg, cc in zip(gpu.enclosure, cpu.enclosure):
        assert cg.contains_interval(cc) or cc.contains_interval(cg)
        assert cg.contains(1) or cg.contains(2) or cg.contains(3) or cg.contains(4)


def test_nonlinear_gpu_dev_is_never_reported_certified():
    bits = 256
    X = (Interval.bounds('0.6','0.8',bits), Interval.bounds('0.6','0.8',bits))
    def f(v):
        x,y=v
        return (x*x+y*y-1, x-y)
    def j(v):
        x,y=v
        return Matrix([[2*x,2*y],[1,-1]], bits=bits)
    dev = solve_nonlinear_verified(
        f, j, X, backend='gpu', proof_backend='gpu_dev', use_mpi=False,
        max_iterations=4, max_subdivisions=0,
    )
    assert dev.status == 'DEV_GPU_PROOF_PENDING'
    assert not dev.unique
    assert not dev.backend.verification_certified
    assert dev.backend.verification_backend == 'gpu_exact_dev'


if __name__ == '__main__':
    test_linear_gpu_dev_matches_cpu_certificate_containment()
    print('PASS linear gpu development proof')
    test_nonlinear_gpu_dev_is_never_reported_certified()
    print('PASS nonlinear gpu development proof')
    print('STAGE39_GPU_SOLVER_PROOF=2/2 PASS')
