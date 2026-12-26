"""Stage 39 hybrid MPI+GPU proof test. Prepared, not executed."""
from mpi4py import MPI
from certified_intervals import Matrix, solve_linear_verified

comm = MPI.COMM_WORLD
bits = 256
A = Matrix([
    [10,2,0,1],
    [2,9,1,0],
    [0,1,8,2],
    [1,0,2,7],
], bits=bits)
x = [1,2,3,4]
b = A @ x
result = solve_linear_verified(
    A, b,
    backend='gpu',
    proof_backend='gpu_dev',
    use_mpi=True,
)
assert result.status == 'DEV_GPU_PROOF_PENDING'
assert result.backend.verification_backend == 'mpi_gpu_exact_dev'
assert result.backend.mpi_size == comm.Get_size()
assert not result.backend.verification_certified
records = comm.gather((comm.Get_rank(), str(result.gamma), result.status), root=0)
if comm.Get_rank() == 0:
    assert len(records) == comm.Get_size()
    print('STAGE39_MPI_GPU_RANKS', comm.Get_size())
    print('STAGE39_MPI_GPU_DEV_PROOF=PASS')
