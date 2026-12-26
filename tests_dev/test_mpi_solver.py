from mpi4py import MPI
from certified_intervals import Matrix, solve_linear_verified

comm = MPI.COMM_WORLD
bits = 160
A = Matrix([
    [10, 2, 0, 1],
    [2, 9, 1, 0],
    [0, 1, 8, 2],
    [1, 0, 2, 7],
], bits=bits)
x_true = [1, 2, 3, 4]
b = A @ x_true
cert = solve_linear_verified(A, b, backend='python', use_mpi=True)
assert cert.status == 'CERTIFIED'
assert cert.gamma < 1
assert cert.backend.verification_backend == 'mpi_exact'
assert cert.backend.mpi_size == comm.Get_size()
for box, x in zip(cert.enclosure, x_true):
    assert box.contains(x)
records = comm.gather((comm.Get_rank(), str(cert.gamma), cert.backend.verification_backend), root=0)
if comm.Get_rank() == 0:
    assert len(records) == comm.Get_size()
    print('MPI_STAGE38_RANKS', comm.Get_size())
    print('MPI_STAGE38_GAMMA', cert.gamma)
    print('MPI_STAGE38_BACKEND', cert.backend.verification_backend)
    print('MPI_STAGE38_LINEAR_CERT=PASS')
