from mpi4py import MPI
from certified_intervals import Interval, Matrix, solve_nonlinear_verified

comm = MPI.COMM_WORLD
bits = 160
X = (Interval.bounds('0.6','0.8',bits), Interval.bounds('0.6','0.8',bits))

def f(v):
    x,y=v
    return (x*x+y*y-1, x-y)

def j(v):
    x,y=v
    return Matrix([[2*x,2*y],[1,-1]], bits=bits)

cert=solve_nonlinear_verified(f,j,X,backend='python',use_mpi=True,max_iterations=8,max_subdivisions=8)
assert cert.status=='UNIQUE'
assert cert.backend.verification_backend=='mpi_exact'
assert cert.backend.mpi_size==comm.Get_size()
for z in cert.enclosure:
    assert z.contains('0.7071067811865475')
if comm.Get_rank()==0:
    print('MPI_STAGE38_NONLINEAR_RANKS',comm.Get_size())
    print('MPI_STAGE38_NONLINEAR_CERT=PASS')
