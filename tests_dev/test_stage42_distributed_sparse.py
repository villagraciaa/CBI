"""Deferred single-process CPU/GPU and MPI test; run as module via pytest.
MPI: mpiexec -n 4 python -m pytest -q tests_dev/test_stage42_distributed_sparse.py
GPU: CBI_TEST_GPU=1 with per-rank CUDA_VISIBLE_DEVICES or CBI_GPU_DEVICE.
"""
import os
from fractions import Fraction
from certified_intervals import (RealIntervalCSR, RealRectangularIntervalCSR,
    solve_distributed_sparse_dev, solve_sparse_linear_dev, solve_sparse_least_squares_dev,
    factor_sparse_symmetric_dev, solve_sparse_factor_batch_mpi_dev)

def get_comm():
    try:
        from mpi4py import MPI
        return MPI.COMM_WORLD
    except ImportError: return None

def root_assert(comm, check):
    rank=0 if comm is None else comm.Get_rank()
    if rank==0:
        try: check(); error=None
        except Exception as exc: error=repr(exc)
    else: error=None
    if comm is not None: error=comm.bcast(error,root=0)
    assert error is None,error

def test_exact_parity():
    comm=get_comm(); rank=0 if comm is None else comm.Get_rank()
    A=RealIntervalCSR((0,2,4),(0,1,0,1),(4,1,1,4)) if rank==0 else None
    r=solve_distributed_sparse_dev(A,(6,9),comm=comm,candidate=(0,0))
    def check_linear():
        oracle=solve_sparse_linear_dev(A,(6,9),candidate=(0,0))
        assert r.enclosure==oracle.enclosure and r.bound==oracle.bound
    root_assert(comm,check_linear)
    B=RealRectangularIntervalCSR((0,1,2,4),(0,1,0,1),(3,3,1,1),2) if rank==0 else None
    r=solve_distributed_sparse_dev(B,(3,6,3),comm=comm,problem='least_squares',candidate=(0,0))
    def check_ls():
        oracle=solve_sparse_least_squares_dev(B,(3,6,3),candidate=(0,0))
        assert r.enclosure==oracle.enclosure and r.bound==oracle.bound
    root_assert(comm,check_ls)

def test_candidate_and_batch():
    comm=get_comm(); rank=0 if comm is None else comm.Get_rank()
    A=RealIntervalCSR((0,2,4),(0,1,0,1),(4,1,1,4)) if rank==0 else None
    backend='gpu' if os.environ.get('CBI_TEST_GPU')=='1' else 'cpu'
    device=int(os.environ['CBI_GPU_DEVICE']) if 'CBI_GPU_DEVICE' in os.environ else None
    r=solve_distributed_sparse_dev(A,(6,9),comm=comm,candidate_backend=backend,gpu_device=device)
    def check_candidate():
        assert r.enclosure is not None and not r.verification_certified
        for v,t in zip(r.enclosure,(1,2)):
            assert Fraction(v.lo,1<<v.bits)<=t<=Fraction(v.hi,1<<v.bits)
    root_assert(comm,check_candidate)
    F=factor_sparse_symmetric_dev(RealIntervalCSR((0,1,3),(0,0,1),(4,1,4)),max_factor_nnz=3) if rank==0 else None
    results=solve_sparse_factor_batch_mpi_dev(F,[(6,9),(9,6)],comm=comm)
    if rank==0: assert len(results)==2 and all(r.enclosure is not None for r in results)
