"""Run later: mpiexec -n 4 python -m pytest -q tests_dev/test_stage50_mpi_gpu_sparse.py
One visible GPU per rank (or intentional sharing for small tests)."""
import pytest
from certified_intervals import RealIntervalCSR, gpu_interval_csr_matvec_dev, solve_sparse_linear_gpu_dev
from certified_intervals.gpu_exact import exact_gpu_dev_available


def test_mpi_gpu_rows_and_empty_ranks():
    MPI=pytest.importorskip('mpi4py.MPI'); comm=MPI.COMM_WORLD; rank=comm.Get_rank()
    if not all(comm.allgather(exact_gpu_dev_available())): pytest.skip('requires CUDA on every rank')
    A=RealIntervalCSR((0,2,4),(0,1,0,1),(4,-1,-1,4),128) if rank==0 else None
    x=(1,1) if rank==0 else None
    out=gpu_interval_csr_matvec_dev(A,x,comm=comm)
    result=solve_sparse_linear_gpu_dev(A,(3,3) if rank==0 else None,candidate=x,comm=comm)
    if rank==0:
        assert all(y.lo<=3<<128<=y.hi for y in out.enclosure)
        assert result.status=='DEV_GPU_PROOF_PENDING'
        assert not result.verification_certified
    else: assert out is None and result is None
