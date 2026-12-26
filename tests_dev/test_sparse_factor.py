"""Deferred CPU runtime tests, not run at Stage 42."""
from fractions import Fraction
from certified_intervals import (Interval, RealIntervalCSR, analyze_sparse_symmetric_dev,
    factor_sparse_symmetric_dev, solve_sparse_factor_dev, solve_sparse_factor_batch_mpi_dev)

def contains(result, expected):
    assert not result.verification_certified and not result.unique
    assert result.enclosure is not None
    for v,t in zip(result.enclosure,expected):
        assert Fraction(v.lo,1<<v.bits)<=t<=Fraction(v.hi,1<<v.bits)

def test_factor_reuse():
    A=RealIntervalCSR((0,1,3,5),(0,0,1,1,2),(4,1,4,1,4))
    for method in ('ldlt','cholesky'):
        plan=analyze_sparse_symmetric_dev(A,max_factor_nnz=5,order=(2,1,0))
        f=factor_sparse_symmetric_dev(A,max_factor_nnz=5,plan=plan,method=method)
        assert f is not None and not f.verification_certified
        contains(solve_sparse_factor_dev(f,(6,12,14)),(1,2,3))
        contains(solve_sparse_factor_batch_mpi_dev(f,[(6,12,14)])[0],(1,2,3))
    assert analyze_sparse_symmetric_dev(A,max_factor_nnz=4) is None

def test_indefinite_zero_pivot():
    A=RealIntervalCSR((0,1,3),(0,0,1),(-2,1,2))
    assert factor_sparse_symmetric_dev(A,max_factor_nnz=3) is None
    f=factor_sparse_symmetric_dev(A,max_factor_nnz=3,require_positive=False)
    contains(solve_sparse_factor_dev(f,(0,5)),(1,2))
    B=RealIntervalCSR((0,1),(0,),(Interval.bounds(-1,1,128),))
    assert factor_sparse_symmetric_dev(B,max_factor_nnz=1,require_positive=False) is None

def test_fill_cap_and_interval():
    # Star, natural central elimination adds clique edges.
    A=RealIntervalCSR((0,1,3,5,7),(0,0,1,0,2,0,3),(5,1,5,1,5,1,5))
    assert analyze_sparse_symmetric_dev(A,max_factor_nnz=7) is None
    assert analyze_sparse_symmetric_dev(A,max_factor_nnz=7,order=(1,2,3,0)).factor_nnz==7
    B=RealIntervalCSR((0,1,3),(0,0,1),(Interval.bounds(3,4,128),1,4))
    f=factor_sparse_symmetric_dev(B,max_factor_nnz=3)
    contains(solve_sparse_factor_dev(f,(5,5)),(1,1))
