"""Deferred runtime tests; not executed in Stage 41."""
from fractions import Fraction as Q
import pytest
from certified_intervals import (Interval, RealIntervalCSR, RealRectangularIntervalCSR,
    solve_minres_dev, solve_sparse_least_squares_dev, solve_banded_linear_dev)


def contains(iv,x):
    return Q(iv.lo,1<<iv.bits)<=x<=Q(iv.hi,1<<iv.bits)


def pending(result,solution):
    assert result.status=='DEV_CPU_PROOF_PENDING'
    assert not result.verification_certified and not result.family_invertible and not result.unique
    assert all(contains(a,x) for a,x in zip(result.enclosure,solution))


def test_minres_indefinite():
    A=RealIntervalCSR((0,2,4),(0,1,0,1),(4,1,1,-3),128)
    pending(solve_minres_dev(A,(6,-5),candidate=(1,2)),(1,2))
    pytest.importorskip('scipy')
    pending(solve_minres_dev(A,(6,-5)),(1,2))


def test_least_squares_inconsistent():
    A=RealRectangularIntervalCSR((0,1,2,4),(0,1,0,1),(3,4,1,1),2,128)
    # G=[[10,1],[1,17]], A^T b=[8,14]
    expected=(Q(122,169),Q(132,169))
    pending(solve_sparse_least_squares_dev(A,(2,3,2),candidate=(0,0)),expected)
    pytest.importorskip('scipy')
    for method in ('lsqr','lsmr'):
        pending(solve_sparse_least_squares_dev(A,(2,3,2),method=method),expected)


def test_least_squares_interval_corners():
    A=RealRectangularIntervalCSR((0,1,2,3),(0,1,0),(Interval.bounds(2,3,128),4,1),2,128)
    result=solve_sparse_least_squares_dev(A,(1,8,3),candidate=(1,2))
    for a in (2,3):
        pending(result,(Q(a+3,a*a+1),2))


def test_rank_failure():
    A=RealRectangularIntervalCSR((0,2,4),(0,1,0,1),(1,1,2,2),2,128)
    r=solve_sparse_least_squares_dev(A,(1,2),method='zero')
    assert r.enclosure is None and r.status=='DEV_PROOF_INCONCLUSIVE'
    A=RealRectangularIntervalCSR((0,2),(0,1),(1,1),2,128)
    assert solve_sparse_least_squares_dev(A,(1,),method='zero').enclosure is None


def test_asymmetric_banded():
    # 5x5, l=2,u=1, solution (1,2,3,4,5)
    rows=((5,1),(2,5,1),(1,2,5,1),(1,2,5,1),(1,2,5))
    pending(solve_banded_linear_dev(rows,(7,15,24,33,36),lower_bandwidth=2,upper_bandwidth=1),(1,2,3,4,5))


def test_zero_pivot_and_shape():
    r=solve_banded_linear_dev(((0,1),(1,1)),(1,2),lower_bandwidth=1,upper_bandwidth=1)
    assert r.enclosure is None and r.status=='DEV_PROOF_INCONCLUSIVE'
    with pytest.raises(ValueError):
        RealRectangularIntervalCSR((0,2),(0,0),(1,2),2)
    with pytest.raises(ValueError):
        solve_banded_linear_dev(((1,), (2,)),(1,2),lower_bandwidth=1,upper_bandwidth=0)
