"""Deferred tests. Do not run until the user authorizes solver certification."""
from fractions import Fraction
import pytest
from certified_intervals import (Interval, RealIntervalCSR, solve_sparse_linear_dev,
    solve_tridiagonal_dev, solve_sparse_nonlinear_dev)


def test_weighted_sparse_exact():
    # Unweighted row dominance fails in row 0; weights (2,1) succeed.
    A=RealIntervalCSR((0,2,4),(0,1,0,1),(2,3,1,4),128)
    r=solve_sparse_linear_dev(A,(8,9),candidate=(1,2),weights=(2,1))
    assert r.status=='DEV_CPU_PROOF_PENDING' and not r.verification_certified
    assert not r.family_invertible and all(a.contains(v) for a,v in zip(r.enclosure,(1,2)))
    assert r.residual_upper==0
    assert solve_sparse_linear_dev(A,(8,9),candidate=(1,2)).enclosure is None


def test_signed_interval_family():
    bits=128
    a=Interval.bounds(3,4,bits)
    A=RealIntervalCSR((0,2,4),(0,1,0,1),(a,-1,1,a),bits)
    r=solve_sparse_linear_dev(A,(1,-2),candidate=(0,-1))
    for d0 in (3,4):
        for d1 in (3,4):
            det=d0*d1+1
            assert r.enclosure[0].contains(Fraction(d1-2,det))
            assert r.enclosure[1].contains(Fraction(-1-2*d0,det))


def test_tridiagonal_and_failed_pivot():
    r=solve_tridiagonal_dev((-1,-1),(4,4,4),(-1,-1),(2,4,10))
    assert all(a.contains(v) for a,v in zip(r.enclosure,(1,2,3)))
    assert not r.verification_certified
    assert solve_tridiagonal_dev((1,),(0,1),(1,),(1,1)).enclosure is None


def test_nonlinear_image_only():
    bits=128
    def f(x): return (x[0]*x[0]-2,x[1]-3)
    def jac(X): return RealIntervalCSR((0,1,2),(0,1),(2*X[0],1),bits)
    X=(Interval.bounds(1,2,bits),Interval.bounds(2,4,bits))
    r=solve_sparse_nonlinear_dev(f,jac,X)
    assert r.enclosure[0].contains(Interval.point(2,bits).sqrt().midpoint)
    assert r.enclosure[1].contains(3)
    assert not r.unique and not r.verification_certified


def test_invalid_sparse():
    with pytest.raises(ValueError): RealIntervalCSR((0,2),(0,0),(1,2))
    with pytest.raises(ValueError): RealIntervalCSR((0,1),(1,),(1,))

@pytest.mark.parametrize('method',['cg','bicgstab','gmres'])
def test_optional_candidates(method):
    pytest.importorskip('scipy')
    A=RealIntervalCSR((0,2,4),(0,1,0,1),(4,-1,-1,4),128)
    r=solve_sparse_linear_dev(A,(2,7),method=method)
    assert all(a.contains(v) for a,v in zip(r.enclosure,(1,2)))
    assert not r.verification_certified
