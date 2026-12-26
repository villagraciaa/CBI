"""Deferred runtime certification fixtures. Do not run until authorized."""
from fractions import Fraction as F
from certified_intervals import (Interval, NewtonInterpolationDEV, PiecewiseSplineDEV,
    ChebyshevApproximationDEV, RationalApproximationDEV)


def test_exact_and_interval():
    x=[F(0),F(1,3),F(1),F(2)]
    f=lambda t:t**3-2*t+1
    p=NewtonInterpolationDEV(x,[f(t) for t in x])
    for t in [F(0),F(1,3),F(1,2),F(3,2),F(2)]:
        r=p.evaluate(t,derivative_bound=0)
        assert r.enclosure.contains(f(t)) and r.function_enclosure.contains(f(t))
        assert r.approximation_error_upper==0 and not r.verification_certified
    q=NewtonInterpolationDEV([0,1],[0,1]);r=q.evaluate(F(1,2),derivative_bound=2)
    assert r.function_enclosure.contains(F(1,4))
    uncertain=NewtonInterpolationDEV([0,1],[Interval.bounds(-1,1),2]);assert uncertain.evaluate(F(1,2)).enclosure.contains(F(3,2))
    for method in ('linear','hermite','natural'):
        kw={'slopes':[2]*4} if method=='hermite' else {}
        p=PiecewiseSplineDEV(x,[2*t+1 for t in x],method=method,**kw)
        for t in (F(1,4),F(1),F(7,4)):
            assert p.evaluate(t).enclosure.contains(2*t+1)
        r=p.evaluate(Interval.bounds(F(1,4),F(7,4)))
        assert r.enclosure.contains(F(3,2)) and r.enclosure.contains(F(9,2))
    h=PiecewiseSplineDEV([0,1],[0,1],method='hermite',slopes=[0,4])
    r=h.evaluate(F(1,2),derivative_bound=24);assert r.function_enclosure.contains(F(1,16)) and r.approximation_error_upper==F(1,16)
    natural=PiecewiseSplineDEV([0,1,2],[0,1,0],method='natural');assert natural.evaluate(F(1,2)).enclosure.contains(F(11,16))
    c=ChebyshevApproximationDEV([1,2,3]);assert c.evaluate(F(1,2),tail_bound=0).enclosure.contains(F(1,2))
    p=RationalApproximationDEV([1],[1,1]);assert p.evaluate(F(1,2),residual_bound=0).function_enclosure.contains(F(2,3))
    try:p.evaluate(Interval.bounds(-2,0))
    except ArithmeticError:pass
    else:raise AssertionError('pole not rejected')
    for nodes in ([0,0],[1,0]):
        try:NewtonInterpolationDEV(nodes,[1,2])
        except ValueError:pass
        else:raise AssertionError('invalid nodes accepted')


def test_candidates(backend='cpu'):
    import numpy as np
    x=[-2,-1,0,1,2]; p=NewtonInterpolationDEV(x,[t**3-t for t in x])
    z=np.linspace(-2,2,101)
    for method in ('barycentric','newton'):
        v=p.candidates(z,backend=backend,method=method)
        if backend=='gpu':
            import cupy as cp
            v=cp.asnumpy(v)
        np.testing.assert_allclose(v,z**3-z,rtol=1e-11,atol=1e-11)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--gpu',action='store_true');args=parser.parse_args()
    test_exact_and_interval();test_candidates('gpu' if args.gpu else 'cpu')
