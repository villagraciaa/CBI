from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from random import Random
import pytest
from certified_intervals import (certify_constrained_face_dev as solve,
    verify_constrained_face_dev as verify, verify_constrained_convex_kkt_dev as kkt)
from certified_intervals import stage73_constrained_pruning_dev as mod


def test_feasible_face_transport_and_blocked_face(monkeypatch):
    # x motion is safe for the constraint; y movement is not always safe.
    p=[((1,0),1000),((0,2),1)]
    g=([((0,1),1)],);b=[(0,1),(-1,1)]
    r=solve(p,g,b,max_leaves=64,tolerance=0,feasible_points=((0,0),(1,1)))
    assert r.bounds==(0,1001) and r.status=='TOLERANCE' and verify(p,g,b,r)
    assert (0,0,0) in r.events[0] and (0,0,1) in r.events[1]
    # Unconstrained monotonicity would incorrectly move min of x to 0.
    p=[((1,),1)];g=([((1,),1),((0,),-F(1,2))],);b=[(0,1)]
    s=solve(p,g,b,max_leaves=8,tolerance=0,feasible_points=((F(1,2),),))
    assert s.bounds[0]<=F(1,2)<=s.bounds[1] and s.attained==(F(1,2),1) and verify(p,g,b,s)
    assert (0,0,0) not in s.events[0]
    assert not verify(p,g,b,replace(s,events=(((0,0,0),),s.events[1])))
    # Equality blocks both directions unless constant on that coordinate.
    g=([((1,),1),((0,),-F(1,3))],[((1,),-1),((0,),F(1,3))])
    s=solve(p,g,b,max_leaves=8,feasible_points=((F(1,3),),))
    assert verify(p,g,b,s) and s.attained==(F(1,3),)*2
    def fail(*a,**kw):raise AssertionError('search invoked')
    monkeypatch.setattr(mod,'_split',fail);monkeypatch.setattr(mod,'_select_axis',fail);monkeypatch.setattr(mod,'_restrict',fail)
    monkeypatch.setattr(mod,'certify_constrained_face_dev',fail)
    assert verify(p,g,b,s)


def test_random_rectangle_oracles():
    rng=Random(145);n=0
    for _ in range(50):
        a,b=sorted(F(rng.randrange(-4,5),4) for _ in range(2));c,d=sorted(F(rng.randrange(-4,5),4) for _ in range(2))
        A,B,C=(rng.randrange(-3,4) for _ in range(3))
        p=[((1,0),A),((0,1),B),((1,1),C)]
        g=([((1,0),1),((0,0),-a)],[((1,0),-1),((0,0),b)],[((0,1),1),((0,0),-c)],[((0,1),-1),((0,0),d)])
        points=tuple(product((a,b),(c,d)));exact=sorted(A*x+B*y+C*x*y for x,y in points);box=[(-1,1)]*2
        for k in (1,8):
            r=solve(p,g,box,max_leaves=k,tolerance=0,feasible_points=points)
            assert verify(p,g,box,r) and r.attained==(exact[0],exact[-1])
            assert r.bounds[0]<=exact[0]<=exact[-1]<=r.bounds[1];n+=1
    assert n==100


def test_infeasible_unknown_and_limits():
    p=[((1,),1)];box=[(0,1)]
    g=([((1,),1),((0,),-F(3,4))],[((1,),-1),((0,),F(1,4))])
    r=solve(p,g,box,max_leaves=2);assert r.status=='INFEASIBLE' and verify(p,g,box,r)
    assert not verify(p,g,box,replace(r,excluded=((),())))
    g=([((2,),1),((0,),-F(1,2))],[((2,),-1),((0,),F(1,2))])
    r=solve(p,g,box,max_leaves=8);assert r.status=='UNKNOWN_FEASIBILITY' and verify(p,g,box,r)
    assert r.bounds[0]**2<=F(1,2)<=r.bounds[1]**2
    assert not verify(p,g,box,replace(r,bounds=None,status='INFEASIBLE'))
    with pytest.raises(MemoryError):solve(p,g,box,max_workspace_bytes=1)
    with pytest.raises(ValueError):solve(p,g,box,max_work=1)
    with pytest.raises(ValueError):solve(p,g,box,feasible_points=((0,),))


def test_kkt_disk_boundary_and_nonconvex_rejection():
    p=[((1,0),1)];g=([((0,0),1),((2,0),-1),((0,2),-1)],);box=[(-2,2)]*2
    assert kkt(p,g,box,(-1,0),(F(1,2),))
    assert kkt(p,g,box,(1,0),(F(1,2),),sense='upper')
    for point,lam in [((0,0),(F(1,2),)),((-1,0),(-F(1,2),)),((1,0),(F(1,2),)),((-2,0),(F(1,2),)),((-1,0),(0,))]:
        assert not kkt(p,g,box,point,lam)
    # Stationary point is a maximum: must not prove global min.
    assert not kkt([((2,),-1)],(),[(-1,1)],(0,),())
    assert kkt([((2,),-1)],(),[(-1,1)],(0,),(),sense='upper')
    assert kkt([((1,),1)],(),[(0,1)],(0,),())
    assert not kkt([((1,),1)],(),[(0,1)],(1,),())
    assert kkt([((2,),-1)],(),[(1,1)],(1,),())
    assert not kkt(p,g,box,(-1,0),(F(1,2),),max_work=1)
    assert not kkt(p,g,box,(-1,0),(F(1,2),),max_workspace_bytes=1)


def test_kkt_random_exact_quadratic_and_nonlinear():
    rng=Random(146);n=0
    # q = sum of squared affine forms plus active nonnegative constraint.
    for _ in range(80):
        d=rng.randrange(1,4);zero=(0,)*d;e=[tuple(int(i==j) for i in range(d)) for j in range(d)]
        x=tuple(F(rng.randrange(-2,3),4) for _ in range(d));p=[]
        for _ in range(rng.randrange(1,5)):
            a=[rng.randrange(-3,4) for _ in range(d)];c=-sum(u*v for u,v in zip(a,x))
            rows=[(zero,c)]+list(zip(e,a))
            p.extend((tuple(u+v for u,v in zip(i,j)),s*t) for i,s in rows for j,t in rows)
        g=([(e[0],1),(zero,-x[0])],);lam=F(rng.randrange(1,5),2)
        p.extend((ex,lam*c) for ex,c in g[0])
        assert kkt(p,g,[(-1,1)]*d,x,(lam,));n+=1
    assert n==80
    # Variable Hessian (x^4 convex on [0,1], coefficient proof exact).
    assert kkt([((4,),1)],(),[(0,1)],(0,),())
    # Convex but Bernstein PSD test may be incomplete: x^4 on [-1,1]
    # has a negative Bernstein coefficient in x^2; do not assert acceptance.
    # A nonconvex stationary point must be rejected.
    assert kkt([((4,),1),((2,),-1)],([((2,),1)],),[(0,1)],(0,),(0,)) is False

    # Singleton constraint permits convexification of a nonconvex objective.
    assert kkt([((4,),1),((2,),-1)],([((2,),-1)],),[(0,1)],(0,),(1,))
    # PSD matrices need not be diagonally dominant (rank-one dense Hessian).
    assert kkt([((2,0),1),((1,1),6),((0,2),9)],(),[(-1,1)]*2,(0,0),())
