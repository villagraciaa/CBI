from dataclasses import replace
from fractions import Fraction as F
from random import Random
from itertools import product
import pytest
from certified_intervals.stage73_constrained_box_dev import (
    certify_constrained_polynomial_box_dev as solve,
    verify_constrained_polynomial_box_dev as verify,
)
from certified_intervals import stage73_constrained_box_dev as mod


def test_linear_closed_intervals():
    # Feasible [a,b], including singleton boundaries. Exact dyadic endpoints.
    n=0
    for a in range(-4,5):
        for b in range(a,5):
            lo,hi=F(a,4),F(b,4)
            for c in (-2,0,3):
                t=[((1,),c),((0,),1)]
                g=([((1,),1),((0,),-lo)],[((1,),-1),((0,),hi)])
                r=solve(t,g,[(-1,1)],max_leaves=64,tolerance=F(1,16),feasible_points=((lo,),(hi,)))
                assert verify(t,g,[(-1,1)],r)
                exact=sorted((1+c*lo,1+c*hi))
                assert r.attained==tuple(exact)
                assert r.bounds[0]<=exact[0]<=exact[1]<=r.bounds[1]
                n+=1
    assert n==135


def test_infeasibility_and_unknown():
    t=[((1,),1)];b=[(0,1)]
    # Individually feasible constraints, jointly inconsistent.
    g=([((1,),1),((0,),-F(3,4))],[((1,),-1),((0,),F(1,4))])
    r=solve(t,g,b,max_leaves=2)
    assert r.status=='INFEASIBLE' and r.bounds is None and len(r.excluded)==2
    assert verify(t,g,b,r)
    assert not verify(t,g,b,replace(r,excluded=()))
    # Irrational singleton; rational samples never witness feasibility.
    g=([((2,),1),((0,),-F(1,2))],[((2,),-1),((0,),F(1,2))])
    r=solve(t,g,b,max_leaves=16)
    assert r.status=='UNKNOWN_FEASIBILITY' and r.attained is None
    assert r.bounds[0]**2<=F(1,2)<=r.bounds[1]**2
    assert verify(t,g,b,r)
    assert not verify(t,g,b,replace(r,status='INFEASIBLE',bounds=None))
    # Exact equality feasible at a nondyadic rational point.
    g=([((1,),1),((0,),-F(1,3))],[((1,),-1),((0,),F(1,3))])
    r=solve(t,g,b,max_leaves=8,feasible_points=((F(1,3),),))
    assert r.attained==(F(1,3),)*2 and verify(t,g,b,r)
    with pytest.raises(ValueError):solve(t,g,b,feasible_points=((0,),))


def test_random_rectangle_oracles():
    rng=Random(140); checks=0
    for _ in range(70):
        a,b=sorted(F(rng.randrange(-4,5),4) for _ in range(2));c,d=sorted(F(rng.randrange(-4,5),4) for _ in range(2))
        p,q,r=(rng.randrange(-3,4) for _ in range(3))
        t=[((1,0),p),((0,1),q),((1,1),r)]
        g=([((1,0),1),((0,0),-a)],[((1,0),-1),((0,0),b)],[((0,1),1),((0,0),-c)],[((0,1),-1),((0,0),d)])
        box=[(-1,1),(-1,1)];points=tuple(product((a,b),(c,d)))
        exact=sorted(p*x+q*y+r*x*y for x,y in points)
        old=None
        for k in (1,8,32):
            s=solve(t,g,box,max_leaves=k,tolerance=0,feasible_points=points)
            assert verify(t,g,box,s)
            assert s.attained==(exact[0],exact[-1])
            assert s.bounds[0]<=exact[0]<=exact[-1]<=s.bounds[1]
            if old:assert old[0]<=s.bounds[0]<=s.bounds[1]<=old[1]
            old=s.bounds;checks+=1
    assert checks==210


def test_disk_and_degenerate_and_tamper(monkeypatch):
    t=[((1,0),1)];g=([((0,0),1),((2,0),-1),((0,2),-1)],);b=[(-2,2),(-2,2)]
    points=((-1,0),(1,0));old=None
    for k in (1,8,32,128):
        s=solve(t,g,b,max_leaves=k,tolerance=0,feasible_points=points)
        assert verify(t,g,b,s)
        assert s.bounds[0]<=-1<=1<=s.bounds[1] and s.attained==(-1,1)
        if old:assert old[0]<=s.bounds[0]<=s.bounds[1]<=old[1]
        old=s.bounds
    assert not verify(t,g,b,replace(s,witnesses=((2,0),(1,0))))
    assert not verify(t,g,b,replace(s,bounds=(F(0),F(0))))
    with pytest.raises(MemoryError):solve(t,g,b,max_workspace_bytes=1)
    with pytest.raises(ValueError):solve(t,g,b,max_work=1)
    r=solve([((1,),1)],(),[(2,2)],tolerance=0)
    assert r.bounds==(2,2) and r.status=='TOLERANCE'
    assert verify([((1,),1)],(),[(2,2)],r)
    # Prove checker does not call generator or de Casteljau.
    def fail(*a,**kw):raise AssertionError('search called')
    monkeypatch.setattr(mod,'certify_constrained_polynomial_box_dev',fail)
    monkeypatch.setattr(mod,'_split',fail)
    monkeypatch.setattr(mod,'_select_axis',fail)
    assert verify(t,g,b,s)
