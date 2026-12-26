from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from random import Random
import pytest
from certified_intervals import certify_least_squares_box_dev as solve, verify_least_squares_box_dev as verify
import certified_intervals.stage73_least_squares_dev as ls


def test_affine_exact_and_weighted():
    rng=Random(142)
    for _ in range(120):
        a=[F(rng.randint(-5,5),rng.randint(1,5)) for _ in range(3)]
        b=[F(rng.randint(-5,5),rng.randint(1,5)) for _ in range(3)]
        w=[F(rng.randint(0,5),rng.randint(1,5)) for _ in range(3)]
        l,u=F(-2),F(3)
        A=sum(v*x*x for v,x in zip(w,a));B=sum(v*x*y for v,x,y in zip(w,a,b))
        x=min(u,max(l,-B/A)) if A else l
        v=sum(z*(p*x+q)**2 for z,p,q in zip(w,a,b))
        rs=[ [((1,),p),((0,),q)] for p,q in zip(a,b)]
        r=solve(rs,[(l,u)],weights=w,max_leaves=1,tolerance=0)
        assert r.bounds==(v,v) and r.status=='TOLERANCE' and verify(rs,[(l,u)],r,weights=w)


def test_nonlinear_rosenbrock_and_high_degree():
    rs=[ [((0,0),1),((1,0),-1)], [((0,1),10),((2,0),-10)] ];b=[(-2,2),(-1,3)]
    r=solve(rs,b,max_leaves=1,tolerance=0)
    assert r.bounds==(0,0) and r.witness==(1,1) and verify(rs,b,r)
    # Squared objective would be degree 16 and outside inherited degree-eight gate.
    rs=[[((8,),1),((0,),-1)]];b=[(0,2)]
    r=solve(rs,b,max_leaves=1,tolerance=0)
    assert r.bounds==(0,0) and verify(rs,b,r)
    # Nonzero minimum at irrational points; bounds must contain 1/2.
    rs=[[((2,),1)],[((2,),1),((0,),-1)]];b=[(-1,1)]
    prev=None
    for k in (1,2,8,32,128):
        r=solve(rs,b,max_leaves=k,tolerance=0,proposal_steps=0)
        assert verify(rs,b,r) and r.bounds[0]<=F(1,2)<=r.bounds[1]
        if prev:assert prev[0]<=r.bounds[0]<=r.bounds[1]<=prev[1]
        prev=r.bounds
    assert r.bounds[1]-r.bounds[0]<F(1,1000)


def test_random_multivariate_oracles_and_monotonicity():
    rng=Random(143)
    for _ in range(40):
        rs=[[(e,F(rng.randint(-3,3),rng.randint(1,4))) for e in product(range(3),repeat=2)] for _ in range(2)]
        box=[(-1,1),(0,2)];w=[F(1,3),F(2)]
        def val(x):return sum(wi*sum(c*x[0]**e[0]*x[1]**e[1] for e,c in r)**2 for wi,r in zip(w,rs))
        prev=None
        for k in (1,4,8):
            r=solve(rs,box,weights=w,max_leaves=k,proposal_steps=0,tolerance=0)
            assert verify(rs,box,r,weights=w) and r.bounds[1]==val(r.witness)
            if prev:assert prev[0]<=r.bounds[0]<=r.bounds[1]<=prev[1]
            prev=r.bounds
            for _ in range(10):assert r.bounds[0]<=val((F(rng.randint(-8,8),8),F(rng.randint(0,16),8)))


def test_independent_verification_and_tamper(monkeypatch):
    rs=[[((2,),1)],[((2,),1),((0,),-1)]];b=[(-1,1)]
    r=solve(rs,b,max_leaves=8,proposal_steps=0,tolerance=0)
    def fail(*args,**kwargs):raise AssertionError('search path invoked')
    for name in ('_proposal','_sample','_axis','_split','certify_least_squares_box_dev'):monkeypatch.setattr(ls,name,fail)
    assert verify(rs,b,r)
    assert not verify(rs,b,replace(r,bounds=(r.bounds[0]+1,r.bounds[1])))
    assert not verify(rs,b,replace(r,witness=(F(2),)))
    assert not verify(rs,b,replace(r,anchor=(F(2),)))
    assert not verify(rs,b,replace(r,splits=r.splits+((0,0),)))
    assert not verify(rs,b,replace(r,status='TOLERANCE'))
    assert not verify(rs,b,r,weights=[2,1])


def test_resources_degenerate_singular():
    rs=[[((1,0),1),((0,1),1),((0,0),-1)]];b=[(0,2),(0,2)]
    # Singular normal equations must not be promoted to a proof or crash.
    r=solve(rs,b,max_leaves=8,tolerance=0);assert r.bounds==(0,0) and verify(rs,b,r)
    r=solve(rs,[(1,1),(0,0)],tolerance=0,max_leaves=1);assert r.bounds==(0,0)
    r=solve(rs,b,weights=[0],tolerance=0,max_leaves=1);assert r.bounds==(0,0) and verify(rs,b,r,weights=[0])
    with pytest.raises(ValueError):solve(rs,b,weights=[-1])
    with pytest.raises(ValueError):solve(rs,b,max_work=1)
    with pytest.raises(MemoryError):solve(rs,b,max_workspace_bytes=1)
    with pytest.raises(ValueError):solve(rs,b,feasible_points=[(3,0)])
    with pytest.raises(TypeError):solve([[((1,),1.)]],[(0,1)])
    assert not verify(rs,b,r,max_work=1)


def test_multivariate_affine_normal_equations():
    rng=Random(144);accepted=0
    while accepted<40:
        a=[rng.randint(-4,4) for _ in range(3)];b=[rng.randint(-4,4) for _ in range(3)]
        e=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
        if not any(e):continue
        x=(F(rng.randint(-4,4),3),F(rng.randint(-4,4),3));box=[(-2,2),(-2,2)]
        rs=[[((1,0),u),((0,1),v),((0,0),z-u*x[0]-v*x[1])] for u,v,z in zip(a,b,e)]
        expected=sum(z*z for z in e)
        r=solve(rs,box,max_leaves=1,tolerance=0)
        assert r.bounds==(expected,expected) and r.witness==x and verify(rs,box,r)
        accepted+=1
