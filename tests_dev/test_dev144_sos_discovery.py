from fractions import Fraction as F
from random import Random
import pytest
from certified_intervals import (discover_polynomial_sos_bound_dev as discover,
    verify_polynomial_sos_bound_dev as verify, certify_derivative_polynomial_box_dev as extrema,
    verify_derivative_polynomial_box_dev as check_extrema)

ROSEN=[((0,0),1),((1,0),-2),((2,0),1),((0,2),100),((2,1),-200),((4,0),100)]
DISK=[((0,0),1),((2,0),-1),((0,2),-1)]


def test_rosenbrock_discovery():
    r=discover(ROSEN,2,0)
    assert r.status=='FOUND' and verify(ROSEN,2,0,r.factors)
    p=extrema(ROSEN,[(-2,2),(-1,3)],lower_sos=(0,r.factors),feasible_points=[(1,1)],max_leaves=2,tolerance=0)
    assert p.bounds==(0,2509) and check_extrema(ROSEN,[(-2,2),(-1,3)],p,lower_sos=(0,r.factors))


def test_constrained_discovery():
    p=[((1,0),1)]
    for sense,b in [('lower',-1),('upper',1)]:
        r=discover(p,2,b,sense=sense,constraints=[DISK])
        assert r.status=='FOUND' and verify(p,2,b,r.factors,sense=sense,constraints=[DISK])
    gs=[[((1,),1),((0,),F(-3,4))],[((1,),-1),((0,),F(1,4))]]
    r=discover([],1,1,constraints=gs)
    assert r.status=='FOUND' and verify([],1,1,r.factors,constraints=gs)
    assert not verify([],1,1,r.factors,constraints=gs[:1])


def test_random_quadratic_gram():
    rng=Random(144);ncase=0
    for d in range(1,6):
        zero=(0,)*d;basis=[zero]+[tuple(int(i==j) for i in range(d)) for j in range(d)]
        for _ in range(24):
            p={}
            for k in range(rng.randrange(1,d+3)):
                a=[F(rng.randrange(-4,5),rng.randrange(1,6)) for _ in basis];w=F(rng.randrange(1,5),rng.randrange(1,6))
                for i,e in enumerate(basis):
                    for j,f in enumerate(basis):
                        t=tuple(x+y for x,y in zip(e,f));p[t]=p.get(t,F(0))+w*a[i]*a[j]
            offset=F(rng.randrange(-4,5),3);p[zero]=p.get(zero,F(0))+offset
            p=list(p.items());r=discover(p,d,offset)
            assert r.status=='FOUND' and verify(p,d,offset,r.factors)
            assert not verify(p,d,offset+1,r.factors)
            ncase+=1
    assert ncase==120


def test_sparse_quartics():
    rng=Random(72)
    # Blocks have disjoint supports, no ambiguous coefficient allocation.
    for _ in range(60):
        a,b,c,d=[F(rng.randrange(1,6),rng.randrange(1,4)) for _ in range(4)]
        p=[((4,0),a*a),((2,1),2*a*b),((0,2),b*b),((2,0),c*c),((1,0),2*c*d),((0,0),d*d)]
        r=discover(p,2,0)
        assert r.status=='FOUND' and verify(p,2,0,r.factors)


def test_inconclusive_and_controls():
    # Motzkin is nonnegative but not SOS; no negative certificate is claimed.
    m=[((4,2),1),((2,4),1),((2,2),-3),((0,0),1)]
    r=discover(m,2,0);assert r.status in ('UNKNOWN','LIMIT') and not r.factors
    # A genuine square with a hidden diagonal monomial is recovered.
    p=[((4,),1),((3,),-2),((2,),-1),((1,),2),((0,),1)]
    r=discover(p,1,0);assert r.status=='FOUND' and verify(p,1,0,r.factors)
    assert discover([],1,0).status=='FOUND'
    assert discover(ROSEN,2,0,max_work=1).status=='LIMIT'
    assert discover([((2,),-1)],1,0).status=='UNKNOWN'
    with pytest.raises(MemoryError):discover(ROSEN,2,0,max_workspace_bytes=1024)
    with pytest.raises((ValueError,TypeError)):discover(ROSEN,2,0.0)
    with pytest.raises(ValueError):discover(ROSEN,2,0,sense='invalid')


def test_sparse_square_recovery():
    rng=Random(1444)
    for _ in range(80):
        q={(0,0):F(1)}
        for k in range(5):q[(rng.randrange(5),rng.randrange(5))]=F(rng.randrange(-5,6),rng.randrange(1,4))
        q={e:c for e,c in q.items() if c};p={}
        for e,c in q.items():
            for f,v in q.items():
                a=tuple(x+y for x,y in zip(e,f));p[a]=p.get(a,F(0))+F(3,7)*c*v
        terms=list(p.items());r=discover(terms,2,0)
        assert r.status=='FOUND' and verify(terms,2,0,r.factors)
