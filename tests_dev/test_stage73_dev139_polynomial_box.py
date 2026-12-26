from fractions import Fraction as F
from itertools import product
from dataclasses import replace
import random
import pytest
from certified_intervals import certify_polynomial_box_dev as solve, verify_polynomial_box_dev as verify
from certified_intervals import stage73_polynomial_box_dev as impl


def test_exact_quadratic_oracles():
    for a,b,c in product(range(-2,3),repeat=3):
        terms=[((2,),a),((1,),b),((0,),c)];box=[(-2,3)]
        points=[F(-2),F(3)]
        if a and -2<=F(-b,2*a)<=3:points.append(F(-b,2*a))
        vals=[a*x*x+b*x+c for x in points];mn,mx=min(vals),max(vals)
        prev=None
        for k in (1,4,16):
            r=solve(terms,box,max_leaves=k,tolerance=F(1,1000))
            assert verify(terms,box,r)
            assert r.bounds[0]<=mn<=r.attained[0]<=r.attained[1]<=mx<=r.bounds[1]
            if prev:assert prev.bounds[0]<=r.bounds[0] and r.bounds[1]<=prev.bounds[1] and r.attained[0]<=prev.attained[0] and r.attained[1]>=prev.attained[1]
            prev=r


def test_random_tensor_direct_vs_split():
    rng=random.Random(139)
    for _ in range(120):
        d=rng.randint(1,3);deg=tuple(rng.randint(1,4) for _ in range(d));shape=tuple(n+1 for n in deg)
        rows={ix:F(rng.randint(-5,5),rng.randint(1,9)) for ix in product(*(range(n) for n in shape))}
        box=tuple((F(-rng.randint(0,4),3),F(rng.randint(1,4),5)) for j in range(d));axis=rng.randrange(d)
        root=impl._controls(rows,box,deg,shape);children=impl._split(root,shape,axis)
        for b,c in zip(impl._boxes(box,axis),children):assert c==impl._controls(rows,b,deg,shape)
        for _ in range(6):
            x=tuple(l+(u-l)*F(rng.randrange(11),10) for l,u in box)
            val=sum(c*prod_ for c,prod_ in [(v,__import__('math').prod(t**e for t,e in zip(x,ex))) for ex,v in rows.items()]);assert min(root.values())<=val<=max(root.values())


def test_multivariate_exact_and_limit():
    # (x-1/2)^2 + (y-1/2)^2 on [0,1]^2, range [0,1/2].
    t=[((2,0),1),((1,0),-1),((0,2),1),((0,1),-1),((0,0),F(1,2))];b=[(0,1),(0,1)]
    r=solve(t,b,max_leaves=4,tolerance=0);assert r.bounds==r.attained==(0,F(1,2));assert r.status=='TOLERANCE';assert verify(t,b,r)
    r0=solve(t,b,max_leaves=1,tolerance=0);assert r0.bounds==(-F(1,2),F(1,2)) and r0.status=='LIMIT'
    assert verify(t,b,r0)
    for t,b,expected in [([],[(0,1)],0),([((2,),3)],[(2,2)],12),([((0,),4),((0,),-1)],[(0,1)],3)]:
        r=solve(t,b,tolerance=0);assert r.bounds==r.attained==(expected,expected) and verify(t,b,r)


def test_checker_tamper_and_independence(monkeypatch):
    t=[((2,),1),((1,),-1),((0,),F(1,4))];b=[(0,1)];r=solve(t,b,max_leaves=2,tolerance=0)
    def die(*args,**kw):raise AssertionError('search invoked')
    monkeypatch.setattr(impl,'_split',die);monkeypatch.setattr(impl,'_axis',die);monkeypatch.setattr(impl,'certify_polynomial_box_dev',die)
    assert verify(t,b,r)
    for bad in [replace(r,bounds=(1,2)),replace(r,attained=(1,2)),replace(r,witnesses=((2,),r.witnesses[1])),replace(r,splits=((9,0),)),replace(r,splits=()),replace(r,status='LIMIT')]:assert not verify(t,b,bad)


def test_guards():
    for kw in ({'max_work':1},{'max_leaves':513},{'tolerance':-1}):
        with pytest.raises(ValueError):solve([((2,),1)],[(0,1)],**kw)
    with pytest.raises(MemoryError):solve([((2,),1)],[(0,1)],max_workspace_bytes=1)
    with pytest.raises(TypeError):solve([((2,),0.1)],[(0,1)])
    with pytest.raises(ValueError):solve([((9,),1)],[(0,1)])
    with pytest.raises(ValueError):solve([((2,),1<<256)],[(0,1)])
