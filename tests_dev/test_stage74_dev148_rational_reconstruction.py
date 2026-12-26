from fractions import Fraction as F
from dataclasses import replace
from itertools import combinations_with_replacement
import random
import pytest
import certified_intervals as c
import certified_intervals.stage74_rational_reconstruction_dev as m


def test_exhaustive_bounded_fraction_oracle():
    grid=[F(i,12) for i in range(-24,25)]
    count=0
    for n in range(1,9):
        values={F(p,q) for q in range(1,n+1) for p in range(-2*q,2*q+1)}
        for lo,hi in combinations_with_replacement(grid,2):
            matches=sorted(v for v in values if lo<=v<=hi)
            r=c.reconstruct_rational_dev(lo,hi,denominator_limit=n)
            assert r.status==('NONE' if not matches else 'UNIQUE' if len(matches)==1 else 'AMBIGUOUS')
            if len(matches)==1:
                assert r.value==matches[0] and c.verify_rational_reconstruction_dev(lo,hi,r,denominator_limit=n)
            else:assert r.value is None
            count+=1
    assert count==9800


def test_large_denominators_and_closed_boundary():
    rng=random.Random(148);count=0
    for bits in [16,32,64,128,192,256]:
        n=(1<<bits)-1
        for _ in range(40):
            x=F(rng.randrange(-n,n+1),rng.randrange(1,n+1))
            e=F(1,4*n*n)
            # <=512-bit endpoints; for the biggest cases exact singleton suffices.
            lo,hi=(x-e,x+e) if bits<=128 else (x,x)
            r=c.reconstruct_rational_dev(lo,hi,denominator_limit=n)
            assert r.status=='UNIQUE' and r.value==x
            assert c.verify_rational_reconstruction_dev(lo,hi,r,denominator_limit=n)
            assert c.reconstruct_rational_dev(r.left,x,denominator_limit=n).status=='AMBIGUOUS'
            assert c.reconstruct_rational_dev(x,r.right,denominator_limit=n).status=='AMBIGUOUS'
            count+=1
    assert count==240
    r=c.reconstruct_rational_dev(-2,-2,denominator_limit=1)
    assert (r.left,r.value,r.right)==(-3,-2,-1)
    assert c.reconstruct_rational_dev(F(1,3),F(1,3),denominator_limit=2).status=='NONE'


def test_checker_without_search_and_tamper(monkeypatch):
    r=c.reconstruct_rational_dev(F(333,1000),F(334,1000),denominator_limit=30)
    assert r.value==F(1,3)
    monkeypatch.setattr(m,'_neighbors',lambda *a:pytest.fail('search invoked'))
    monkeypatch.setattr(m,'reconstruct_rational_dev',lambda *a,**k:pytest.fail('search invoked'))
    assert c.verify_rational_reconstruction_dev(F(333,1000),F(334,1000),r,denominator_limit=30)
    for bad in [replace(r,left=r.left-F(1,30)),replace(r,value=F(1,4)),replace(r,right=r.value),replace(r,status='NONE')]:
        assert not c.verify_rational_reconstruction_dev(F(333,1000),F(334,1000),bad,denominator_limit=30)
    assert not c.verify_rational_reconstruction_dev(r.left,F(334,1000),r,denominator_limit=30)


def intervals(rel,n=1000):
    eps=F(1,4*n*n)
    return [(ex,F(x)-eps,F(x)+eps) for ex,x in rel]


def test_exact_symbolic_gate_random_parabolas_and_reciprocals(monkeypatch):
    rng=random.Random(14801); n=1000
    for _ in range(100):
        a,b=F(rng.randint(1,20),rng.randint(1,8)),F(rng.randint(-20,20),rng.randint(1,8))
        # X=t, Y=a*t^2+b
        maps=[ [((1,),1)], [((2,),a),((0,),b)] ]
        rel=[((2,0),a),((0,1),-1),((0,0),b)]
        rows=intervals(rel,n)
        r=c.reconstruct_relation_dev(maps,1,rows,denominator_limit=n)
        assert r.status=='FOUND' and dict(r.relation)=={e:v for e,v in rel if v}
        assert c.verify_reconstructed_relation_dev(maps,1,rows,r,denominator_limit=n)
        bad=intervals(rel[:-1]+[((0,0),b+1)],n)
        assert c.reconstruct_relation_dev(maps,1,bad,denominator_limit=n).status=='UNKNOWN'
    for _ in range(80):
        a,b=F(rng.randint(1,20),rng.randint(1,8)),F(rng.randint(1,20),rng.randint(1,8))
        maps=[([((1,),a)],[((0,),1)]),([((0,),b)],[((1,),1)])]
        rows=intervals([((1,1),1),((0,0),-a*b)],n)
        r=c.reconstruct_relation_dev(maps,1,rows,denominator_limit=n,rational=True)
        assert r.status=='FOUND' and c.verify_reconstructed_relation_dev(maps,1,rows,r,denominator_limit=n,rational=True)
        assert not c.verify_reconstructed_relation_dev(maps,1,rows,replace(r,relation=(((1,1),2),)),denominator_limit=n,rational=True)
    monkeypatch.setattr(m,'reconstruct_rational_dev',lambda *a,**k:pytest.fail('search invoked'))
    assert c.verify_reconstructed_relation_dev(maps,1,rows,r,denominator_limit=n,rational=True)


def test_reject_false_candidates_invalid_inputs_and_budget():
    maps=[[((1,),1)],[((2,),1)]]
    rows=intervals([((2,0),1),((0,1),-1)])
    r=c.reconstruct_relation_dev(maps,1,rows,denominator_limit=1000)
    assert r.status=='FOUND'
    assert not c.verify_reconstructed_relation_dev(maps,1,rows,r,denominator_limit=1000,max_workspace_bytes=1)
    assert c.reconstruct_relation_dev(maps,1,rows,max_workspace_bytes=1).status=='LIMIT'
    assert c.reconstruct_relation_dev(maps,1,rows,max_work=1).status=='LIMIT'
    assert not c.verify_reconstructed_relation_dev(maps,1,rows,replace(r,witnesses=r.witnesses[:-1]),denominator_limit=1000)
    assert c.reconstruct_relation_dev(maps,1,[((2,0),0,1)],denominator_limit=1000).status=='UNKNOWN'
    assert c.reconstruct_relation_dev(maps,1,[((2,0),0,0)],denominator_limit=1000).status=='UNKNOWN'
    assert c.reconstruct_relation_dev(maps,1,intervals([((2,0),1),((0,1),-2)]),denominator_limit=1000).status=='UNKNOWN'
    assert c.reconstruct_relation_dev([([((1,),1)],[])],1,[((1,),1,1)],rational=True).status=='UNKNOWN'
    with pytest.raises(ValueError):c.reconstruct_relation_dev(maps,1,rows+rows)
    with pytest.raises(ValueError):c.reconstruct_rational_dev(2,1)
    with pytest.raises(TypeError):c.reconstruct_rational_dev(.1,.2)
    with pytest.raises(ValueError):c.reconstruct_rational_dev(0,1,denominator_limit=0)
    with pytest.raises(ValueError):c.reconstruct_rational_dev(0,1<<513)
