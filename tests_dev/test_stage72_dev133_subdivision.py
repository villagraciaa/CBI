from fractions import Fraction as F
from dataclasses import replace
from random import Random
from itertools import product
import pytest
from certified_intervals import certify_relu_subdivision_dev as certify, verify_relu_subdivision_dev as verify
from test_stage72_dev131_relu import extrema_1d, evaluate


def test_exact_triangle_and_depth():
    net=[([[1],[1],[1]],[1,0,-1]),([[1,-2,1]],[0])];box=[(-2,2)]
    a=certify(net,box,max_leaves=1);b=certify(net,box,max_leaves=2)
    assert a.bounds==((-1,4),) and a.status=='LIMIT'
    assert b.bounds==b.attained_bounds==((0,1),) and b.status=='TOLERANCE' and b.splits==((1,0),)
    assert verify(net,box,b,max_leaves=2)
    assert certify(net,box,max_depth=0)==a
    assert certify(net,box,tolerance=3).status=='TOLERANCE'
    net=[([[1],[1]],[-1,-1]),([[1,-1]],[0])]
    r=certify(net,box,max_leaves=4)
    assert r.bounds==((0,0),) and r.leaf_count==3
    assert verify(net,box,r,max_leaves=4)


def test_independent_exact_extrema():
    rng=Random(72133);obj=((1,0),(0,1),(1,-1));box=((F(-3,2),F(5,3)),)
    for _ in range(100):
        n=1;net=[]
        for m in [rng.randrange(1,5) for _ in range(rng.randrange(1,4))]+[2]:
            net.append(([[F(rng.randrange(-4,5),rng.randrange(1,4)) for _ in range(n)] for _ in range(m)],[F(rng.randrange(-4,5),3) for _ in range(m)]));n=m
        e=extrema_1d(net,box,obj);prev=None
        for k in (1,4,8):
            r=certify(net,box,obj,max_leaves=k,tolerance=F(1,64))
            for j,((l,u),(a,c),(mn,mx)) in enumerate(zip(r.bounds,r.attained_bounds,e)):
                assert l<=mn<=a<=c<=mx<=u
                if r.status=='TOLERANCE':assert a-l<=F(1,64) and u-c<=F(1,64)
                if prev:assert prev.bounds[j][0]<=l<=u<=prev.bounds[j][1] and a<=prev.attained_bounds[j][0] and c>=prev.attained_bounds[j][1]
            assert verify(net,box,r,obj,max_leaves=k,tolerance=F(1,64));prev=r


def test_multidimensional_samples():
    rng=Random(133);box=((-1,1),(-2,2),(F(1,3),F(1,3)));obj=((1,0),(0,1),(1,-1))
    for _ in range(40):
        n=3;net=[]
        for m in (4,3,2):
            net.append(([[F(rng.randrange(-3,4),2) for _ in range(n)] for _ in range(m)],[F(rng.randrange(-3,4),3) for _ in range(m)]));n=m
        r=certify(net,box,obj,max_leaves=8)
        for x in product((F(-1),F(0),F(1)),(F(-2),F(-1),F(0),F(1),F(2)),(F(1,3),)):
            y=evaluate(net,x)
            for c,(l,u) in zip(obj,r.bounds):assert l<=sum(w*v for w,v in zip(c,y))<=u
        assert verify(net,box,r,obj,max_leaves=8)
        assert all(axis!=2 for _,axis in r.splits)


def test_tampering_and_limits():
    net=[([[1],[1],[1]],[1,0,-1]),([[1,-2,1]],[0])];box=[(-2,2)];r=certify(net,box,max_leaves=2)
    for bad in (replace(r,bounds=((0,0),)),replace(r,attained_bounds=((0,2),)),replace(r,splits=((2,0),)),replace(r,splits=((1,1),)),replace(r,splits=()),replace(r,leaf_count=3),replace(r,status='LIMIT'),replace(r,tolerance=F(1)),replace(r,splits=((True,0),))):
        assert not verify(net,box,bad,max_leaves=2)
    assert not verify(net,box,r,max_leaves=1)
    assert not verify(net,box,r,max_depth=0)
    assert not verify(net,box,r,max_workspace_bytes=1)
    with pytest.raises(ValueError):certify(net,box,max_work=1)
    with pytest.raises(MemoryError):certify(net,box,max_workspace_bytes=1)
    with pytest.raises(ValueError):certify(net,box,max_leaves=513)
    with pytest.raises(TypeError):certify(net,box,tolerance=0.1)
    with pytest.raises(ValueError):certify(net,box,tolerance=-1)
    r=certify(net,[(F(1,3),F(1,3))]);assert r.bounds==r.attained_bounds==((F(2,3),F(2,3)),)
