from fractions import Fraction as F
from random import Random
from dataclasses import replace
from itertools import product
import pytest
from certified_intervals import certify_relu_network_dev as certify, verify_relu_network_dev as verify


def evaluate(layers,x):
    for i,(W,b) in enumerate(layers):
        x=tuple(sum(w*v for w,v in zip(row,x))+t for row,t in zip(W,b))
        if i+1<len(layers):x=tuple(max(0,v) for v in x)
    return x


def extrema_1d(layers,box,objectives):
    # Independent exact piecewise affine oracle. Split at every interior ReLU root.
    segments=[(box[0][0],box[0][1],((F(1),F(0)),))]
    for i,(W,b) in enumerate(layers):
        nxt=[]
        for l,u,forms in segments:
            p=tuple((sum(w*a for w,(a,c) in zip(row,forms)),sum(w*c for w,(a,c) in zip(row,forms))+t) for row,t in zip(W,b))
            if i+1==len(layers):nxt.append((l,u,p));continue
            cuts=sorted({l,u,*(-c/a for a,c in p if a and l<-c/a<u)})
            if l==u:cuts=[l,u]
            for s,t in zip(cuts,cuts[1:]):
                mid=(s+t)/2
                nxt.append((s,t,tuple((a,c) if a*mid+c>=0 else (F(0),F(0)) for a,c in p)))
        segments=nxt
    values=[tuple(sum(w*(a*x+b) for w,(a,b) in zip(c,p)) for c in objectives) for l,u,p in segments for x in (l,u)]
    return tuple((min(r[i] for r in values),max(r[i] for r in values)) for i in range(len(objectives)))


def test_piecewise_exact_oracle():
    rng=Random(72131)
    for _ in range(180):
        n=1;layers=[]
        for m in [rng.randint(1,5) for _ in range(rng.randint(1,4))]+[2]:
            layers.append(([[F(rng.randint(-4,4),rng.randint(1,4)) for _ in range(n)] for _ in range(m)],[F(rng.randint(-4,4),3) for _ in range(m)]));n=m
        box=((F(-3,2),F(5,3)),);obj=((1,0),(0,1),(1,-1),(-2,3))
        r=certify(layers,box,obj);exact=extrema_1d(layers,box,obj)
        assert all(l<=a<=b<=u for (l,u),(a,b) in zip(r.bounds,exact))
        assert all(l<=a<=b<=u for (l,u),(a,b) in zip(r.interval_bounds,r.bounds))
        assert all(l<=a<=b<=u for (l,u),(a,b) in zip(r.affine_bounds,exact))
        assert verify(layers,box,r,obj)


def test_multidimensional_samples():
    rng=Random(72132)
    for _ in range(80):
        n=3;layers=[]
        for m in (5,4,3):
            layers.append(([[F(rng.randint(-3,3),3) for _ in range(n)] for _ in range(m)],[F(rng.randint(-3,3),2) for _ in range(m)]));n=m
        box=tuple((F(-1),F(1)) for _ in range(3));obj=((1,0,0),(0,1,0),(0,0,1),(1,-1,0),(0,1,-1))
        r=certify(layers,box,obj)
        for x in product((F(-1),F(0),F(1)),repeat=3):
            y=evaluate(layers,x)
            for c,(l,u) in zip(obj,r.bounds):assert l<=sum(a*b for a,b in zip(c,y))<=u
        assert verify(layers,box,r,obj)


def test_margin_and_cancellation():
    layers=[([[1]],[0]),([[1],[1]],[1,0])];box=[(-10,10)];obj=[(1,-1)]
    r=certify(layers,box,obj)
    assert r.interval_bounds==((F(-9),F(11)),) and r.bounds==((F(1),F(1)),)
    assert not verify(layers,box,replace(r,bounds=((F(2),F(2)),)),obj)
    # Stable ReLU cancellation in deeper layer; output is constant.
    layers=[([[1],[1]],[10,10]),([[1,-1]],[2]),([[1]],[0])]
    r=certify(layers,[(-5,5)])
    assert r.bounds==((F(2),F(2)),)
    assert verify(layers,[(-5,5)],r)


def test_degenerate_and_limits():
    layers=[([[1],[-1]],[0,0]),([[1,-1]],[0])]
    for x in (-1,0,1):
        r=certify(layers,[(x,x)]);assert r.bounds==((F(x),F(x)),)
    with pytest.raises(ValueError):certify(layers,[(1,-1)])
    with pytest.raises(TypeError):certify(layers,[(0.,1)])
    with pytest.raises(ValueError):certify(layers,[(-1,1)],max_work=1)
    with pytest.raises(MemoryError):certify(layers,[(-1,1)],max_workspace_bytes=1)
    with pytest.raises(ValueError):certify([([[1<<257]],[0])],[(0,1)])
    with pytest.raises(ValueError):certify([([[1,2]],[0])],[(0,1)])
    with pytest.raises(ValueError):certify([([[F(1,1<<250)]],[0])]*20,[(1,1)])
