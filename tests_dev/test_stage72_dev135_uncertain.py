from fractions import Fraction as F
from itertools import product
from dataclasses import replace
import random
import pytest
from certified_intervals.stage72_uncertain_dev import (certify_uncertain_relu_dev as cert,verify_uncertain_relu_dev as verify)


def endpoints(x):return x if isinstance(x,tuple) else (x,x)
def evalnet(layers,x,obj):
    for i,(W,b) in enumerate(layers):
        x=tuple(sum((v*t for v,t in zip(row,x)),k) for row,k in zip(W,b))
        if i<len(layers)-1:x=tuple(max(0,t) for t in x)
    return tuple(sum(a*b for a,b in zip(c,x)) for c in obj)
def midpoint(layers):
    def mid(x):return sum(endpoints(x),F(0))/2
    return [(tuple(tuple(mid(v) for v in row) for row in W),tuple(mid(v) for v in b)) for W,b in layers]

def test_exact_single_layer_corners():
    rng=random.Random(135)
    for _ in range(100):
        p=[tuple(sorted((F(rng.randrange(-6,7),3),F(rng.randrange(-6,7),3)))) for i in range(6)]
        net=[([p[:2],p[2:4]],p[4:])];box=[(-2,1),(-1,3)];obj=[(1,-1),(2,1)]
        result=cert(net,box,obj);assert verify(net,box,result,obj)
        vals=[]
        for a in product(*p):
            for x in product(*box):vals.append(evalnet([([a[:2],a[2:4]],a[4:])],x,obj))
        for j,(lo,hi) in enumerate(result.bounds):
            assert lo<=min(v[j] for v in vals)<=max(v[j] for v in vals)<=hi

def test_randomized_multilayer():
    rng=random.Random(13572)
    for _ in range(80):
        def interval():
            c=F(rng.randrange(-4,5),3);d=F(rng.randrange(0,4),7);return c-d,c+d
        net=[([[interval() for j in range(n)] for i in range(m)],[interval() for i in range(m)]) for n,m in [(2,3),(3,2),(2,2)]]
        box=[(-1,2),(-3,1)];obj=[(1,0),(0,1),(1,-1)]
        result=cert(net,box,obj);assert verify(net,box,result,obj)
        for j,(l,u) in enumerate(result.bounds):assert result.interval_bounds[j][0]<=l<=u<=result.interval_bounds[j][1]
        for i in range(20):
            def sample(p):return p[0]+(p[1]-p[0])*F(rng.randrange(9),8)
            actual=[([[sample(p) for p in row] for row in W],[sample(p) for p in b]) for W,b in net]
            x=tuple(sample(p) for p in box)
            y=evalnet(actual,x,obj);yn=evalnet(midpoint(net),x,obj)
            for j,(l,u) in enumerate(result.bounds):
                assert l<=y[j]<=u
                a,b=result.perturbation_bounds[j];assert a<=y[j]-yn[j]<=b

def test_shared_uncertainty():
    net=[([[(F(9,10),F(11,10))]],[0]),([[1],[1]],[1,0])]
    box=[(-10,10)];obj=[(1,-1)]
    r=cert(net,box,obj);assert r.bounds==((1,1),) and r.perturbation_bounds==((0,0),)
    assert r.interval_bounds==((-10,12),)
    assert verify(net,box,r,obj)
    # independent uncertain biases: margin 1 +/- 1/5
    net[-1]=([[1],[1]],[(F(9,10),F(11,10)),(F(-1,10),F(1,10))])
    r=cert(net,box,obj);assert r.bounds==((F(4,5),F(6,5)),)
    assert verify(net,box,r,obj)

def test_zero_uncertainty_and_guard(monkeypatch):
    import certified_intervals.stage72_uncertain_dev as mod
    from certified_intervals.stage72_affine_proof_dev import certify_relu_affine_proof_dev
    net=[([[1],[1],[1]],[1,0,-1]),([[1,-2,1]],[0])];box=[(-2,2)]
    r=cert(net,box);assert r.bounds==certify_relu_affine_proof_dev(net,box).bounds
    assert r.perturbation_bounds==((0,0),)
    def fail(*a,**k):raise AssertionError('search invoked')
    monkeypatch.setattr(mod,'certify_relu_affine_proof_dev',fail)
    assert verify(net,box,r)
    assert not verify(net,box,replace(r,bounds=((0,0),)))
    assert not verify(net,box,replace(r,perturbation_bounds=((1,1),)))
    assert not verify(net,box,r,max_work=1)
    assert not verify(net,box,r,max_workspace_bytes=1)
    assert not verify(net,box,r,max_proof_terms=1)

def test_invalid_input():
    for v in [(1,-1),1.2,True,(0,1.0),(1<<256,1<<256)]:
        with pytest.raises((ValueError,TypeError)):cert([([[v]],[0])],[(0,1)])
    with pytest.raises(ValueError):cert([([[1,2]],[0])],[(0,1)])
    with pytest.raises(MemoryError):cert([([[1]],[0])],[(0,1)],max_workspace_bytes=1)
