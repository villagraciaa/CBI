from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from random import Random
import pytest
from certified_intervals.stage72_parameter_partition_dev import (certify_parameter_partition_dev as cert,verify_parameter_partition_dev as verify)
from certified_intervals.stage72_monotone_gnn_dev import (certify_monotone_gnn_partition_dev as gcert,verify_monotone_gnn_partition_dev as gverify)
from test_stage72_dev135_uncertain import evalnet
from test_stage72_dev132_gnn import dense,evaluate
from test_stage72_dev131_relu import extrema_1d


def nested(old,new):
    assert all(l<=a<=b<=u for (l,u),(a,b) in zip(old.bounds,new.bounds))
    assert all(a<=l<=u<=b for (l,u),(a,b) in zip(old.attained,new.attained))
    assert new.splits[:len(old.splits)]==old.splits


def test_weight_triangle():
    net=[([[(0,4)]],[0]),([[1],[1],[1]],[-1,-2,-3]),([[1,-2,1]],[0])];box=[(1,1)]
    old=None
    for k in (1,2,4,8,16):
        r=cert(net,box,max_leaves=k);assert verify(net,box,r,max_leaves=k)
        assert r.bounds[0][0]<=0<=1<=r.bounds[0][1]
        if old:nested(old,r)
        old=r
    assert r.bounds==((F(-1,4),F(9,8)),) and r.attained==((0,1),) and r.status=='LIMIT'
    assert len(r.proofs)==31 and r.splits[0]==(1,1)
    p=cert(net,box,max_leaves=16,tolerance=F(1,4));assert p.status=='TOLERANCE';assert verify(net,box,p,max_leaves=16,tolerance=F(1,4))


def test_parameter_corner_oracles():
    rng=Random(138)
    for _ in range(60):
        p=[tuple(sorted((F(rng.randrange(-6,7),3),F(rng.randrange(-6,7),3)))) for i in range(6)]
        net=[([p[:2],p[2:4]],p[4:])];box=[(-2,1),(-1,3)];o=[(1,-1),(2,1)]
        vals=[evalnet([([a[:2],a[2:4]],a[4:])],x,o) for a in product(*p) for x in product(*box)]
        old=None
        for k in (1,3,5):
            r=cert(net,box,o,max_leaves=k);assert verify(net,box,r,o,max_leaves=k)
            if old:nested(old,r)
            old=r
            for j,(l,u) in enumerate(r.bounds):
                assert l<=min(v[j] for v in vals)<=r.attained[j][0]<=r.attained[j][1]<=max(v[j] for v in vals)<=u


def test_parameter_multilayer_samples():
    rng=Random(13872)
    for _ in range(30):
        def interval():
            c=F(rng.randrange(-4,5),3);d=F(rng.randrange(0,4),7);return c-d,c+d
        net=[([[interval() for j in range(n)] for i in range(m)],[interval() for i in range(m)]) for n,m in [(2,3),(3,2),(2,2)]]
        box=[(-1,2),(-3,1)];o=[(1,0),(0,1),(1,-1)]
        old=cert(net,box,o,max_leaves=1);r=cert(net,box,o,max_leaves=4);nested(old,r);assert verify(net,box,r,o,max_leaves=4)
        for i in range(12):
            def sample(p):return p[0]+(p[1]-p[0])*F(rng.randrange(9),8)
            actual=[([[sample(p) for p in row] for row in W],[sample(p) for p in b]) for W,b in net]
            y=evalnet(actual,tuple(sample(p) for p in box),o)
            assert all(l<=v<=u for v,(l,u) in zip(y,r.bounds))


def test_independent_and_invalid(monkeypatch):
    import certified_intervals.stage72_parameter_partition_dev as m
    import certified_intervals.stage72_uncertain_dev as u
    net=[([[(0,4)]],[0]),([[1],[1],[1]],[-1,-2,-3]),([[1,-2,1]],[0])];box=[(1,1)]
    p=cert(net,box,max_leaves=4)
    def fail(*a,**kw):raise AssertionError('proof generation invoked')
    monkeypatch.setattr(m,'certify_uncertain_relu_dev',fail);monkeypatch.setattr(u,'certify_relu_affine_proof_dev',fail)
    assert verify(net,box,p,max_leaves=4)
    for bad in (replace(p,proofs=p.proofs[1:]),replace(p,splits=((1,0),)+p.splits[1:]),replace(p,bounds=((0,0),)),replace(p,attained=((0,0),)),replace(p,splits=((99,1),)+p.splits[1:]),replace(p,proofs=((1,replace(p.proofs[0][1],bounds=((0,0),))),)+p.proofs[1:])):
        assert not verify(net,box,bad,max_leaves=4)
    assert not verify(net,box,p,max_leaves=2)
    assert not verify(net,box,p,max_leaves=4,max_work=1)
    assert not verify(net,box,p,max_leaves=4,max_workspace_bytes=1)
    assert not verify(net,box,p,max_leaves=4,max_proof_terms=1)
    with pytest.raises(ValueError):cert(net,box,tolerance=-1)
    with pytest.raises(MemoryError):cert(net,box,max_workspace_bytes=1)


def test_gnn_oracles_monotonic():
    rng=Random(72138);q=lambda:F(rng.randint(-2,2),rng.randint(1,3))
    for _ in range(40):
        n=rng.randint(1,3);d=2;e=[(i,j,q()) for i in range(n) for j in range(n) if rng.random()<.4];L=[]
        for m in (2,2,1):
            L.append(([[q() for _ in range(d)] for _ in range(m)],[[q() for _ in range(d)] for _ in range(m)],[q() for _ in range(m)]));d=m
        x=[q() for _ in range(2*n)];k=rng.randrange(2*n);b=[(v,v) for v in x];b[k]=(-2,2);o=[[(i,0,q()) for i in range(n)] for _ in range(2)]
        W,c=dense(n,e,L,o);A,bs=W[0];W[0]=([[row[k]] for row in A],[t+sum(w*v for j,(w,v) in enumerate(zip(row,x)) if j!=k) for row,t in zip(A,bs)])
        ex=extrema_1d(W,(b[k],),c);old=None
        for lim in (1,2,4):
            p=gcert(n,e,L,b,o,max_leaves=lim);assert gverify(n,e,L,b,o,p,max_leaves=lim)
            if old:nested(old,p)
            old=p
            assert all(l<=a<=c<=d<=z<=u for (l,u),(a,z),(c,d) in zip(p.bounds,ex,p.attained))


def test_gnn_proof_and_limits(monkeypatch):
    from certified_intervals.stage72_affine_proof_dev import _Rows
    e=[(0,1,1),(0,2,1)];L=[([[1],[1],[1]],[[0],[0],[0]],[1,0,-1]),([[0,0,0]],[[1,-2,1]],[0])];b=[(-2,2),(0,0),(0,0)];o=[[(1,0,1)],[(1,0,1),(2,0,-1)]]
    p=gcert(3,e,L,b,o,max_leaves=2);assert p.bounds==p.attained==((0,1),(0,0));assert p.status=='TOLERANCE';assert len(p.proofs)==3
    def fail(*a,**kw):raise AssertionError('proof search invoked')
    monkeypatch.setattr(_Rows,'propose',fail);monkeypatch.setattr(_Rows,'best',fail)
    assert gverify(3,e,L,b,o,p,max_leaves=2)
    for bad in (replace(p,proofs=p.proofs[1:]),replace(p,bounds=((0,0),(0,0))),replace(p,splits=((1,1),)),replace(p,attained=((0,0),(0,0))),replace(p,proofs=((1,None),)+p.proofs[1:])):
        assert not gverify(3,e,L,b,o,bad,max_leaves=2)
    for kw in ({'max_work':1},{'max_workspace_bytes':1},{'max_proof_terms':1}):assert not gverify(3,e,L,b,o,p,max_leaves=2,**kw)
