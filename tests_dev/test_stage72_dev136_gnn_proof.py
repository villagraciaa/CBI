from fractions import Fraction as F
from dataclasses import replace
from random import Random
import pytest
from certified_intervals.stage72_gnn_proof_dev import (certify_gnn_affine_proof_dev as certify, verify_gnn_affine_proof_dev as verify, certify_gnn_partition_proof_dev as partition, verify_gnn_partition_proof_dev as check_partition)
from certified_intervals import certify_relu_affine_proof_dev
from certified_intervals.stage72_affine_proof_dev import _Rows
from test_stage72_dev132_gnn import dense,evaluate
from test_stage72_dev131_relu import extrema_1d


def test_dense_dual_parity():
    rng=Random(72136);q=lambda:F(rng.randint(-2,2),rng.randint(1,3))
    for _ in range(60):
        n=rng.randint(1,4);d=2;edges=[(i,j,q()) for i in range(n) for j in range(n) if rng.random()<.4];L=[]
        for m in (2,2,1):
            L.append(([[q() for _ in range(d)] for _ in range(m)],[[q() for _ in range(d)] for _ in range(m)],[q() for _ in range(m)]));d=m
        x=[q() for _ in range(2*n)];k=rng.randrange(2*n);box=[(v,v) for v in x];box[k]=(-2,2);o=[[(i,0,q()) for i in range(n)] for _ in range(2)]
        r=certify(n,edges,L,box,o);W,c=dense(n,edges,L,o);ref=certify_relu_affine_proof_dev(W,box,c)
        assert r.bounds==ref.bounds and r.preactivation_proofs==ref.preactivation_proofs and r.objective_proofs==ref.objective_proofs
        A,b=W[0];W[0]=([[row[k]] for row in A],[t+sum(w*v for j,(w,v) in enumerate(zip(row,x)) if j!=k) for row,t in zip(A,b)])
        ex=extrema_1d(W,(box[k],),c);assert all(l<=a<=b<=u for (l,u),(a,b) in zip(r.bounds,ex));assert verify(n,edges,L,box,o,r)
        p=partition(n,edges,L,box,o,max_leaves=3);assert check_partition(n,edges,L,box,o,p);assert all(l<=a<=b<=u for (l,u),(a,b) in zip(p.bounds,ex))
        for t in range(-4,5):
            x[k]=F(t,2);y=evaluate(n,edges,L,x)
            for ob,(l,u) in zip(o,p.bounds):assert l<=sum(w*y[i][j] for i,j,w in ob)<=u


def test_partition_and_independent_checker(monkeypatch):
    n=1;e=[];L=[([[1],[1],[1]],[[0],[0],[0]],[1,0,-1]),([[1,-2,1]],[[0,0,0]],[0])];b=[(-2,2)];o=[[(0,0,1)]]
    r=certify(n,e,L,b,o);p=partition(n,e,L,b,o,max_leaves=8)
    assert p.bounds==((0,1),) and p.attained_bounds==p.bounds and p.status=='TOLERANCE' and p.splits==((1,0),)
    def disabled(*a,**k):raise AssertionError('proof search invoked')
    monkeypatch.setattr(_Rows,'propose',disabled);monkeypatch.setattr(_Rows,'best',disabled)
    assert verify(n,e,L,b,o,r);assert check_partition(n,e,L,b,o,p)
    assert not check_partition(n,e,L,b,o,replace(p,splits=()))
    assert not check_partition(n,e,L,b,o,replace(p,leaves=p.leaves[:-1]))
    assert not check_partition(n,e,L,b,o,replace(p,bounds=((0,0),)))
    assert not verify(n,e,L,b,o,replace(r,objective_proofs=(None,)))
    assert not verify(n,e,L,b,o,replace(r,objective_proofs=(((0,()),(0,((0,F(-1)),))),)))


def test_sparse_ring_and_limits():
    n=1024;e=[(i,(i+1)%n,1) for i in range(n)];L=[([[1]],[[1]],[0]),([[1]],[[1]],[0])];b=[(1,1)]*n;o=[[(0,0,1)],[(0,0,1),(1,0,-1)]]
    with pytest.raises(MemoryError):certify(n,e,L,b,o)
    r=certify(n,e,L,b,o,max_workspace_bytes=2**31);assert r.bounds==((4,4),(0,0));assert verify(n,e,L,b,o,r,max_workspace_bytes=2**31)
    for kw in ({'max_workspace_bytes':2**31,'max_proof_terms':1},{'max_work':1},{'max_workspace_bytes':1}):
        assert not verify(n,e,L,b,o,r,**kw)
        with pytest.raises((MemoryError,ValueError)):certify(n,e,L,b,o,**kw)
    assert not verify(n,e,L,b,o,replace(r,bounds=((0,0),(0,0))))


def test_shared_graph_and_limit():
    n=3;e=[(0,1,1),(0,2,1)];L=[([[1]],[[0]],[0]),([[1]],[[1]],[0])];b=[(-10,10),(1,1),(0,0)];o=[[(1,0,1),(2,0,-1)]]
    r=certify(n,e,L,b,o);assert r.bounds==((1,1),);assert verify(n,e,L,b,o,r)
    L=[([[1],[1],[1]],[[0],[0],[0]],[1,0,-1]),([[1,-2,1]],[[0,0,0]],[0])];p=partition(1,[],L,[(-2,2)],[[(0,0,1)]],max_leaves=1)
    assert p.status=='LIMIT';assert check_partition(1,[],L,[(-2,2)],[[(0,0,1)]],p)


def test_message_partition_and_multidimensional_samples():
    e=[(0,1,1),(0,2,1)];L=[([[1],[1],[1]],[[0],[0],[0]],[1,0,-1]),([[0,0,0]],[[1,-2,1]],[0])];b=[(-2,2),(0,0),(0,0)];o=[[(1,0,1)],[(1,0,1),(2,0,-1)]]
    r=certify(3,e,L,b,o);p=partition(3,e,L,b,o,max_leaves=2)
    assert r.bounds==((-1,4),(0,0));assert p.bounds==((0,1),(0,0)) and p.attained_bounds==p.bounds and p.status=='TOLERANCE';assert check_partition(3,e,L,b,o,p)
    rng=Random(136);q=lambda:F(rng.randint(-3,3),rng.randint(1,4))
    for _ in range(30):
        n=3;edges=[(i,j,q()) for i in range(n) for j in range(n) if rng.random()<.5];L=[];d=2
        for m in (2,1):
            L.append(([[q() for _ in range(d)] for _ in range(m)],[[q() for _ in range(d)] for _ in range(m)],[q() for _ in range(m)]));d=m
        b=[(-1,2)]*6;o=[[(i,0,q()) for i in range(n)] for _ in range(2)]
        p=partition(n,edges,L,b,o,max_leaves=4);assert check_partition(n,edges,L,b,o,p)
        for _ in range(12):
            x=[F(rng.randint(-2,4),2) for _ in b];y=evaluate(n,edges,L,x)
            for ob,(l,u) in zip(o,p.bounds):assert l<=sum(w*y[i][j] for i,j,w in ob)<=u
