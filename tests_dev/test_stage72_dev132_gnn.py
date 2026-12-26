from fractions import Fraction as F
from random import Random
from dataclasses import replace
from itertools import product
import pytest
from certified_intervals import (certify_gnn_message_passing_dev as certify,
    verify_gnn_message_passing_dev as verify, certify_relu_network_dev)


def dense(n,edges,layers,objectives):
    # Independent block-matrix construction, scanning all node pairs.
    A=[[F(0)]*n for _ in range(n)]
    for src,dst,w in edges:A[dst][src]=F(w)
    out=[]
    for S,M,b in layers:
        d=len(S[0]);m=len(b)
        W=[[F(S[k][h])*(i==j)+A[i][j]*M[k][h] for j in range(n) for h in range(d)] for i in range(n) for k in range(m)]
        out.append((W,list(b)*n))
    cs=[]
    for obj in objectives:
        c=[F(0)]*(n*m)
        for i,j,v in obj:c[i*m+j]=F(v)
        cs.append(c)
    return out,cs


def evaluate(n,edges,layers,x):
    # Independent direct factorized message sums, no sparse expanded rows.
    h=[list(x[i*len(layers[0][0][0]):(i+1)*len(layers[0][0][0])]) for i in range(n)]
    for step,(S,M,b) in enumerate(layers):
        d=len(S[0]);msgs=[[F(0)]*d for _ in range(n)]
        for j,i,w in edges:
            for k in range(d):msgs[i][k]+=w*h[j][k]
        h=[[sum(v*y for v,y in zip(s,h[i]))+sum(v*y for v,y in zip(m,msgs[i]))+c for s,m,c in zip(S,M,b)] for i in range(n)]
        if step+1<len(layers):h=[[max(0,v) for v in row] for row in h]
    return h


def test_dense_parity_and_sampled_points():
    rng=Random(72132)
    q=lambda:F(rng.randint(-3,3),rng.randint(1,4))
    for _ in range(120):
        n=rng.randint(1,5);d=rng.randint(1,3);box=[(F(-1),F(2))]*(n*d)
        edges=[(i,j,q()) for i in range(n) for j in range(n) if rng.random()<.4]
        layers=[]
        for m in (3,2,2):
            layers.append(([[q() for _ in range(d)] for _ in range(m)],[[q() for _ in range(d)] for _ in range(m)],[q() for _ in range(m)]));d=m
        objs=[[(i,j,q()) for i in range(n) for j in range(d) if rng.random()<.5] for _ in range(3)]
        r=certify(n,edges,layers,box,objs,stable_affine=True)
        W,c=dense(n,edges,layers,objs);ref=certify_relu_network_dev(W,box,c)
        assert r.bounds==ref.bounds and r.interval_bounds==ref.interval_bounds and r.affine_bounds==ref.affine_bounds
        assert verify(n,edges,layers,box,objs,r)
        plain=certify(n,edges,layers,box,objs)
        for _ in range(12):
            x=[F(rng.randint(-2,4),2) for _ in box];y=evaluate(n,edges,layers,x)
            for obj,(l,u),(a,b) in zip(objs,r.bounds,plain.bounds):
                v=sum(w*y[i][j] for i,j,w in obj);assert l<=v<=u and a<=v<=b
        assert verify(n,edges,layers,box,objs,plain)


def test_shared_message_cancellation():
    # Node 0 feeds the same uncertain hidden feature into nodes 1 and 2.
    e=[(0,1,1),(0,2,1)];box=[(-10,10),(1,1),(0,0)]
    layers=[([[1]],[[0]],[0]),([[1]],[[1]],[0])];obj=[[(1,0,1),(2,0,-1)]]
    r=certify(3,e,layers,box,obj)
    assert r.interval_bounds==((-9,11),) and r.bounds==((1,1),)
    assert verify(3,e,layers,box,obj,r)
    assert not verify(3,e,layers,box,obj,replace(r,bounds=((2,2),)))
    # Self edge cancels self channel exactly before any interval propagation.
    r=certify(1,[(0,0,-1)],[([[1]],[[1]],[3])],[(-10,10)],[[(0,0,1)]])
    assert r.bounds==((3,3),) and r.interval_bounds==((3,3),) and r.expanded_nonzeros==0


def test_permutation_equivariance_and_large_sparse():
    rng=Random(17);n=13;p=list(range(n));rng.shuffle(p)
    e=[(i,(i+1)%n,F(1,2)) for i in range(n)]+[(i,(i+3)%n,F(-1,4)) for i in range(n)]
    L=[([[1]],[[-2]],[1]),([[2]],[[1]],[0])];b=[(F(-i,3),F(i+1,4)) for i in range(n)];o=[[(0,0,1),(5,0,-2)]]
    b2=[None]*n
    for i,j in enumerate(p):b2[j]=b[i]
    r=certify(n,e,L,b,o);s=certify(n,[(p[i],p[j],w) for i,j,w in e],L,b2,[[(p[i],j,w) for i,j,w in q] for q in o])
    assert r.bounds==s.bounds and r.interval_bounds==s.interval_bounds and r.affine_bounds==s.affine_bounds
    n=1024;e=[(i,(i+1)%n,1) for i in range(n)];L=[([[1]],[[1]],[0]),([[1]],[[1]],[0])];b=[(1,1)]*n;o=[[(0,0,1)],[(0,0,1),(1,0,-1)]]
    r=certify(n,e,L,b,o);assert r.bounds==((4,4),(0,0)) and r.expanded_nonzeros==4096
    assert verify(n,e,L,b,o,r)


def test_validation_and_budget():
    n=2;e=[(0,1,1)];L=[([[1]],[[1]],[0])];b=[(0,1)]*2;o=[[(0,0,1)]]
    for bad in [[(0,1,1),(0,1,2)],[(0,2,1)],[(True,1,1)]]:
        with pytest.raises((TypeError,ValueError)):certify(n,bad,L,b,o)
    with pytest.raises(TypeError):certify(n,[(0,1,1.)],L,b,o)
    with pytest.raises(ValueError):certify(n,e,L,b,[[(0,0,1),(0,0,2)]])
    with pytest.raises(ValueError):certify(n,e,L,[(1,0)]*2,o)
    with pytest.raises(ValueError):certify(n,e,L,b,o,max_work=1)
    with pytest.raises(MemoryError):certify(n,e,L,b,o,max_workspace_bytes=1)
    with pytest.raises(TypeError):certify(n,e,L,b,o,stable_affine=1)
    with pytest.raises(ValueError):certify(n,e,[([[1<<257]],[[0]],[0])],b,o)
    with pytest.raises(ValueError):certify(n,e,[([[F(1,1<<250)]],[[0]],[0])]*20,[(1,1)]*2,o)


def test_exact_single_uncertain_coordinate():
    from test_stage72_dev131_relu import extrema_1d
    rng=Random(7213201)
    q=lambda:F(rng.randint(-3,3),rng.randint(1,3))
    for _ in range(80):
        n=rng.randint(2,5);d=2;edges=[(i,j,q()) for i in range(n) for j in range(n) if rng.random()<.45]
        layers=[]
        for m in (2,2,1):
            layers.append(([[q() for _ in range(d)] for _ in range(m)],[[q() for _ in range(d)] for _ in range(m)],[q() for _ in range(m)]));d=m
        vals=[q() for _ in range(n*2)];idx=rng.randrange(n*2);box=[(v,v) for v in vals];box[idx]=(F(-2),F(3,2));obj=[[(i,0,q()) for i in range(n)] for _ in range(3)]
        W,c=dense(n,edges,layers,obj);A,b=W[0];W[0]=([[row[idx]] for row in A],[t+sum(w*v for j,(w,v) in enumerate(zip(row,vals)) if j!=idx) for row,t in zip(A,b)])
        exact=extrema_1d(W,(box[idx],),c)
        for stable in (False,True):
            r=certify(n,edges,layers,box,obj,stable_affine=stable)
            assert all(l<=a<=b<=u for (l,u),(a,b) in zip(r.bounds,exact))
