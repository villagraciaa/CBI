from fractions import Fraction as F
from random import Random
from dataclasses import replace
import pytest
from certified_intervals.stage72_dyadic_proof_dev import (
    certify_relu_dyadic_proof_dev as prove, verify_relu_dyadic_proof_dev as verify,
    certify_gnn_dyadic_proof_dev as graph, verify_gnn_dyadic_proof_dev as check_graph)
from certified_intervals.stage72_affine_proof_dev import _Rows,_upper_line,_ceil_grid,certify_relu_affine_proof_dev as exact
from test_stage72_dev131_relu import extrema_1d,evaluate
from test_stage72_dev132_gnn import dense


def deep_network(depth):
    r=Random(137);n=3;L=[]
    for m in [4]*(depth-1)+[2]:
        L.append(([[F(r.randint(-5,5),4) for _ in range(n)] for _ in range(m)], [F(r.randint(-3,3),4) for _ in range(m)]));n=m
    return L


def proof_values(p):
    for pair in [x for l in p.preactivation_proofs for x in l]+list(p.objective_proofs):
        for b,t in pair:
            yield b
            for _,v in t:yield v


def test_exact_envelope():
    for bits in (1,2,8,24,128):
        for a in range(1,12):
            for b in range(1,12):
                l,u=F(-a,7),F(b,11);s,c=_upper_line(l,u,bits)
                assert 0<=s<=1 and (1<<bits)%s.denominator==0
                assert s*l+c>=0 and s*u+c>=u
                sec=u/(u-l);base=-sec*l
                for x in (l,0,u,(l+u)/2):
                    assert max(0,x)<=s*x+c
                    assert 0<=s*x+c-(sec*x+base)<=(u-l)/2**(bits+1)
                for x in (l,u,F(0)):
                    y=_ceil_grid(x,bits);assert x<=y<x+F(1,1<<bits)


def test_exact_network_oracles():
    r=Random(1371);box=((F(-3,2),F(5,3)),);obj=((1,0),(0,1),(1,-1),(-2,3))
    for _ in range(100):
        n=1;L=[]
        for m in (3,3,2):
            L.append(([[F(r.randint(-3,3),r.randint(1,5)) for _ in range(n)] for _ in range(m)],[F(r.randint(-3,3),3) for _ in range(m)]));n=m
        oracle=extrema_1d(L,box,obj)
        for bits in (2,12,24):
            p=prove(L,box,obj,grid_bits=bits);assert verify(L,box,p,obj,grid_bits=bits)
            assert all(l<=a<=b<=u for (l,u),(a,b) in zip(p.bounds,oracle))


def test_deep_precision_recovery():
    box=[(-1,1)]*3
    for depth in (10,16,24,32):
        L=deep_network(depth)
        with pytest.raises(ValueError,match='intermediate precision cap'):exact(L,box)
        p=prove(L,box);assert verify(L,box,p)
        vals=list(proof_values(p));assert max(v.denominator.bit_length() for v in vals)<1000
        assert all(v.denominator&(v.denominator-1)==0 for v in vals)
        r=Random(depth)
        for _ in range(20):
            x=[F(r.randint(-8,8),8) for _ in box];y=evaluate(L,x)
            assert all(l<=v<=u for v,(l,u) in zip(y,p.bounds))


def test_sparse_dense_parity():
    r=Random(1372);q=lambda:F(r.randint(-3,3),r.randint(1,5))
    for _ in range(60):
        n=r.randint(1,4);e=[(i,j,q()) for i in range(n) for j in range(n) if r.random()<.5];d=2;L=[]
        for m in (2,2,1):
            L.append(([[q() for _ in range(d)] for _ in range(m)],[[q() for _ in range(d)] for _ in range(m)],[q() for _ in range(m)]));d=m
        b=[(-1,2)]*(2*n);o=[[(i,0,q()) for i in range(n)] for _ in range(2)]
        W,c=dense(n,e,L,o)
        for bits in (3,24):
            p=graph(n,e,L,b,o,grid_bits=bits);ref=prove(W,b,c,grid_bits=bits)
            assert (p.bounds,p.preactivation_proofs,p.objective_proofs)==(ref.bounds,ref.preactivation_proofs,ref.objective_proofs)
            assert check_graph(n,e,L,b,o,p,grid_bits=bits)


def test_independence_and_rejection(monkeypatch):
    L=[([[1]],[0]),([[1],[1]],[1,0])];box=[(F(-1,3),F(2,3))];obj=[(1,-1)]
    p=prove(L,box,obj,grid_bits=8);assert p.bounds==((1,1),)
    g=[([[1]],[[0]],[0]),([[1],[1]],[[0],[0]],[1,0])];o=[[(0,0,1),(0,1,-1)]]
    gp=graph(1,[],g,box,o,grid_bits=8);assert gp.bounds==p.bounds
    def disabled(*a,**k):raise AssertionError('producer called')
    monkeypatch.setattr(_Rows,'propose',disabled);monkeypatch.setattr(_Rows,'best',disabled)
    assert verify(L,box,p,obj,grid_bits=8);assert check_graph(1,[],g,box,o,gp,grid_bits=8)
    assert not verify(L,box,p,obj,grid_bits=1)
    assert not verify(L,box,replace(p,bounds=((0,0),)),obj,grid_bits=8)
    assert not check_graph(1,[],g,box,o,replace(gp,bounds=((0,0),)),grid_bits=8)
    for kw in ({'grid_bits':0},{'grid_bits':129},{'grid_bits':True},{'max_work':1},{'max_proof_terms':1},{'max_workspace_bytes':1}):
        assert not verify(L,box,p,obj,**kw)
        assert not check_graph(1,[],g,box,o,gp,**kw)
