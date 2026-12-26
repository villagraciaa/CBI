from fractions import Fraction as F
from random import Random
from itertools import product
from dataclasses import replace
import pytest
from certified_intervals.stage72_affine_proof_dev import (
    certify_relu_affine_proof_dev as prove,verify_relu_affine_proof_dev as verify,
    certify_relu_partition_proof_dev as partition,verify_relu_partition_proof_dev as verify_partition,
    _Rows)
from certified_intervals import certify_relu_network_dev,certify_relu_subdivision_dev
from test_stage72_dev131_relu import extrema_1d,evaluate

TRI=[([[1],[1],[1]],[1,0,-1]),([[1,-2,1]],[0])]
BOX=((-2,2),)

def test_proof_independent_of_search(monkeypatch):
    cert=prove(TRI,BOX);split=certify_relu_subdivision_dev(TRI,BOX,max_leaves=2).splits
    p=partition(TRI,BOX,split);assert p.bounds==p.attained_bounds==((0,1),) and p.status=='TOLERANCE'
    assert cert.bounds==((-1,4),)
    def disabled(*a,**k):raise AssertionError('search invoked in verifier')
    import certified_intervals.stage72_relu_dev as inherited
    import certified_intervals.stage72_subdivision_dev as subdiv
    monkeypatch.setattr(_Rows,'propose',disabled);monkeypatch.setattr(_Rows,'best',disabled)
    monkeypatch.setattr(inherited,'certify_relu_network_dev',disabled);monkeypatch.setattr(inherited,'_upper',disabled)
    monkeypatch.setattr(subdiv,'certify_relu_subdivision_dev',disabled);monkeypatch.setattr(subdiv,'_node',disabled)
    assert verify(TRI,BOX,cert) and verify_partition(TRI,BOX,p)
    # An alternative (looser) valid bound is accepted, demonstrating proof checking, not equality to a canonical search.
    lo,hi=cert.objective_proofs[0];a=replace(cert,objective_proofs=((lo,(hi[0]+1,hi[1])),),bounds=((-1,5),))
    assert verify(TRI,BOX,a)
    assert not verify(TRI,BOX,replace(cert,objective_proofs=(None,)))
    assert not verify(TRI,BOX,replace(cert,preactivation_proofs=(None,)))


def test_rational_exact_oracles():
    rng=Random(72134);box=((F(-3,2),F(5,3)),);obj=((1,0),(0,1),(1,-1),(-2,3))
    for _ in range(160):
        n=1;net=[]
        for m in [rng.randint(1,5) for _ in range(rng.randint(1,4))]+[2]:
            net.append(([[F(rng.randint(-4,4),rng.randint(1,4)) for _ in range(n)] for _ in range(m)],[F(rng.randint(-4,4),3) for _ in range(m)]));n=m
        e=extrema_1d(net,box,obj);r=prove(net,box,obj)
        assert all(l<=mn<=mx<=u for (l,u),(mn,mx) in zip(r.bounds,e));assert verify(net,box,r,obj)
        p=partition(net,box,((1,0),(2,0),(3,0)),obj)
        assert all(l<=mn<=a<=c<=mx<=u for (l,u),(a,c),(mn,mx) in zip(p.bounds,p.attained_bounds,e));assert verify_partition(net,box,p,obj)


def test_multidimensional_samples():
    rng=Random(134);box=((-1,1),(-2,2),(F(1,3),F(1,3)));obj=((1,0),(0,1),(1,-1))
    for _ in range(40):
        n=3;net=[]
        for m in (4,3,2):
            net.append(([[F(rng.randint(-3,3),2) for _ in range(n)] for _ in range(m)],[F(rng.randint(-3,3),3) for _ in range(m)]));n=m
        r=prove(net,box,obj);p=partition(net,box,((1,0),(2,1),(3,1)),obj)
        for x in product((F(-1),F(0),F(1)),(F(-2),F(-1),F(0),F(1),F(2)),(F(1,3),)):
            y=evaluate(net,x)
            for c,(l,u),(a,b) in zip(obj,r.bounds,p.bounds):
                v=sum(w*t for w,t in zip(c,y));assert l<=v<=u and a<=v<=b
        assert verify(net,box,r,obj);assert verify_partition(net,box,p,obj)


def test_tampering_and_limits():
    r=prove(TRI,BOX);lo,hi=r.objective_proofs[0];idx,v=hi[1][0];p=partition(TRI,BOX,((1,0),))
    for bad in (replace(r,bounds=((0,0),)),replace(r,objective_proofs=((lo,(hi[0]-1,hi[1])),)),
                replace(r,objective_proofs=((lo,(hi[0],((idx,-v),)+hi[1][1:])),)),
                replace(r,objective_proofs=((lo,(hi[0],((idx,v+1),)+hi[1][1:])),)),
                replace(r,objective_proofs=((lo,(hi[0],((999999,v),)+hi[1][1:])),)),
                replace(r,objective_proofs=((lo,(hi[0],(hi[1][0],)+hi[1])),)),
                replace(r,objective_proofs=((lo,(hi[0],())),)),replace(r,objective_proofs=()),
                replace(r,preactivation_proofs=((None,)*3,)),replace(r,preactivation_proofs=())):
        assert not verify(TRI,BOX,bad)
    for bad in (replace(p,splits=()),replace(p,splits=((2,0),)),replace(p,splits=((True,0),)),replace(p,splits=((1,1),)),replace(p,leaves=p.leaves[:-1]),replace(p,leaves=((2,None),p.leaves[1])),replace(p,leaves=p.leaves[::-1]),replace(p,bounds=((0,0),)),replace(p,attained_bounds=((0,2),)),replace(p,status='LIMIT'),replace(p,tolerance=F(1))):
        assert not verify_partition(TRI,BOX,bad)
    for opts,err in (({'max_proof_terms':1},ValueError),({'max_work':1},ValueError),({'max_workspace_bytes':1},MemoryError)):
        with pytest.raises(err):prove(TRI,BOX,**opts)
        assert not verify(TRI,BOX,r,**opts);assert not verify_partition(TRI,BOX,p,**opts)
    assert not verify(TRI,((-3,3),),r)
    assert not verify(TRI,BOX,r,((2,),))


def test_exact_cancellation_and_zero():
    net=[([[1]],[0]),([[1],[1]],[1,0])];r=prove(net,((-10,10),),((1,-1),));assert r.bounds==((1,1),)
    net=[([[1],[1]],[10,10]),([[1,-1]],[2]),([[1]],[0])];r=prove(net,((-5,5),));assert r.bounds==((2,2),) and verify(net,((-5,5),),r)
    net=[([[0]],[0])];r=prove(net,((-5,5),));assert r.bounds==((0,0),) and r.objective_proofs==(((0,()),(0,())),) and verify(net,((-5,5),),r)
    for x in (-1,0,1):
        r=prove(TRI,((x,x),));assert r.bounds==((1-abs(x),1-abs(x)),) and verify(TRI,((x,x),),r)


def test_manual_noncanonical_dual_witness(monkeypatch):
    from certified_intervals.stage72_affine_proof_dev import ReLUAffineProofDEVResult
    net=[([[1]],[0]),([[1]],[0])];box=((-1,2),)
    # Input rows 0/1; hidden endpoint rows 2/3; secant row 4.
    # The producer normally uses row 2 directly; this uses row 4 plus input row 0.
    pre=((( (F(1),((1,F(1)),)), (F(2),((0,F(1)),)) ),),)
    obj=(((F(0),((3,F(1)),)),(F(2),((0,F(2,3)),(4,F(1))))),)
    c=ReLUAffineProofDEVResult(pre,obj,((0,2),))
    assert c!=prove(net,box)
    def disabled(*a,**k):raise AssertionError('producer invoked')
    monkeypatch.setattr(_Rows,'propose',disabled);monkeypatch.setattr(_Rows,'best',disabled)
    assert verify(net,box,c)
