from fractions import Fraction as F
from random import Random
from dataclasses import replace
import pytest
import certified_intervals.stage74_polynomial_invariant_dev as mod
from certified_intervals import discover_polynomial_invariant_dev as discover, verify_polynomial_invariant_dev as verify


def derivative(p,j):
    return [(e[:j]+(e[j]-1,)+e[j+1:],c*e[j]) for e,c in p if e[j]]


def evaluate(p,x):
    from math import prod
    return sum(c*prod(t**k for t,k in zip(x,e)) for e,c in p)


def test_hamiltonian_oracles():
    rng=Random(149)
    for i in range(100):
        h=[((2,0),F(rng.randint(1,9),rng.randint(1,9))),((0,2),F(rng.randint(1,9),rng.randint(1,9))),((1,1),F(rng.randint(-5,5),7))]
        if i>=50: h.extend([((4,0),F(rng.randint(1,9),11)),((0,4),F(rng.randint(1,9),13))])
        f=[derivative(h,1),[(e,-c) for e,c in derivative(h,0)]]
        result=discover(f,2,max_degree=4)
        assert result.status=='FOUND' and verify(f,2,result.invariant)
        assert verify(f,2,h)
        for _ in range(5):
            x=tuple(F(rng.randint(-10,10),7) for _ in range(2))
            assert sum(evaluate(derivative(result.invariant,j),x)*evaluate(f[j],x) for j in range(2))==0
        bad=list(result.invariant)+[((1,0),1)]
        assert not verify(f,2,bad)


def test_resonant_linear():
    for a in range(1,6):
        for b in range(1,6):
            from math import gcd
            g=gcd(a,b); degree=(a+b)//g
            field=[[((1,0),a)],[((0,1),-b)]]
            result=discover(field,2,max_degree=6)
            if degree<=6:
                assert result.status=='FOUND' and result.degree==degree
                assert result.invariant==(((b//g,a//g),1),)
            else: assert result.status=='UNKNOWN'


def test_three_dimensional_rigid_body():
    # Euler equations with rational inverse moments of inertia.
    rng=Random(743)
    for _ in range(60):
        a,b,c=sorted(rng.sample(range(1,20),3))
        field=[[((0,1,1),c-b)],[((1,0,1),a-c)],[((1,1,0),b-a)]]
        r=discover(field,3,max_degree=2)
        assert r.status=='FOUND' and r.degree==2
        assert verify(field,3,r.invariant)
        assert verify(field,3,[((2,0,0),a),((0,2,0),b),((0,0,2),c)])
        assert verify(field,3,[((2,0,0),1),((0,2,0),1),((0,0,2),1)])


def test_independent_checker(monkeypatch):
    field=[[((0,1),1)],[((1,0),-1)]]
    r=discover(field,2)
    assert r.invariant==(((0,2),1),((2,0),1))
    def fail(*a,**kw): raise AssertionError('search called')
    monkeypatch.setattr(mod,'_subtract',fail)
    monkeypatch.setattr(mod,'discover_polynomial_invariant_dev',fail)
    assert verify(field,2,r.invariant)
    assert verify(field,2,[((4,0),1),((2,2),2),((0,4),1),((0,0),8)])
    assert not verify(field,2,[((0,0),8)])
    assert not verify(field,2,[])
    assert not verify(field,2,[((2,0),1),((0,2),2)])


def test_limits_and_unknown():
    assert discover([[((0,),1)]],1,max_degree=6).status=='UNKNOWN'
    assert discover([[]],1).invariant==(((1,),1),)
    assert discover([[((1,),1)]],1,max_degree=6).status=='UNKNOWN'
    assert discover([[((0,1),1)],[((1,0),-1)]],2,max_work=1).status=='LIMIT'
    assert discover([[]],1,max_workspace_bytes=1).status=='LIMIT'
    assert not verify([[]],1,[((1,),1)],max_workspace_bytes=1)
    with pytest.raises(ValueError): discover([[]],2)
    with pytest.raises((TypeError,ValueError)): discover([[((1,),0.5)]],1)
    assert not verify([[((1,),1)]],1,[((7,),1)])
