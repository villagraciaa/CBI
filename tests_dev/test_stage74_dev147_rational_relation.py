from fractions import Fraction as F
from itertools import product
from math import gcd
import random
import pytest
import certified_intervals as c
import certified_intervals.stage74_rational_relation_dev as mod

ONE=[((0,),1)]
T=[((1,),1)]

def evalp(p,x):
    from math import prod
    return sum(v*prod(t**e for t,e in zip(x,k)) for k,v in p)


def test_circle_and_domain_guards(monkeypatch):
    den=[((0,),1),((2,),1)]
    maps=([([((0,),1),((2,),-1)],den), ([( (1,),2)],den)])
    r=c.discover_rational_relation_dev(maps,1,max_degree=2)
    assert r.status=='FOUND' and r.degree==2
    assert dict(r.relation)=={(2,0):1,(0,2):1,(0,0):-1}
    monkeypatch.setattr(mod,'discover_rational_relation_dev',lambda *a,**k:pytest.fail('search invoked'))
    monkeypatch.setattr(mod,'_subtract',lambda *a,**k:pytest.fail('elimination invoked'))
    assert c.verify_rational_relation_dev(maps,1,r.relation)
    assert c.verify_rational_relation_dev(maps,1,[((2,0),-3),((0,2),-3),((0,0),3)])
    assert not c.verify_rational_relation_dev(maps,1,[((2,0),1),((0,2),1),((0,0),-2)])
    # Removable poles remain excluded from the original domain.
    p=[(T,T)]
    assert c.verify_rational_relation_dev(p,1,[((1,),1),((0,),-1)])
    assert evalp(T,[0])==0
    for q in ([],[((1,),1),((1,),-1)]):
        assert not c.verify_rational_relation_dev([(T,q)],1,[((1,),1)])


def test_scaled_reciprocal_oracles():
    rng=random.Random(147);count=0
    # X=u*t^a, Y=v/t^b; minimal degree a+b for coprime a,b.
    for a,b in product(range(1,6),repeat=2):
        if gcd(a,b)!=1 or a+b>6:continue
        for _ in range(6):
            u=F(rng.choice([-3,1,5]),rng.randint(1,7));v=F(rng.choice([-5,2,7]),rng.randint(1,7))
            maps=[([((a,),u)],ONE),([((0,),v)],[((b,),1)])]
            r=c.discover_rational_relation_dev(maps,1,max_degree=a+b)
            assert r.status=='FOUND' and r.degree==a+b
            expected=[((b,a),1),((0,0),-u**b*v**a)]
            assert c.verify_rational_relation_dev(maps,1,expected)
            q=dict(r.relation); assert set(q)=={(b,a),(0,0)} and q[(0,0)]==-q[(b,a)]*u**b*v**a
            assert not c.verify_rational_relation_dev(maps,1,list(r.relation)+[((0,0),1)])
            count+=1
    assert count==66


def test_random_mobius_reciprocal_and_exact_samples():
    rng=random.Random(14701)
    for _ in range(80):
        a,b,d,e=[F(rng.randint(-8,8),rng.randint(1,5)) for i in range(4)]
        if a*e-b*d==0:a,b,d,e=F(1),F(1),F(1),F(-1)
        p=[((1,),a),((0,),b)];q=[((1,),d),((0,),e)]
        # independent common rescaling of each pair (including negative scale)
        k=F(rng.choice([-3,2,5]),7)
        maps=[(p,q), ([(ex,v*k) for ex,v in q],[(ex,v*k) for ex,v in p])]
        r=c.discover_rational_relation_dev(maps,1,max_degree=2)
        assert r.status=='FOUND' and dict(r.relation)=={(1,1):1,(0,0):-1}
        for t in [F(-7,3),F(-1),F(0),F(2,5),F(5)]:
            if all(evalp(den,[t]) for _,den in maps):
                y=[evalp(num,[t])/evalp(den,[t]) for num,den in maps]
                assert evalp(r.relation,y)==0


def test_multivariate_and_independent():
    den=[((0,0),1),((1,0),1),((0,1),1)]
    maps=[([((2,0),1)],den),([((1,1),1)],den),([((0,2),1)],den)]
    r=c.discover_rational_relation_dev(maps,2,max_degree=2)
    assert r.status=='FOUND' and dict(r.relation)=={(1,0,1):1,(0,2,0):-1}
    assert c.verify_rational_relation_dev(maps,2,r.relation)
    one=[((0,0),1)]; maps=[(one,[((1,0),1)]),(one,[((0,1),1)])]
    r=c.discover_rational_relation_dev(maps,2,max_degree=4)
    assert r.status=='UNKNOWN' and r.columns_examined==15


def test_constants_zero_and_limits():
    r=c.discover_rational_relation_dev([( [],T)],1,max_degree=1)
    assert r.status=='FOUND' and r.relation==(((1,),1),)
    r=c.discover_rational_relation_dev([(T,T)],1,max_degree=1)
    assert dict(r.relation)=={(1,):1,(0,):-1}
    with pytest.raises(ValueError,match='zero denominator'):
        c.discover_rational_relation_dev([(T,[])],1)
    assert c.discover_rational_relation_dev([(T,ONE)],1,max_work=1).status=='LIMIT'
    assert c.discover_rational_relation_dev([(T,ONE)],1,max_workspace_bytes=1).status=='LIMIT'
    assert not c.verify_rational_relation_dev([(T,T)],1,[((1,),1),((0,),-1)],max_work=1)
    assert not c.verify_rational_relation_dev([(T,T)],1,[])
    assert not c.verify_rational_relation_dev([(T,T)],1,[((0,),1),((0,),-1)])
