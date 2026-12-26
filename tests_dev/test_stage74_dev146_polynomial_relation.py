from fractions import Fraction as F
from dataclasses import replace
from itertools import product
import random
import pytest
import certified_intervals as c
import certified_intervals.stage74_polynomial_relation_dev as mod


def evalp(p,x):
    from math import prod
    return sum(v*prod(t**e for t,e in zip(x,k)) for k,v in p)


def test_cusp_minimal_degree_and_independent_check(monkeypatch):
    p=([((2,),1)],[((3,),1)])
    assert c.discover_polynomial_relation_dev(p,1,max_degree=2).status=='UNKNOWN'
    r=c.discover_polynomial_relation_dev(p,1,max_degree=3)
    assert r.status=='FOUND' and r.degree==3
    assert r.relation==(((0,2),-1),((3,0),1))
    monkeypatch.setattr(mod,'discover_polynomial_relation_dev',lambda *a,**k: pytest.fail('search invoked'))
    monkeypatch.setattr(mod,'_subtract',lambda *a,**k: pytest.fail('elimination invoked'))
    assert c.verify_polynomial_relation_dev(p,1,r.relation)
    assert c.verify_polynomial_relation_dev(p,1,[((0,2),7),((3,0),-7)])
    assert not c.verify_polynomial_relation_dev(p,1,[((0,2),-2),((3,0),1)])
    assert not c.verify_polynomial_relation_dev(p,1,[])
    assert not c.verify_polynomial_relation_dev(p,1,[((0,2),1),((0,2),-1)])


def test_scaled_monomial_exact_oracles():
    rng=random.Random(146)
    # coprime exponents imply minimal total-degree relation max(a,b).
    from math import gcd
    count=0
    for a,b in product(range(1,7),repeat=2):
        if gcd(a,b)!=1:continue
        for _ in range(5):
            u=F(rng.choice([-5,-3,1,2,7]),rng.randint(1,9));v=F(rng.choice([-7,-2,1,3,5]),rng.randint(1,9))
            p=([((a,),u)],[((b,),v)])
            r=c.discover_polynomial_relation_dev(p,1,max_degree=max(a,b))
            assert r.status=='FOUND' and r.degree==max(a,b)
            assert c.verify_polynomial_relation_dev(p,1,r.relation)
            expected=[((b,0),v**a),((0,a),-u**b)]
            assert c.verify_polynomial_relation_dev(p,1,expected)
            # Exactly proportional to independently derived relation.
            e=dict(expected);q=dict(r.relation);assert set(q)==set(e)
            assert q[(b,0)]*e[(0,a)]==q[(0,a)]*e[(b,0)]
            count+=1
    assert count==115


def test_multivariate_veronese_and_independent_map():
    p=([((2,0),1)],[((1,1),1)],[((0,2),1)])
    r=c.discover_polynomial_relation_dev(p,2,max_degree=2)
    assert r.status=='FOUND' and r.degree==2
    assert c.verify_polynomial_relation_dev(p,2,r.relation)
    assert dict(r.relation)=={(0,2,0):-1,(1,0,1):1}
    p=([((1,0),1)],[((0,1),1)])
    r=c.discover_polynomial_relation_dev(p,2,max_degree=6)
    assert r.status=='UNKNOWN' and r.columns_examined==28 and not r.relation
    # Six outputs, default verifier degree six is valid even if search basis >512.
    p=tuple([((1,),1)] for _ in range(6))
    r=c.discover_polynomial_relation_dev(p,1,max_degree=1)
    assert r.status=='FOUND' and c.verify_polynomial_relation_dev(p,1,r.relation)


def test_random_affine_output_transform_of_parabola():
    rng=random.Random(14601)
    for _ in range(60):
        a,b,d,e=[F(rng.randint(-7,7),rng.randint(1,5)) for i in range(4)]
        if a*e-b*d==0:a,b,d,e=F(1),F(0),F(0),F(1)
        k,h=F(rng.randint(-9,9),3),F(rng.randint(-9,9),5)
        p=([((1,),a),((2,),b),((0,),k)],[((1,),d),((2,),e),((0,),h)])
        r=c.discover_polynomial_relation_dev(p,1,max_degree=2)
        assert r.status=='FOUND' and r.degree==2
        assert c.verify_polynomial_relation_dev(p,1,r.relation)
        for t in [F(-7,3),F(-1),F(0),F(2,5),F(5)]:
            assert evalp(r.relation,[evalp(q,[t]) for q in p])==0
        # Perturb constant, so identity cannot remain valid.
        assert not c.verify_polynomial_relation_dev(p,1,list(r.relation)+[((0,0),1)])


def test_zero_constant_duplicate_and_limits():
    for p in ([],[((0,),F(7,3))],[((1,),1),((1,),-1)]):
        r=c.discover_polynomial_relation_dev([p],1,max_degree=1)
        assert r.status=='FOUND' and r.degree==1
        assert c.verify_polynomial_relation_dev([p],1,r.relation)
    p=([((2,),1)],[((3,),1)])
    for kwargs in ({'max_work':1},{'max_workspace_bytes':65535},{'max_workspace_bytes':100000}):
        r=c.discover_polynomial_relation_dev(p,1,max_degree=3,**kwargs)
        assert r.status=='LIMIT' and not r.relation
    assert not c.verify_polynomial_relation_dev(p,1,[((3,0),1),((0,2),-1)],max_work=1)
    assert not c.verify_polynomial_relation_dev(p,1,[((3,0),1),((0,2),-1)],max_workspace_bytes=1)
    with pytest.raises(TypeError):c.discover_polynomial_relation_dev([[((1,),1.5)]],1)
    with pytest.raises(ValueError):c.discover_polynomial_relation_dev([[]]*6,1,max_degree=6)
    with pytest.raises(ValueError):c.discover_polynomial_relation_dev([[((1,0),1)]],1)
    assert not c.verify_polynomial_relation_dev(p,1,[((7,0),1)])


def test_quadratic_cone_and_translated_rational_maps():
    rng=random.Random(14602)
    for _ in range(60):
        # P=A(x²+y²)+a, Q=B(x²-y²)+b, R=C(2xy)+c.
        A,B,C=[F(rng.choice([-3,-2,1,2,3]),rng.randint(1,7)) for _ in range(3)]
        a,b,h=[F(rng.randint(-4,4),rng.randint(1,7)) for _ in range(3)]
        p=([((2,0),A),((0,2),A),((0,0),a)],
           [((2,0),B),((0,2),-B),((0,0),b)],
           [((1,1),2*C),((0,0),h)])
        r=c.discover_polynomial_relation_dev(p,2,max_degree=2)
        assert r.status=='FOUND' and r.degree==2
        expected=[((2,0,0),1/A**2),((0,2,0),-1/B**2),((0,0,2),-1/C**2),
                  ((1,0,0),-2*a/A**2),((0,1,0),2*b/B**2),((0,0,1),2*h/C**2),
                  ((0,0,0),a*a/A**2-b*b/B**2-h*h/C**2)]
        assert c.verify_polynomial_relation_dev(p,2,expected)
        e={k:v for k,v in expected if v};q=dict(r.relation)
        assert set(e)==set(q)
        assert all(q[k]*e[(2,0,0)]==e[k]*q[(2,0,0)] for k in e)
        assert c.verify_polynomial_relation_dev(p,2,r.relation)
        for x in ((0,0),(1,2),(-3,1),(F(2,3),F(-7,5))):
            assert evalp(r.relation,[evalp(t,x) for t in p])==0
