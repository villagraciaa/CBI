from dataclasses import replace
from fractions import Fraction as F
import random
import pytest
import certified_intervals.stage73_trust_region_dev as tr
from certified_intervals.stage73_trust_region_dev import certify_trust_region_dev as cert, verify_trust_region_dev as verify


def test_exact_one_dimensional_oracle():
    count=0
    for h in (-4,-1,0,1,4):
        for g in (-3,-1,0,1,3):
            for r in (F(0),F(1,2),F(2)):
                c=F(3,7);xs=[-r,r]
                if h>0 and abs(F(-g,h))<=r:xs.append(F(-g,h))
                exact=min(c+g*x+h*x*x/2 for x in xs)
                p=cert([[h]],[g],r,constant=c,tolerance=F(1,10**7),max_iterations=36)
                assert verify([[h]],[g],r,p,constant=c)
                assert p.bounds[0]<=exact<=p.bounds[1]
                assert p.status=='TOLERANCE'
                count+=1
    assert count==75


def test_constructed_kkt_oracles():
    rng=random.Random(143)
    for k in range(80):
        n=2+k%3;rank=k%(n+1);a=[[rng.randrange(-3,4) for _ in range(n)] for _ in range(rank)]
        A=[[sum(row[i]*row[j] for row in a) for j in range(n)] for i in range(n)]
        lam=F(k%5,3);x=tuple([F(3,5),F(4,5)]+[F(0)]*(n-2));r=F(1) if lam else F(2)
        g=[-sum(row[j]*x[j] for j in range(n)) for row in A];h=[[A[i][j]-(lam if i==j else 0) for j in range(n)] for i in range(n)]
        # Independent KKT identity: q(y)-q(x) = ||B(y-x)||^2/2 + lambda*(||x||^2-||y||^2)/2.
        exact=sum(g[i]*x[i] for i in range(n))+sum(x[i]*h[i][j]*x[j] for i in range(n) for j in range(n))/2
        p=cert(h,g,r,multiplier=lam,tolerance=F(1,10**10));assert verify(h,g,r,p)
        assert p.bounds[0]==exact<=p.bounds[1] and p.status=='TOLERANCE'


def test_hard_cases_and_irrational_boundary():
    for h,g,r,lam,exact in [([[-2,0],[0,2]],[0,-3],F(5,4),2,F(-43,16)),([[0,1],[1,0]],[0,0],1,1,F(-1,2)),([[-2,0],[0,-2]],[0,0],1,2,F(-1))]:
        p=cert(h,g,r,multiplier=lam,tolerance=F(1,10**10));assert verify(h,g,r,p);assert p.bounds[0]==exact<=p.bounds[1];assert p.status=='TOLERANCE'
    # Non-rational negative eigenvalue, no supplied multiplier.
    h=[[-1,1],[1,1]];g=[0,0];p=cert(h,g,1,tolerance=F(1,10**7));assert verify(h,g,1,p);assert p.status=='TOLERANCE'
    # -sqrt(2)/2 enclosed via exact squared comparisons, no floating oracle.
    assert p.bounds[0]<0 and p.bounds[1]<0 and 2*p.bounds[0]**2>=1>=2*p.bounds[1]**2


def test_independent_checker_and_tamper(monkeypatch):
    h=[[2,0],[0,4]];g=[-3,-4];p=cert(h,g,1,tolerance=F(1,10**8));assert p.status=='TOLERANCE'
    def fail(*a,**kw):raise AssertionError('search forbidden')
    for name in ('_ldl','_dual_solve','_boundary','certify_trust_region_dev') :monkeypatch.setattr(tr,name,fail)
    assert verify(h,g,1,p)
    for q in (replace(p,multiplier=-1),replace(p,diagonal=(-1,1)),replace(p,dual_point=(0,0)),replace(p,witness=(2,0)),replace(p,bounds=(0,0)),replace(p,factor=((1,1),(0,1))),replace(p,status='LIMIT')):assert not verify(h,g,1,q)


def test_limits_and_validation():
    p=cert([[2,0],[0,4]],[-3,-4],1,max_iterations=1,tolerance=0);assert p.status=='LIMIT' and verify([[2,0],[0,4]],[-3,-4],1,p)
    for h,g,r in [([[1,2],[0,1]],[0,0],1),([[1]],[0],-1),([[1.0]],[0],1),([[True]],[0],1)]:
        with pytest.raises((ValueError,TypeError)):cert(h,g,r)
    with pytest.raises(MemoryError):cert([[1]],[0],1,memory_cap=1)
    with pytest.raises(ValueError):cert([[1]],[0],1,max_work=1)

    with pytest.raises(ValueError):cert([[1]],[0],0,multiplier=-1)
