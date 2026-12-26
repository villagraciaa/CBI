from fractions import Fraction as F
from itertools import combinations, product
from dataclasses import replace
from random import Random
import pytest
from certified_intervals import haar_multiscale_dev as haar, verify_haar_multiscale_dev as verify


def oracle(x,k):
    n=len(x);x=tuple(map(F,x));mean=sum(x)/n
    # Explicit orthogonal basis projection; no integer lifting or prefix tree.
    v=[mean]*n;terms=[];energy=[]
    for j in range(1,n.bit_length()):
        w=1<<j;h=w//2;es=F(0)
        for i in range(0,n,w):
            d=sum(x[i:i+h])-sum(x[i+h:i+w]);e=d*d/w
            terms.append((e,i,w,d/w));es+=e
        energy.append(es)
    idx=sorted(range(n-1),key=lambda i:(-terms[i][0],i))[:k]
    for i in idx:
        _,b,w,z=terms[i];h=w//2
        for t in range(b,b+w):v[t]+=z if t<b+h else -z
    return tuple(v),tuple(energy),tuple(sorted(idx)),sum((a-b)**2 for a,b in zip(x,v)),max(abs(a-b) for a,b in zip(x,v))


def test_exhaustive_optimality():
    cases=0
    for x in product((-1,0,1),repeat=4):
        for k in range(4):
            r=haar(x,k);assert verify(x,r)
            v,e,idx,e2,inf=oracle(x,k)
            assert (r.approximation,r.scale_energy,r.retained,r.squared_error,r.max_error)==(v,e,idx,e2,inf)
            scores=[F(d*d,(1<<j)*r.denominator**2) for j,row in enumerate(r.details,1) for d in row]
            assert r.squared_error==min(sum(scores)-sum(scores[i] for i in s) for s in combinations(range(3),k))
            cases+=1
    assert cases==324


def test_random_exact_rational():
    rng=Random(130);cases=0
    for j in range(9):
        n=1<<j
        for _ in range(25):
            x=[F(rng.randrange(-100,101),rng.choice([1,2,3,5,7,11,13,32])) for i in range(n)]
            k=rng.randrange(n);r=haar(x,k);assert verify(x,r)
            assert (r.approximation,r.scale_energy,r.retained,r.squared_error,r.max_error)==oracle(x,k)
            assert r.mean_energy+sum(r.scale_energy)==sum(y*y for y in x)
            cases+=1
    assert cases==225


def test_scaling_and_sparse():
    n=8192;x=[3]*4096+[-1]*4096
    r=haar(x,1);assert verify(x,r);assert r.approximation==tuple(x) and r.squared_error==0
    assert r.retained==(n-2,) and r.scale_energy[-1]==4*n
    for k in (0,1,7):
        x=[F(1,3)]*8;r=haar(x,k);assert verify(x,r) and r.retained==tuple(range(k)) and r.squared_error==0
    x=[F((1<<255)-1,1<<255), F(-1,(1<<255)-19)];r=haar(x,1);assert verify(x,r) and r.approximation==tuple(x)


def test_limits_and_tamper():
    for x,k in [([],0),([1,2,3],0),([1],1),([1,2],-1),([1<<256],0),([F(1,1<<250),F(1,(1<<250)-1),F(1,(1<<250)-3),0],1)]:
        with pytest.raises(ValueError):haar(x,k)
    for x in ([True],[1.0]):
        with pytest.raises(TypeError):haar(x,0)
    with pytest.raises(MemoryError):haar([1,2],0,max_workspace_bytes=1)
    with pytest.raises(ValueError):haar([1,2],0,max_work=1)
    x=[1,4,2,9];r=haar(x,1)
    for bad in (replace(r,total=r.total+1),replace(r,denominator=True),replace(r,retained=(0,)),replace(r,retained=(1,1)),replace(r,squared_error=r.squared_error+1),replace(r,max_error=r.max_error+1),replace(r,scale_energy=(F(0),)),replace(r,details=((0,0),(0,))),replace(r,approximation=(F(0),)*4)):
        assert not verify(x,bad)
    assert not verify(x,None)
