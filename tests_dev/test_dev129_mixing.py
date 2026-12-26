from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from random import Random
import pytest
from certified_intervals import (multistep_markov_mixing_dev as mix,
    verify_multistep_markov_mixing_dev as verify, markov_mixing_bound_dev)


def mm(a,b):
    return tuple(tuple(sum((x*y for x,y in zip(r,c)),F(0)) for c in zip(*b)) for r in a)


def tv(a,b):
    return sum(abs(x-y) for x,y in zip(a,b))/2


def oracle(a,t,k,b,mu):
    n=len(a);p=tuple(tuple(F(x,sum(r)) for x in r) for r in a)
    q=tuple(tuple(F(int(i==j)) for j in range(n)) for i in range(n));powers=[q]
    for _ in range(max(t,k)):
        q=mm(q,p);powers.append(q)
    lengths=tuple(1<<j for j in range(k.bit_length()))
    tau=lambda m:max(tv(r,s) for r in m for s in m)
    c=tuple(tau(powers[l]) for l in lengths)
    dp=[F(1)]
    for i in range(1,t+1):
        dp.append(min(dp[i-l]*z for l,z in zip(lengths,c) if l<=i))
    r=mix(a,t,max_block=k,bits=b,stationary_counts=mu)
    assert r.contractions==c and r.block_lengths==lengths
    assert tau(powers[t])<=dp[t]<=r.tv_bound<=min(F(1),dp[t]+F(2*t,1<<b))
    assert r.unique_stationary==any(x<1 for x in c)
    if mu is not None:
        m=tuple(F(x,sum(mu)) for x in mu)
        errors=[min(F(1),tv(mm((m,),powers[l])[0],m)/(1-z)) for l,z in zip(lengths,c) if z<1]
        assert r.stationary_candidate_error==(min(errors) if errors else None)
    assert verify(a,r,stationary_counts=mu)


def test_exhaustive_two_state():
    rows=[x for x in product(range(4),repeat=2) if sum(x)]
    for i,(a,b) in enumerate(product(rows,repeat=2)):
        oracle((a,b),i%17,8,8+(i%5),[i+1,1])


def test_random_fraction_oracles():
    rng=Random(129)
    for _ in range(100):
        n=rng.randrange(1,6)
        a=[[rng.randrange(0,9) for _ in range(n)] for i in range(n)]
        for i,r in enumerate(a):
            if not sum(r):r[i]=1
        oracle(a,rng.randrange(0,25),rng.choice((1,2,4,8,16)),rng.choice((8,16,128)),[rng.randrange(1,20) for i in range(n)])


def test_scrambling_power_and_stationarity():
    a=[[1,1,0],[0,0,1],[1,0,0]]
    old=markov_mixing_bound_dev(a,32,stationary_counts=[1,1,1]);assert old.tv_bound==1 and old.stationary_candidate_error is None
    r=mix(a,32,stationary_counts=[1,1,1])
    assert r.contractions==(F(1),F(3,4),F(3,8),F(5,64))
    assert r.tv_bound==F(625,16777216) and r.stationary_candidate_error==F(45,236)
    assert F(1,6)<=r.stationary_candidate_error
    assert mix(a,32,stationary_counts=[2,1,1]).stationary_candidate_error==0
    # Reducible chain can contract toward unique absorbing class.
    assert mix([[1,1],[0,1]],8).unique_stationary
    for a in ([[1,0],[0,1]],[[0,1],[1,0]]):
        r=mix(a,4096,max_block=64,bits=8,stationary_counts=[1,1]);assert r.tv_bound==1 and not r.unique_stationary and r.stationary_candidate_error is None
    assert mix([[1]],0).tv_bound==1 and mix([[1]],1).tv_bound==0
    # Rounding floor is not zero; exact chain mixes but finite precision saturates.
    r=mix([[2,1],[1,2]],4096,bits=8);assert 0<r.tv_bound<=F(1,128)


def test_caps_and_tamper():
    a=[[1,1,0],[0,0,1],[1,0,0]];r=mix(a,16,stationary_counts=[1,1,1])
    for z in (replace(r,tv_bound=F(0)),replace(r,unique_stationary=1),replace(r,block_lengths=(True,2,4,8)),replace(r,contractions=(1,)+r.contractions[1:]),replace(r,stationary_candidate_error=F(0)),replace(r,block_lengths=())):
        assert not verify(a,z,stationary_counts=[1,1,1])
    assert not verify(a,r,stationary_counts=[2,1,1])
    with pytest.raises(ValueError):mix(a,16,max_block=3)
    with pytest.raises(ValueError):mix(a,16,max_power_bits=3)
    with pytest.raises(ValueError):mix(a,16,max_work=100)
    with pytest.raises(MemoryError):mix(a,16,max_workspace_bytes=1000)
    with pytest.raises(ValueError):mix([[0,0],[1,1]],16)
    with pytest.raises(TypeError):mix([[True,1],[1,1]],16)
    with pytest.raises(ValueError):mix(a,16,stationary_counts=[0,0,0])
