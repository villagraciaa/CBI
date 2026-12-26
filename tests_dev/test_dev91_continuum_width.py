from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations
from random import Random
import pytest
from certified_intervals import (GraphCSRDEV,exact_treewidth_dev,certify_small_width_dev,verify_small_width_dev,periodic_fourier_heat_dev)

def graph(n,edges):return GraphCSRDEV(n,edges,edge_count=len(edges),directed=False)

def test_small_width_random():
    rng=Random(9101)
    for _ in range(150):
        n=rng.randrange(0,10);e=[(i,j) for i,j in combinations(range(n),2) if rng.random()<.4];g=graph(n,e)
        w=exact_treewidth_dev(g).width
        for k in range(3):
            z=certify_small_width_dev(g,k);assert (z.status=='YES')==(w<=k)
            assert verify_small_width_dev(g,z)
            assert not verify_small_width_dev(g,replace(z,status='NO' if z.status=='YES' else 'YES'))
            assert not verify_small_width_dev(g,replace(z,residual_vertices=z.residual_vertices+1))

def test_large_width_certificates():
    n=30001;g=graph(n,[(i,(i+1)%n) for i in range(n)])
    z=certify_small_width_dev(g);assert z.status=='YES' and verify_small_width_dev(g,z)
    z=certify_small_width_dev(g,1);assert z.status=='NO' and verify_small_width_dev(g,z)
    # Subdivide K4 edges with arbitrarily long paths. Residual K4 minor proves NO.
    e=[];v=4
    for a,b in combinations(range(4),2):
        prev=a
        for _ in range(1000):e.append((prev,v));prev=v;v+=1
        e.append((prev,b))
    g=graph(v,e);z=certify_small_width_dev(g);assert z.status=='NO' and z.residual_vertices==4 and verify_small_width_dev(g,z)
    assert not verify_small_width_dev(g,replace(z,order=z.order+(0,)))
    with pytest.raises(ValueError):certify_small_width_dev(g,3)
    with pytest.raises(MemoryError):certify_small_width_dev(g,max_workspace_bytes=100)
    with pytest.raises(ValueError):certify_small_width_dev(g,max_work=1)

def test_heat_analytic_and_tail():
    z=periodic_fourier_heat_dev(3,[(1,2,1)],(0,F(1,4),F(1,2),F(3,4),1),0,1,1)
    assert [x.midpoint for x in z.values]==[5,4,1,2,5]
    assert z.mean.contains(3) and z.l2_mean_square.contains(F(23,2))
    assert all(x.width==0 for x in z.values)
    q=periodic_fourier_heat_dev(3,[(1,2,1)],(0,F(1,4)),0,1,1,initial_tail_bound=F(1,10))
    assert q.values[0].contains(F(51,10)) and q.values[0].contains(F(49,10))
    assert q.mean.contains(F(31,10)) and q.l2_mean_square.contains(F(1211,100)) # actual shifted-mean energy 12.11
    z=periodic_fourier_heat_dev(0,[(2**31-1,1,0)],(0,),10**50,1,1)
    assert z.values[0].lower==0 and z.values[0].upper<=F(1,2**128)
    with pytest.raises(ValueError):periodic_fourier_heat_dev(0,[(1,1,0),(1,0,1)],(0,),0,1,1)
    with pytest.raises(ValueError):periodic_fourier_heat_dev(0,[],(0,),1,-1,1)
    with pytest.raises(ValueError):periodic_fourier_heat_dev(0,[],(0,),1,1,0)
    with pytest.raises(ValueError):periodic_fourier_heat_dev(0,[],(0,),1,1,1,max_work=1)

def test_heat_high_precision():
    import mpmath as mp
    rng=Random(9102)
    with mp.workdps(80):
        f=lambda x:mp.mpf(x.numerator)/x.denominator if isinstance(x,F) else mp.mpf(x)
        for _ in range(24):
            a0=F(rng.randrange(-5,6),3);modes=[(k,F(rng.randrange(-9,10),7),F(rng.randrange(-9,10),11)) for k in range(1,4)]
            t=F(rng.randrange(1,20),100);alpha=F(1,7);L=F(5,3);pos=[F(rng.randrange(-20,20),13) for _ in range(4)]
            z=periodic_fourier_heat_dev(a0,modes,pos,t,alpha,L,bits=96)
            energy=f(a0)**2
            for k,a,b in modes:energy+=(f(a)**2+f(b)**2)*mp.exp(-8*mp.pi**2*k*k*f(alpha*t/L**2))/2
            assert f(z.l2_mean_square.lower)<=energy<=f(z.l2_mean_square.upper)
            for x,y in zip(pos,z.values):
                v=f(a0)+sum(mp.exp(-4*mp.pi**2*k*k*f(alpha*t/L**2))*(f(a)*mp.cos(2*mp.pi*k*f(x/L))+f(b)*mp.sin(2*mp.pi*k*f(x/L))) for k,a,b in modes)
                assert f(y.lower)<=v<=f(y.upper) and y.width<F(1,2**80)
