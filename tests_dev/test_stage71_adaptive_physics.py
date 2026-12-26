from fractions import Fraction as F
from random import Random
import pytest
from certified_intervals import (split_sparse_ctmc_dev, sparse_ctmc_uniformization_dev,
    implicit_radiative_heat_dev, affine_stokes_segment_dev, full_stokes_segment_dev,
    stationary_markov_entropy_confidence_dev, iid_entropy_confidence_dev,
    shannon_entropy_counts_dev, Interval)


def test_split_ctmc():
    rng=Random(8201)
    for _ in range(40):
        a,b=rng.randrange(1,9),rng.randrange(1,9);t=F(rng.randrange(1,20),4)
        e=[(0,1,a),(1,0,b)]
        z=split_sparse_ctmc_dev([1,0],e,t,edge_count=2,max_segment_lambda=2,tolerance=F(1,10**10))
        ref=sparse_ctmc_uniformization_dev([1,0],e,t,edge_count=2,grid_bits=96,tolerance=F(1,10**15))
        assert all(l<=u2 and u>=l2 for l,u,l2,u2 in zip(z.lower,z.upper,ref.lower,ref.upper))
        assert sum(z.lower)+z.mass_deficit==1 and z.mass_deficit<=F(1,10**10)
    z=split_sparse_ctmc_dev([1,0],[(0,1,1),(1,0,1)],1000,edge_count=2)
    assert z.segments==125 and z.lower[0]<F(1,2)<z.upper[0]
    assert z.mass_deficit<=F(1,10**12)
    assert split_sparse_ctmc_dev([1],[],100,edge_count=0).lower==(1,)
    with pytest.raises(ValueError):split_sparse_ctmc_dev([1,0],[(0,1,1)],1000,edge_count=1,max_segments=2)


def test_implicit_heat():
    rng=Random(8202)
    # Exact one-dimensional root: two equal heat capacities; U1+U2=T1+T2.
    # Compare residual signs independently on intersection with conservation line.
    for _ in range(60):
        x,y=sorted([F(rng.randrange(8),4),F(rng.randrange(8),4)])
        g,s,h=F(rng.randrange(5),4),F(rng.randrange(3),16),F(rng.randrange(1,5),4)
        z=implicit_radiative_heat_dev([x,y],[1,1],[(0,1,g,s)],h,edge_count=1,tolerance=F(1,10**8),grid_bits=40)
        L=max(z.lower[0],x+y-z.upper[1]);U=min(z.upper[0],x+y-z.lower[1])
        f=lambda v: v-x+h*(g*(2*v-x-y)+s*(v**4-(x+y-v)**4))
        assert L<=U and f(L)<=0<=f(U) and z.maximum_width<=F(1,10**8)
    # Inherited explicit method would reject this step; implicit accepted.
    z=implicit_radiative_heat_dev([0,2],[1,1],[(0,1,1,F(1,16))],5,edge_count=1,grid_bits=48)
    assert z.lower[0]>F(8,10) and z.upper[0]<1
    with pytest.raises(ValueError):implicit_radiative_heat_dev([0,2],[1,1],[(0,1,1,1)],10,edge_count=1,max_sweeps=1)
    assert implicit_radiative_heat_dev([2,2],[1,3],[(0,1,1,1)],100,edge_count=1).lower==(2,2)


def test_affine_stokes():
    import numpy as np
    from scipy.integrate import solve_ivp
    rng=Random(8203)
    for _ in range(40):
        s=(2,F(1,4),F(1,5),F(1,6));j0=(1,0,0,0);j1=(2,F(1,4),0,0)
        d0=tuple(F(rng.randrange(-2,3),16) for _ in range(3));d1=tuple(F(rng.randrange(-2,3),16) for _ in range(3))
        w0=tuple(F(rng.randrange(-3,4),4) for _ in range(3));w1=tuple(F(rng.randrange(-3,4),4) for _ in range(3));a0=F(1,2);a1=F(3,4);h=F(rng.randrange(1,5),4)
        v=affine_stokes_segment_dev(s,j0,j1,a0,a1,d0,d1,w0,w1,h,tolerance=F(1,10**10))
        def rhs(x,y):
            interp=lambda u,v:(1-x)*np.asarray(u,dtype=float)+x*np.asarray(v,dtype=float)
            j,d,w=interp(j0,j1),interp(d0,d1),interp(w0,w1);a=float(a0)*(1-x)+float(a1)*x
            return float(h)*np.r_[j[0]-a*y[0]-d@y[1:],j[1:]-a*y[1:]-d*y[0]+np.cross(w,y[1:])]
        ref=solve_ivp(rhs,(0,1),np.asarray(s,dtype=float),rtol=1e-12,atol=1e-13,method='DOP853').y[:,-1]
        assert all(float(i.lower)-2e-12<=x<=float(i.upper)+2e-12 for i,x in zip(v.stokes,ref))
    z=affine_stokes_segment_dev((0,0,0,0),(0,0,0,0),(2,0,0,0),0,0,(0,0,0),(0,0,0),(0,0,0),(0,0,0),3)
    assert z.stokes[0].lower==z.stokes[0].upper==3
    x=affine_stokes_segment_dev((2,1,0,0),(0,0,0,0),(0,0,0,0),1,1,(0,0,0),(0,0,0),(0,0,1),(0,0,1),1)
    y=full_stokes_segment_dev((2,1,0,0),(0,0,0,0),1,(0,0,0),(0,0,1),1)
    assert all(a.lower<=b.upper and a.upper>=b.lower for a,b in zip(x.stokes,y.stokes))


def test_markov_entropy():
    # Exact distribution of occupation counts by DP, stationary initial law.
    N=80;delta=F(1,4)
    for a,b in ((1,1),(1,2),(2,1),(2,3),(4,1),(0,1)):
        den=5;P=((F(den-a,den),F(a,den)),(F(b,den),F(den-b,den)))
        pi=(F(b,a+b),F(a,a+b));d={(1,0):pi[0],(0,1):pi[1]}
        for _ in range(N-1):
            e={}
            for (k,i),p in d.items():
                for j in range(2):
                    key=(k+(j==0),j);e[key]=e.get(key,F(0))+p*P[i][j]
            d=e
        truth=Interval.point(1,48) if a==b else shannon_entropy_counts_dev([b,a],bits=48)
        covered=F(0)
        for k in range(N+1):
            z=stationary_markov_entropy_confidence_dev([k,N-k],[[den-a,a],[b,den-b]],failure_probability=delta,bits=48)
            if z.entropy.enclosure.lo<=truth.lo and z.entropy.enclosure.hi>=truth.hi:covered+=d.get((k,0),0)+d.get((k,1),0)
        assert covered>=1-delta
    x=stationary_markov_entropy_confidence_dev([50,50],[[1,1],[1,1]],bits=48)
    assert x.contraction==0 and x.entropy==iid_entropy_confidence_dev([50,50],bits=48)
    assert stationary_markov_entropy_confidence_dev([50,50],[[1,0],[0,1]]).entropy.tv_radius==1


def test_distributed_split_ctmc():
    from certified_intervals import distributed_split_sparse_ctmc_dev
    from test_stage71_persistent import run
    rng=Random(8204)
    for _ in range(25):
        n=rng.randrange(1,7);P=rng.randrange(1,5);e=[(u,v,rng.randrange(1,8)) for u in range(n) for v in range(n) if u!=v and rng.randrange(3)==0];p=[F(1,n)]*n;t=F(rng.randrange(1,8),2)
        kw=dict(edge_count=len(e),max_segment_lambda=2,tolerance=F(1,10**10))
        ref=split_sparse_ctmc_dev(p,e,t,**kw)
        out=run(P,lambda c:distributed_split_sparse_ctmc_dev(n,p[c.Get_rank()::P],[x for x in e if x[0]%P==c.Get_rank()],t,comm=c,**kw),alltoall=True)
        for r in out:
            assert r.local_lower==ref.lower[r.rank::P] and r.local_upper==ref.upper[r.rank::P] and r.mass_deficit==ref.mass_deficit


def test_online_connectivity():
    from certified_intervals import OnlineConnectivityDEV
    rng=Random(8205)
    for _ in range(80):
        n=rng.randrange(1,22);g=OnlineConnectivityDEV(n,max_edges=n*n);E=set()
        for _ in range(120):
            a,b=rng.randrange(n),rng.randrange(n);key=tuple(sorted((a,b)))
            if a!=b and rng.randrange(2):
                if key in E:g.remove(a,b);E.remove(key)
                else:g.add(a,b);E.add(key)
            else:
                adj=[[] for i in range(n)]
                for x,y in E:adj[x].append(y);adj[y].append(x)
                seen={a};todo=[a]
                while todo:
                    for y in adj[todo.pop()]:
                        if y not in seen:seen.add(y);todo.append(y)
                assert g.connected(a,b)==(b in seen)
            assert g.edge_count==len(E)
        # Validate all connectivity and component count with independent DSU.
        label=list(range(n))
        for a,b in E:
            u,v=label[a],label[b];label=[u if x==v else x for x in label]
        assert g.component_count==len(set(label))
        assert all(g.connected(a,b)==(label[a]==label[b]) for a in range(n) for b in range(n))
    n=10001;g=OnlineConnectivityDEV(n,max_edges=n)
    for i in range(n-1):g.add(i,i+1)
    g.add(0,n-1);g.remove(5000,5001);assert g.connected(0,n-1);g.remove(0,n-1);assert not g.connected(0,n-1)
    g=OnlineConnectivityDEV(3,max_edges=3,max_work=1);g.add(0,1)
    with pytest.raises(ValueError):g.remove(0,1)
    assert g.connected(0,1) and g.edge_count==1


def test_distributed_hypergraph():
    from certified_intervals import (distributed_weighted_hypergraph_shortest_dev,verify_distributed_weighted_hypergraph_dev,weighted_hypergraph_shortest_dev)
    from test_stage71_persistent import run
    from dataclasses import replace
    rng=Random(8206)
    for _ in range(45):
        n=rng.randrange(1,12);P=rng.randrange(1,6);roots=[v for v in range(n) if rng.randrange(4)==0]
        E=[(tuple(rng.sample(range(n),rng.randrange(min(n,3)+1))),rng.randrange(n),rng.randrange(8)) for _ in range(rng.randrange(22))]
        indexed=[(i,*e) for i,e in enumerate(E)];kw=dict(edge_count=len(E),max_incidence=100)
        ref=weighted_hypergraph_shortest_dev(n,E,roots,**kw)
        def task(c):
            local=indexed[c.Get_rank()::P];r=distributed_weighted_hypergraph_shortest_dev(n,local,roots,comm=c,**kw)
            return r,verify_distributed_weighted_hypergraph_dev(n,local,roots,r,comm=c,**kw)
        assert all(r==ref and ok for r,ok in run(P,task))
    E=[(0,(),0,1),(1,(0,),1,2)];r=distributed_weighted_hypergraph_shortest_dev(2,E,[],edge_count=2,max_incidence=2)
    assert not verify_distributed_weighted_hypergraph_dev(2,E,[],replace(r,costs=(1,4)),edge_count=2,max_incidence=2)
    with pytest.raises(ValueError):distributed_weighted_hypergraph_shortest_dev(2,E[::-1],[],edge_count=2,max_incidence=2)


def test_nonlinear_heat_residual_certificate():
    from certified_intervals import certify_implicit_radiative_heat_candidate_dev
    rng=Random(8207)
    for _ in range(60):
        x,y=sorted([F(rng.randrange(9),4),F(rng.randrange(9),4)]);g=F(rng.randrange(4),4);s=F(rng.randrange(4),32);h=F(rng.randrange(5),4);e=[(0,1,g,s)]
        a=implicit_radiative_heat_dev([x,y],[1,1],e,h,edge_count=1,tolerance=F(1,10**8),grid_bits=40)
        v=[(u+l)/2 for l,u in zip(a.lower,a.upper)];z=certify_implicit_radiative_heat_candidate_dev([x,y],[1,1],e,h,v,edge_count=1)
        assert all(l<=u2 and u>=l2 for l,u,l2,u2 in zip(z.lower,z.upper,a.lower,a.upper));assert z.weighted_l1_error==sum(map(abs,z.residual))
        # Also certify a deliberately inaccurate proposal outside the physical initial range.
        z=certify_implicit_radiative_heat_candidate_dev([x,y],[1,1],e,h,[3,4],edge_count=1)
        assert all(l<=u2 and u>=l2 for l,u,l2,u2 in zip(z.lower,z.upper,a.lower,a.upper))
    z=certify_implicit_radiative_heat_candidate_dev([1,1],[1,1],[(0,1,1,1)],100,[1,1],edge_count=1)
    assert z.weighted_l1_error==0 and z.lower==z.upper==(1,1)


def test_real_mpi_dev82():
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('MPI launch required')
    from mpi4py import MPI
    from certified_intervals import distributed_split_sparse_ctmc_dev,distributed_weighted_hypergraph_shortest_dev,verify_distributed_weighted_hypergraph_dev
    c=MPI.COMM_WORLD;rank=c.Get_rank();P=c.Get_size();e=[(0,1,2),(1,0,3)];p=[1,0]
    a=distributed_split_sparse_ctmc_dev(2,p[rank::P],[x for x in e if x[0]%P==rank],100,edge_count=2,comm=c)
    r=split_sparse_ctmc_dev(p,e,100,edge_count=2);assert a.local_lower==r.lower[rank::P]
    E=[(0,(),0,1),(1,(0,),1,2)];loc=E[rank::P]
    z=distributed_weighted_hypergraph_shortest_dev(2,loc,[],edge_count=2,comm=c,max_incidence=2);assert z.costs==(1,3)
    assert verify_distributed_weighted_hypergraph_dev(2,loc,[],z,edge_count=2,comm=c,max_incidence=2)
