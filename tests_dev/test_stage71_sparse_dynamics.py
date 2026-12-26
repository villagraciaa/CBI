from fractions import Fraction as Q
from random import Random
from math import comb
import pytest
from certified_intervals import (sparse_ctmc_uniformization_dev,ctmc_uniformization_dev,
    offline_dynamic_connectivity_dev,distributed_dyadic_box_count_dev,dyadic_box_count_dev,
    nonlinear_radiative_heat_step_dev,iid_entropy_confidence_dev,shannon_entropy_counts_dev)
from test_stage71_persistent import run


def test_sparse_ctmc():
    r=Random(8101)
    for _ in range(80):
        n=r.randrange(1,7);e=[];a=[[Q(0) for j in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(n):
                if i!=j and r.randrange(3)==0:
                    for _ in range(r.randrange(1,3)):
                        z=Q(r.randrange(8),r.randrange(1,6));a[i][j]+=z;e.append((i,j,z))
        c=[r.randrange(1,10) for _ in range(n)];p=[Q(x,sum(c)) for x in c];t=Q(r.randrange(8),5)
        s=sparse_ctmc_uniformization_dev(p,e,t,edge_count=len(e),tolerance=Q(1,10**10))
        d=ctmc_uniformization_dev(a,p,t,tail_tolerance=Q(1,10**16))
        assert sum(s.lower)+s.mass_deficit==1 and s.mass_deficit<=Q(1,10**10)
        assert all(x<=b and y>=a for x,y,a,b in zip(s.lower,s.upper,d.lower,d.upper))
        assert all(0<=x<=y<=1 for x,y in zip(s.lower,s.upper))
    n=4096;e=[(i,(i+1)%n,1) for i in range(n)]
    s=sparse_ctmc_uniformization_dev([1]+[0]*(n-1),e,Q(1,10),edge_count=n,max_terms=128,max_rational_bits=2048)
    assert s.mass_deficit<=Q(1,10**12) and s.lower[0]>Q(9,10)
    with pytest.raises(ValueError):sparse_ctmc_uniformization_dev([1,0],[(0,1,1)],1,edge_count=1,grid_bits=8,tolerance=Q(1,10**10))
    with pytest.raises(ValueError):sparse_ctmc_uniformization_dev([1,0],[(0,0,1)],1,edge_count=1)
    with pytest.raises(ValueError):sparse_ctmc_uniformization_dev([1,0],[(0,1,1)],100,edge_count=1,max_terms=2)


def test_dynamic_connectivity():
    rng=Random(8102)
    for _ in range(120):
        n=rng.randrange(1,18);active=set();ops=[];ans=[];times=[]
        for t in range(rng.randrange(1,90)):
            u,v=rng.randrange(n),rng.randrange(n);e=tuple(sorted((u,v)))
            mode=rng.randrange(3)
            if u!=v and mode==0 and e not in active:active.add(e);ops.append(('add',u,v))
            elif u!=v and mode==1 and e in active:active.remove(e);ops.append(('remove',u,v))
            else:
                ops.append(('query',u,v));seen={u};todo=[u]
                while todo:
                    w=todo.pop()
                    for x,y in active:
                        z=y if x==w else x if y==w else None
                        if z is not None and z not in seen:seen.add(z);todo.append(z)
                ans.append(v in seen);times.append(t)
        r=offline_dynamic_connectivity_dev(n,ops,operation_count=len(ops));assert r.connected==tuple(ans) and r.query_times==tuple(times)
    n=10001;ops=[('add',i,i+1) for i in range(n-1)]+[('query',0,n-1),('remove',5000,5001),('query',0,n-1)]
    assert offline_dynamic_connectivity_dev(n,ops,operation_count=len(ops)).connected==(True,False)
    with pytest.raises(ValueError):offline_dynamic_connectivity_dev(2,[('remove',0,1)],operation_count=1)
    with pytest.raises(ValueError):offline_dynamic_connectivity_dev(2,[('add',0,1),('add',1,0)],operation_count=2)
    assert offline_dynamic_connectivity_dev(1,[],operation_count=0).connected==()


def test_distributed_box_count():
    rng=Random(8103)
    for _ in range(40):
        n=rng.randrange(1,35);d=rng.randrange(1,5);P=rng.randrange(1,6);a=[tuple(Q(rng.randrange(-12,13),rng.randrange(1,9)) for j in range(d)) for i in range(n)]
        a+=a[:5];lv=(0,1,3,6);ref=dyadic_box_count_dev(a,lv)
        out=run(P,lambda c:distributed_dyadic_box_count_dev(a[c.Get_rank()::P],lv,dimension=d,comm=c),alltoall=True)
        assert all(x==ref for x in out)
    assert distributed_dyadic_box_count_dev([(0,),(0,)],(0,1),dimension=1).counts==(1,1)


def test_nonlinear_heat():
    rng=Random(8104)
    for _ in range(100):
        n=rng.randrange(1,9);T=[Q(rng.randrange(20),5) for _ in range(n)];C=[Q(rng.randrange(1,10),3) for _ in range(n)];E=[(i,j,Q(rng.randrange(5),3),Q(rng.randrange(5),17)) for i in range(n) for j in range(i+1,n) if rng.randrange(2)]
        z=nonlinear_radiative_heat_step_dev(T,C,E,0,edge_count=len(E));h=(z.maximum_timestep or Q(1))*Q(rng.randrange(5),4)
        ans=T.copy()
        for i,j,g,s in E:
            q=h*(g*(T[i]-T[j])+s*(T[i]**4-T[j]**4));ans[i]-=q/C[i];ans[j]+=q/C[j]
        v=nonlinear_radiative_heat_step_dev(T,C,E,h,edge_count=len(E));assert v.temperatures==tuple(ans) and v.energy==sum(x*y for x,y in zip(T,C)) and min(v.temperatures)>=min(T) and max(v.temperatures)<=max(T)
    with pytest.raises(ValueError):nonlinear_radiative_heat_step_dev([1,2],[1,1],[(0,1,0,1)],1,edge_count=1)


def test_entropy_confidence():
    # Independently enumerate exact binomial probability of covering true entropy.
    # Nontrivial n=40, delta=1/4 for speed; all 41 possible observations.
    n=40;delta=Q(1,4);rs=[iid_entropy_confidence_dev([k,n-k],failure_probability=delta,bits=48) for k in range(n+1)]
    for q in range(11):
        p=Q(q,10);truth=shannon_entropy_counts_dev([q,10-q],bits=48);truth=type(truth).point(1,48) if q==5 else truth
        coverage=sum(Q(comb(n,k))*p**k*(1-p)**(n-k) for k,r in enumerate(rs) if r.enclosure.lo<=truth.lo and r.enclosure.hi>=truth.hi)
        assert coverage>=1-delta
    assert iid_entropy_confidence_dev([10]).enclosure.lower==0
    r=iid_entropy_confidence_dev([500000,500000],bits=64);assert r.enclosure.lower>Q(97,100) and r.enclosure.upper==1
    r=iid_entropy_confidence_dev([1,0,0],bits=64);assert r.enclosure.lower==0 and r.enclosure.upper>=Q(158,100)
    with pytest.raises(ValueError):iid_entropy_confidence_dev([1,2],failure_probability=0)


def test_real_mpi_box_count():
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('real MPI required')
    from mpi4py import MPI
    c=MPI.COMM_WORLD;a=[(Q(i,10),Q(j,10)) for i in range(-10,11) for j in range(10)]
    assert distributed_dyadic_box_count_dev(a[c.Get_rank()::c.Get_size()],(0,2,4),dimension=2,comm=c)==dyadic_box_count_dev(a,(0,2,4))


def test_distributed_sparse_ctmc():
    from certified_intervals import distributed_sparse_ctmc_dev
    rng=Random(8105)
    for _ in range(40):
        n=rng.randrange(1,12);P=rng.randrange(1,6);e=[]
        for i in range(n):
            for j in range(n):
                if i!=j and rng.randrange(6)==0:e.append((i,j,Q(rng.randrange(8),rng.randrange(1,8))))
        p=[rng.randrange(1,10) for i in range(n)];p=[Q(x,sum(p)) for x in p];t=Q(rng.randrange(4),3)
        ref=sparse_ctmc_uniformization_dev(p,e,t,edge_count=len(e));a=run(P,lambda c:distributed_sparse_ctmc_dev(n,p[c.Get_rank()::P],[z for z in e if z[0]%P==c.Get_rank()],t,edge_count=len(e),comm=c),alltoall=True)
        for j,z in enumerate(a):
            assert z.local_lower==ref.lower[j::P] and z.local_upper==ref.upper[j::P] and z.mass_deficit==ref.mass_deficit and z.terms==ref.terms
    assert distributed_sparse_ctmc_dev(1,[1],[],1,edge_count=0).local_lower==(1,)


def test_real_mpi_sparse_ctmc():
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('real MPI required')
    from mpi4py import MPI
    from certified_intervals import distributed_sparse_ctmc_dev
    c=MPI.COMM_WORLD;n=31;e=[(i,(i+1)%n,1) for i in range(n)];p=[1]+[0]*(n-1)
    r=distributed_sparse_ctmc_dev(n,p[c.Get_rank()::c.Get_size()],[z for z in e if z[0]%c.Get_size()==c.Get_rank()],1,edge_count=n,comm=c)
    assert r.local_lower==sparse_ctmc_uniformization_dev(p,e,1,edge_count=n).lower[c.Get_rank()::c.Get_size()]


def test_full_stokes():
    from certified_intervals import full_stokes_segment_dev,Interval
    from scipy.linalg import expm
    import numpy as np
    rng=Random(8106)
    for _ in range(80):
        a=Q(3);d=tuple(Q(rng.randrange(-3,4),4) for i in range(3));w=tuple(Q(rng.randrange(-5,6),3) for i in range(3));h=Q(rng.randrange(10),10);s=(Q(4),Q(1),Q(-1),Q(1));j=(Q(2),Q(1,2),Q(1,2),Q(0));r=full_stokes_segment_dev(s,j,a,d,w,h,tolerance=Q(1,10**10))
        A=np.zeros((5,5));A[:4,:4]=-float(a)*np.eye(4);A[0,1:4]=-np.array(d,dtype=float);A[1:4,0]=-np.array(d,dtype=float);x,y,z=map(float,w);A[1:4,1:4]+=np.array([[0,-z,y],[z,0,-x],[-y,x,0]]);A[:4,4]=np.array(j,dtype=float)
        ref=(expm(float(h)*A)@np.array((*s,1),dtype=float))[:4]
        assert all(float(q.lower)-1e-13<=v<=float(q.upper)+1e-13 for q,v in zip(r.stokes,ref))
        assert r.truncation_bound<=Q(1,10**10)
    # Analytic dichroism eigenmode, exact rational zero-length and zero coefficients.
    r=full_stokes_segment_dev([1,1,0,0],[0]*4,2,[1,0,0],[0]*3,1)
    ref=Interval.point(-3,160).exp()
    assert all(z.lower<=ref.lower<=ref.upper<=z.upper for z in r.stokes[:2])
    r=full_stokes_segment_dev([2,1,0,0],[1,0,0,0],0,[0]*3,[0]*3,3);assert tuple(z.lower for z in r.stokes)==(5,1,0,0) and r.truncation_bound==0
    # Pure Faraday conversion rotates U toward V when omega points along Q.
    r=full_stokes_segment_dev([1,0,1,0],[0]*4,0,[0]*3,[1,0,0],1)
    x=Interval.point(1,160);assert r.stokes[2].lower<=x.cos().lower<=x.cos().upper<=r.stokes[2].upper and r.stokes[3].lower<=x.sin().lower<=x.sin().upper<=r.stokes[3].upper
    with pytest.raises(ValueError):full_stokes_segment_dev([1,2,0,0],[0]*4,1,[0]*3,[0]*3,1)
    with pytest.raises(ValueError):full_stokes_segment_dev([1,0,0,0],[0]*4,1,[2,0,0],[0]*3,1)
