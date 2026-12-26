from dataclasses import replace
from itertools import permutations,product
from random import Random
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import pytest
from certified_intervals.stage71_optimization_dev import *
from certified_intervals import solve_sat_dev,verify_sat_assignment_dev,verify_unsat_proof_dev


def test_assignment_exhaustive():
    rng=Random(741)
    for n in range(7):
        for _ in range(12):
            a=[[rng.randrange(-20,21) for j in range(n)] for i in range(n)]
            r=exact_assignment_dev(a)
            assert verify_assignment_dev(a,r)
            assert r.cost==min(sum(a[i][j] for i,j in enumerate(p)) for p in permutations(range(n)))
            assert not verify_assignment_dev(a,replace(r,cost=r.cost+1))
    with pytest.raises(ValueError):exact_assignment_dev([[1,2]])
    with pytest.raises(ValueError):exact_assignment_dev([[0]*5]*5,max_work=10)


def test_flow_exhaustive():
    rng=Random(742);feasible=0;infeasible=0
    for _ in range(100):
        n=rng.randrange(2,5);d=rng.randrange(3);a=[]
        for j in range(rng.randrange(1,8)):
            u,v=rng.sample(range(n),2);a.append((u,v,rng.randrange(3),rng.randrange(-4,5)))
        opts=[]
        for f in product(*(range(k+1) for u,v,k,c in a)):
            b=[0]*n
            for x,(u,v,k,c) in zip(f,a):b[u]+=x;b[v]-=x
            if b==[d]+[0]*(n-2)+[-d]:opts.append(sum(x*e[3] for x,e in zip(f,a)))
        if not opts:
            with pytest.raises(ValueError,match='infeasible'):exact_min_cost_flow_dev(n,a,0,n-1,d)
            infeasible+=1;continue
        r=exact_min_cost_flow_dev(n,a,0,n-1,d);assert verify_min_cost_flow_dev(n,a,0,n-1,d,r);assert r.cost==min(opts)
        assert not verify_min_cost_flow_dev(n,a,0,n-1,d,replace(r,cost=r.cost+1));feasible+=1
    assert feasible and infeasible
    a=[(0,1,3,-4),(1,0,2,1)]
    r=exact_min_cost_flow_dev(2,a,0,1,0);assert r.flows==(2,2) and r.cost==-6
    assert verify_min_cost_flow_dev(2,a,0,1,0,r)


def test_knapsack_exhaustive():
    rng=Random(743)
    for _ in range(100):
        n=rng.randrange(11);w=[rng.randrange(8) for i in range(n)];v=[rng.randrange(-4,15) for i in range(n)];C=rng.randrange(20)
        r=exact_knapsack_dev(w,v,C);assert verify_knapsack_dev(w,v,C,r)
        assert r.value==max(sum(v[i] for i in range(n) if mask>>i&1) for mask in range(1<<n) if sum(w[i] for i in range(n) if mask>>i&1)<=C)
        assert not verify_knapsack_dev(w,v,C,replace(r,value=r.value+1))
    with pytest.raises(MemoryError):exact_knapsack_dev([1],[1],1000,max_workspace_bytes=100)


def test_tours_exhaustive():
    rng=Random(744)
    for n in range(1,8):
        for _ in range(5):
            a=[[rng.randrange(-10,11) for j in range(n)] for i in range(n)]
            r=exact_hamiltonian_tour_dev(a);assert verify_hamiltonian_tour_dev(a,r)
            assert r.cost==(0 if n==1 else min(sum(a[u][v] for u,v in zip((0,*p),(*p,0))) for p in permutations(range(1,n))))
            assert not verify_hamiltonian_tour_dev(a,replace(r,cost=r.cost+1))


def test_csp_encoding_exhaustive():
    rng=Random(745)
    for _ in range(40):
        sizes=[rng.randrange(1,4) for _ in range(3)];forbidden=[(i,a,j,b) for i in range(3) for j in range(i+1,3) for a in range(sizes[i]) for b in range(sizes[j]) if rng.random()<.5]
        c=finite_domain_cnf_dev(sizes,forbidden);r=solve_sat_dev(c)
        feasible=any(all(x[i]!=a or x[j]!=b for i,a,j,b in forbidden) for x in product(*(range(d) for d in sizes)))
        if feasible:assert verify_sat_assignment_dev(c,r.assignment)
        else:assert verify_unsat_proof_dev(c,r.proof)


def test_entropy():
    from fractions import Fraction
    for q in (2,3,8,64):
        a=renyi_integer_entropy_counts_dev([1,1,1,1],q);assert a.lo<=2*(1<<a.bits)<=a.hi
    a=permutation_entropy_dev([0,1,0,1,0],2);assert a.lo<=(1<<a.bits)<=a.hi
    b=permutation_entropy_dev([1,1,1,1],2);assert b.lo<=0<=b.hi
    with pytest.raises(ValueError):permutation_entropy_dev([1,2],3)


class _Group:
    def __init__(self,size):self.size=size;self.b=Barrier(size,timeout=15);self.data=[None]*size
    def comm(self,rank):
        g=self
        class Comm:
            def Get_rank(self):return rank
            def Get_size(self):return g.size
            def allgather(self,x):
                g.data[rank]=x;g.b.wait();r=list(g.data);g.b.wait();return r
        return Comm()


def test_partitioned_matching_simulated_collectives():
    from certified_intervals import bipartite_matching_dev,verify_bipartite_matching_dev
    rng=Random(746)
    for _ in range(24):
        nl=rng.randrange(8);nr=rng.randrange(8);a=[(u,v) for u in range(nl) for v in range(nr) if rng.random()<.5];p=rng.randrange(1,5);g=_Group(p)
        def worker(rank):
            c=g.comm(rank);local=[(u,v) for u,v in a if u%p==rank]
            r=distributed_bipartite_matching_dev(nl,nr,local,comm=c);assert verify_distributed_bipartite_matching_dev(nl,nr,local,r,comm=c)
            return r
        with ThreadPoolExecutor(max_workers=p) as pool:rs=list(pool.map(worker,range(p)))
        assert all(x==rs[0] for x in rs);assert verify_bipartite_matching_dev(nl,nr,a,rs[0]);assert len(rs[0].matching)==len(bipartite_matching_dev(nl,nr,a).matching)


def test_real_mpi_matching():
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('MPI launch required')
    from mpi4py import MPI
    c=MPI.COMM_WORLD;rank=c.Get_rank();p=c.Get_size();edges=[(u,v) for u in range(9) for v in range(8) if (u+2*v)%3!=0 and u%p==rank]
    r=distributed_bipartite_matching_dev(9,8,edges,comm=c);assert len(r.matching)==8 and verify_distributed_bipartite_matching_dev(9,8,edges,r,comm=c)


def test_set_cover_exhaustive():
    rng=Random(747)
    for _ in range(80):
        n=rng.randrange(7);m=rng.randrange(9);a=[rng.randrange(1<<n) for i in range(m)];c=[rng.randrange(10) for i in range(m)];opts=[]
        for mask in range(1<<m):
            union=0;cost=0
            for i in range(m):
                if mask>>i&1:union|=a[i];cost+=c[i]
            if union==(1<<n)-1:opts.append(cost)
        if not opts:
            with pytest.raises(ValueError,match='not coverable'):exact_set_cover_dev(n,a,c)
        else:
            r=exact_set_cover_dev(n,a,c);assert r.cost==min(opts) and verify_set_cover_dev(n,a,c,r)
            assert not verify_set_cover_dev(n,a,c,replace(r,cost=r.cost+1))


def test_distributed_assignment_simulated():
    rng=Random(748)
    for _ in range(12):
        n=rng.randrange(7);a=[[rng.randrange(-20,21) for j in range(n)] for i in range(n)];r=exact_assignment_dev(a);p=rng.randrange(1,5);g=_Group(p)
        def worker(rank):
            c=g.comm(rank);local=[(i,a[i]) for i in range(rank,n,p)]
            assert verify_distributed_assignment_dev(n,local,r,comm=c)
            assert not verify_distributed_assignment_dev(n,local,replace(r,cost=r.cost+1),comm=c)
        with ThreadPoolExecutor(max_workers=p) as pool:list(pool.map(worker,range(p)))


def test_sample_entropy():
    from fractions import Fraction
    for scale in (1,2,3):
        a=sample_entropy_dev([2]*18,2,Fraction(0),scale=scale);assert a.lo<=0<=a.hi
    # There are three common length-1 templates, all equal; only one pair extends equally.
    a=sample_entropy_dev([0,0,0,1],1,0);b=Interval.point(3,a.bits).log2();assert a.lo==b.lo and a.hi==b.hi
    with pytest.raises(ValueError,match='zero extended'):sample_entropy_dev([0,0,1],1,0)
