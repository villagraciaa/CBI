from random import Random
from itertools import permutations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from fractions import Fraction
import pytest
from certified_intervals import (CNFDEV,solve_watched_cdcl_dev,solve_cdcl_dev,verify_cdcl_dev,distributed_knapsack_dev,verify_knapsack_dev,GraphCSRDEV,exact_treewidth_dev,verify_exact_treewidth_dev,verify_elimination_width_dev,dyadic_box_count_dev)
from test_stage71_optimization import _Group


def test_watched_cdcl_exhaustive():
    rng=Random(760)
    for i in range(800):
        n=rng.randrange(1,10) if i>=400 else rng.randrange(9)
        clauses=[tuple(rng.choice([-1,1])*rng.randrange(1,n+1) for j in range(3 if i>=400 else rng.randrange(6))) if n else () for _ in range(rng.randrange(35))]
        c=CNFDEV(n,clauses,clause_count=len(clauses));r=solve_watched_cdcl_dev(c)
        sat=any(all(p&x or q&~x for p,q in c.clauses) for x in range(1<<n))
        assert r.status==('SAT' if sat else 'UNSAT');assert verify_cdcl_dev(c,r)


def test_watches_sparse_chain():
    n=512;clauses=[(1,)]+[(-i,i+1) for i in reversed(range(1,n))]
    c=CNFDEV(n,clauses,clause_count=len(clauses));a=solve_cdcl_dev(c);b=solve_watched_cdcl_dev(c)
    assert a.status==b.status=='SAT';assert verify_cdcl_dev(c,b)
    print('chain full scan visits',a.clause_visits,'watched work units',b.clause_visits)
    assert b.clause_visits*50<a.clause_visits
    assert solve_watched_cdcl_dev(c,max_clause_visits=1).status=='LIMIT'
    with pytest.raises(MemoryError):solve_watched_cdcl_dev(c,max_workspace_bytes=100)


def test_watched_cdcl_backjump():
    n=6;clauses=[tuple((j+1)*(-1 if x>>j&1 else 1) for j in range(n)) for x in range(1<<n)]
    c=CNFDEV(n,clauses,clause_count=len(clauses));r=solve_watched_cdcl_dev(c)
    assert r.status=='UNSAT' and len(r.proof)>1 and verify_cdcl_dev(c,r)
    assert not verify_cdcl_dev(c,replace(r,proof=((0,0),)))
    assert solve_watched_cdcl_dev(c,max_learned=1).status=='LIMIT'


def test_distributed_knapsack_simulated():
    rng=Random(761)
    for i in range(80):
        n=rng.randrange(10);w=[rng.randrange(12) for j in range(n)];v=[rng.randrange(-9,18) for j in range(n)];C=rng.randrange(20);p=rng.randrange(1,6);g=_Group(p)
        def worker(rank):
            c=g.comm(rank)
            if i%2:
                # Exact alltoall semantic simulation via test-only allgather.
                c.alltoall=lambda x:[row[rank] for row in c.allgather(x)]
            return distributed_knapsack_dev(w,v,C,comm=c)
        with ThreadPoolExecutor(max_workers=p) as pool:rs=list(pool.map(worker,range(p)))
        assert all(x==rs[0] for x in rs);assert verify_knapsack_dev(w,v,C,rs[0]);assert rs[0].value==max(sum(v[j] for j in range(n) if x>>j&1) for x in range(1<<n) if sum(w[j] for j in range(n) if x>>j&1)<=C)


def test_treewidth_exhaustive():
    rng=Random(762)
    def width(n,a,order):
        adj=[set() for i in range(n)]
        for i,j in a:adj[i].add(j);adj[j].add(i)
        w=0
        for v in order:
            s=adj[v];w=max(w,len(s))
            for j in s:adj[j].update(s-{j});adj[j].remove(v)
        return w
    for i in range(60):
        n=rng.randrange(8);a=[(u,v) for u in range(n) for v in range(u+1,n) if rng.random()<.5];g=GraphCSRDEV(n,a,edge_count=len(a),directed=False);r=exact_treewidth_dev(g)
        assert r.width==min(width(n,a,o) for o in permutations(range(n)));assert verify_exact_treewidth_dev(g,r)
        if r.width:assert not verify_exact_treewidth_dev(g,replace(r,width=r.width-1))
        if r.width<n-1:assert not verify_exact_treewidth_dev(g,replace(r,width=r.width+1))


def test_box_counts():
    pts=[(Fraction(i,16),Fraction(j,16)) for i in range(16) for j in range(16)]
    r=dyadic_box_count_dev(pts,[0,1,2,3,4,5]);assert r.counts==(1,4,16,64,256,256)
    for v,x in zip(r.slopes,[2,2,2,2,0]):assert v.lo<=x*(1<<v.bits)<=v.hi
    r=dyadic_box_count_dev([(-1,), (Fraction(-1,2),), (0,), (Fraction(1,2),)], [0,1,2]);assert r.counts==(2,4,4)
    with pytest.raises(ValueError):dyadic_box_count_dev(pts,[1,1])
    with pytest.raises(TypeError):dyadic_box_count_dev([(0.5,)],[0,1])


def test_real_mpi_knapsack():
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('MPI launch required')
    from mpi4py import MPI
    r=distributed_knapsack_dev([0,1,4,9],[3,5,10,50],5,comm=MPI.COMM_WORLD);assert r.value==18 and verify_knapsack_dev([0,1,4,9],[3,5,10,50],5,r)


def test_distributed_cut_simulated():
    from certified_intervals import distributed_flow_infeasibility_cut_dev,verify_distributed_flow_infeasibility_cut_dev
    rng=Random(763)
    for i in range(60):
        n=rng.randrange(2,8);a=[(u,v,rng.randrange(6),rng.randrange(-5,6)) for u in range(n) for v in range(n) if u!=v and rng.random()<.3];d=rng.randrange(15);p=rng.randrange(1,5);g=_Group(p)
        opt=min(sum(k for u,v,k,c in a if x>>u&1 and not x>>v&1) for x in range(1<<n) if x&1 and not x>>(n-1)&1)
        def worker(rank):
            c=g.comm(rank);local=[(i,*a[i]) for i in range(rank,len(a),p)];cut=distributed_flow_infeasibility_cut_dev(n,len(a),local,0,n-1,d,comm=c)
            if cut is not None:assert verify_distributed_flow_infeasibility_cut_dev(n,len(a),local,0,n-1,d,cut,comm=c)
            return cut
        with ThreadPoolExecutor(max_workers=p) as pool:rs=list(pool.map(worker,range(p)))
        assert all(x==rs[0] for x in rs);assert (rs[0] is None)==(opt>=d)


def test_prefix_cdcl_simulated():
    from certified_intervals import distributed_prefix_cdcl_dev,verify_prefix_cdcl_dev
    rng=Random(764)
    for i in range(50):
        n=rng.randrange(1,8);clauses=[tuple(rng.choice([-1,1])*rng.randrange(1,n+1) for _ in range(rng.randrange(1,4))) for _ in range(rng.randrange(20))];cnf=CNFDEV(n,clauses,clause_count=len(clauses));p=rng.randrange(1,5);d=rng.randrange(min(3,n)+1);g=_Group(p)
        def worker(rank):return distributed_prefix_cdcl_dev(cnf,depth=d,comm=g.comm(rank),max_learned=100)
        with ThreadPoolExecutor(max_workers=p) as pool:rs=list(pool.map(worker,range(p)))
        assert all(x==rs[0] for x in rs);r=rs[0];sat=any(all(a&x or b&~x for a,b in cnf.clauses) for x in range(1<<n));assert r.status==('SAT' if sat else 'UNSAT');assert verify_prefix_cdcl_dev(cnf,r)
        if not sat:assert not verify_prefix_cdcl_dev(cnf,replace(r,proofs=r.proofs[:-1]))
