from random import Random
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import pytest
from certified_intervals import (CNFDEV, solve_cdcl_dev, verify_cdcl_dev, distributed_assignment_dev, verify_distributed_assignment_dev, verify_assignment_dev, flow_infeasibility_cut_dev, verify_flow_infeasible_cut_dev, min_degree_elimination_dev, verify_elimination_width_dev, GraphCSRDEV)
from test_stage71_optimization import _Group

def test_cdcl_exhaustive():
    rng=Random(750)
    for _ in range(400):
        n=rng.randrange(9);clauses=[tuple(rng.choice([-1,1])*rng.randrange(1,n+1) for j in range(rng.randrange(5))) if n else () for i in range(rng.randrange(24))]
        c=CNFDEV(n,clauses,clause_count=len(clauses));r=solve_cdcl_dev(c)
        sat=any(all(p&x or q&~x for p,q in c.clauses) for x in range(1<<n))
        assert r.status==('SAT' if sat else 'UNSAT');assert verify_cdcl_dev(c,r)
        if not sat:assert not verify_cdcl_dev(c,replace(r,proof=()))

def test_cdcl_nontrivial_and_limits():
    # all 16 sign patterns forbid all assignments; requires decisions and learning
    clauses=[tuple((j+1)*(-1 if x>>j&1 else 1) for j in range(4)) for x in range(16)]
    c=CNFDEV(4,clauses,clause_count=16);r=solve_cdcl_dev(c)
    assert r.status=='UNSAT' and len(r.proof)>1 and verify_cdcl_dev(c,r)
    assert not verify_cdcl_dev(c,replace(r,proof=((0,0),)))
    assert not verify_cdcl_dev(c,replace(r,proof=((1,1),)+r.proof))
    assert solve_cdcl_dev(c,max_clause_visits=1).status=='LIMIT'
    assert not verify_cdcl_dev(c,r,max_clause_visits=1)
    with pytest.raises(MemoryError):solve_cdcl_dev(c,max_workspace_bytes=100)

def test_distributed_assignment_search():
    rng=Random(751)
    for _ in range(30):
        n=rng.randrange(7);p=rng.randrange(1,5);a=[[rng.randrange(-30,31) for j in range(n)] for i in range(n)];g=_Group(p)
        def worker(rank):
            c=g.comm(rank);rows=[(i,a[i]) for i in range(rank,n,p)];r=distributed_assignment_dev(n,rows,comm=c);assert verify_distributed_assignment_dev(n,rows,r,comm=c);return r
        with ThreadPoolExecutor(max_workers=p) as pool:rs=list(pool.map(worker,range(p)))
        r=rs[0];assert all(x==r for x in rs);assert verify_assignment_dev(a,r);assert r.cost==min(sum(a[i][j] for i,j in enumerate(q)) for q in permutations(range(n)))

def test_flow_cut_exhaustive():
    rng=Random(752)
    for _ in range(100):
        n=rng.randrange(2,8);a=[(u,v,rng.randrange(6),rng.randrange(-5,6)) for u in range(n) for v in range(n) if u!=v and rng.random()<.3];d=rng.randrange(15)
        opt=min(sum(k for u,v,k,c in a if x>>u&1 and not x>>v&1) for x in range(1<<n) if x&1 and not x>>(n-1)&1)
        cut=flow_infeasibility_cut_dev(n,a,0,n-1,d)
        assert (cut is None)==(opt>=d)
        if cut is not None:assert verify_flow_infeasible_cut_dev(n,a,0,n-1,d,cut)

def test_elimination_width():
    for n in range(1,20):
        for a,w in [([(i,i+1) for i in range(n-1)],min(1,n-1)), ([(i,j) for i in range(n) for j in range(i+1,n)],n-1)]:
            g=GraphCSRDEV(n,a,edge_count=len(a),directed=False);o,v=min_degree_elimination_dev(g);assert v==w and verify_elimination_width_dev(g,o,v)
            if v:assert not verify_elimination_width_dev(g,o,v-1)

def test_real_mpi_assignment():
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('MPI launch required')
    from mpi4py import MPI
    c=MPI.COMM_WORLD;rank=c.Get_rank();size=c.Get_size();rows=[(i,[abs(i-j) for j in range(8)]) for i in range(rank,8,size)];r=distributed_assignment_dev(8,rows,comm=c);assert r.cost==0 and verify_distributed_assignment_dev(8,rows,r,comm=c)

def test_exact_coloring():
    from certified_intervals import exact_graph_coloring_dev,verify_exact_graph_coloring_dev
    from itertools import product
    rng=Random(753)
    for _ in range(60):
        n=rng.randrange(7);a=[(i,j) for i in range(n) for j in range(i+1,n) if rng.random()<.5];g=GraphCSRDEV(n,a,edge_count=len(a),directed=False)
        r=exact_graph_coloring_dev(g);assert verify_exact_graph_coloring_dev(g,r)
        optimum=next(k for k in range(n+1) if any(all(c[i]!=c[j] for i,j in a) for c in product(range(k),repeat=n)))
        assert r.chromatic_number==optimum
        if n:assert not verify_exact_graph_coloring_dev(g,replace(r,lower_proof=None))

def test_distributed_flow_verification():
    from certified_intervals import exact_min_cost_flow_dev,verify_distributed_min_cost_flow_dev
    rng=Random(754)
    for _ in range(30):
        n=rng.randrange(2,8);a=[(i,i+1,5,rng.randrange(-5,6)) for i in range(n-1)]+[(i,j,rng.randrange(5),rng.randrange(-5,6)) for i in range(n) for j in range(n) if i!=j and rng.random()<.3];d=rng.randrange(6);r=exact_min_cost_flow_dev(n,a,0,n-1,d);p=rng.randrange(1,5);g=_Group(p)
        def worker(rank):
            c=g.comm(rank);local=[(i,*a[i],r.flows[i]) for i in range(rank,len(a),p)]
            assert verify_distributed_min_cost_flow_dev(n,len(a),local,0,n-1,d,r.potentials,r.cost,comm=c)
            assert not verify_distributed_min_cost_flow_dev(n,len(a),local,0,n-1,d,r.potentials,r.cost+1,comm=c)
        with ThreadPoolExecutor(max_workers=p) as pool:list(pool.map(worker,range(p)))

def test_distributed_flow_search():
    from certified_intervals import exact_min_cost_flow_dev,distributed_min_cost_flow_dev,verify_distributed_min_cost_flow_dev
    rng=Random(755)
    for _ in range(40):
        n=rng.randrange(2,8);a=[(i,i+1,5,rng.randrange(-5,6)) for i in range(n-1)]+[(i,j,rng.randrange(5),rng.randrange(-5,6)) for i in range(n) for j in range(n) if i!=j and rng.random()<.3];d=rng.randrange(6);ref=exact_min_cost_flow_dev(n,a,0,n-1,d);p=rng.randrange(1,5);g=_Group(p)
        def worker(rank):
            c=g.comm(rank);local=[(i,*a[i]) for i in range(rank,len(a),p)];r=distributed_min_cost_flow_dev(n,len(a),local,0,n-1,d,comm=c)
            f=dict(r.local_flows);assert verify_distributed_min_cost_flow_dev(n,len(a),[(*e,f[e[0]]) for e in local],0,n-1,d,r.potentials,r.cost,comm=c)
            assert r.cost==ref.cost;return r
        with ThreadPoolExecutor(max_workers=p) as pool:rs=list(pool.map(worker,range(p)))
        assert all(r.potentials==rs[0].potentials for r in rs)
    with pytest.raises(ValueError,match='infeasible'):distributed_min_cost_flow_dev(2,0,[],0,1,1)

def test_cdcl_nonempty_random_3sat():
    rng=Random(756)
    for _ in range(200):
        n=rng.randrange(3,10);a=[tuple((j+1)*rng.choice((-1,1)) for j in rng.sample(range(n),3)) for i in range(rng.randrange(1,6*n))];c=CNFDEV(n,a,clause_count=len(a));r=solve_cdcl_dev(c);sat=any(all(p&x or q&~x for p,q in c.clauses) for x in range(1<<n));assert r.status==('SAT' if sat else 'UNSAT') and verify_cdcl_dev(c,r)

def test_real_mpi_flow():
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('MPI launch required')
    from mpi4py import MPI
    from certified_intervals import distributed_min_cost_flow_dev,verify_distributed_min_cost_flow_dev
    comm=MPI.COMM_WORLD;rank=comm.Get_rank();size=comm.Get_size();a=[(0,1,5,-2),(1,2,4,3),(0,2,3,5),(2,0,1,-7)];local=[(i,*a[i]) for i in range(rank,len(a),size)];r=distributed_min_cost_flow_dev(3,len(a),local,0,2,3,comm=comm);f=dict(r.local_flows);assert verify_distributed_min_cost_flow_dev(3,len(a),[(*e,f[e[0]]) for e in local],0,2,3,r.potentials,r.cost,comm=comm)
