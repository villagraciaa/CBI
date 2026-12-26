from random import Random
from itertools import permutations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import pytest
from certified_intervals import (CNFDEV,persistent_prefix_cdcl_dev,verify_persistent_prefix_cdcl_dev,distributed_hamiltonian_tour_dev,verify_hamiltonian_tour_dev,GraphCSRDEV,parameterized_vertex_cover_dev,verify_parameterized_vertex_cover_dev,gpu_knapsack_dev,verify_knapsack_dev)
from test_stage71_optimization import _Group


def run(P,fn,alltoall=False):
    g=_Group(P)
    def worker(rank):
        c=g.comm(rank)
        if alltoall:c.alltoall=lambda x:[row[rank] for row in c.allgather(x)]
        return fn(c)
    with ThreadPoolExecutor(max_workers=P) as pool:return list(pool.map(worker,range(P)))


def test_persistent_prefix(tmp_path):
    n=5;clauses=[tuple((j+1)*(-1 if x>>j&1 else 1) for j in range(n)) for x in range(1<<n)]
    cnf=CNFDEV(n,clauses,clause_count=len(clauses))
    r=run(3,lambda c:persistent_prefix_cdcl_dev(cnf,tmp_path,depth=3,comm=c));assert all(x==r[0] for x in r);r=r[0];assert r.status=='UNSAT' and r.completed==8
    files=list(tmp_path.rglob('*.proof'));assert len(files)==8;before={p:p.read_bytes() for p in files}
    rr=run(5,lambda c:persistent_prefix_cdcl_dev(cnf,tmp_path,depth=3,comm=c,max_clause_visits=1));assert all(x==r for x in rr);assert before=={p:p.read_bytes() for p in files}
    assert all(run(2,lambda c:verify_persistent_prefix_cdcl_dev(cnf,tmp_path,r,comm=c)))
    assert not verify_persistent_prefix_cdcl_dev(cnf,tmp_path,replace(r,completed=7))
    p=files[0];b=p.read_bytes();p.unlink();assert not verify_persistent_prefix_cdcl_dev(cnf,tmp_path,r);p.write_bytes(b[:-1]+bytes([b[-1]^1]));assert not verify_persistent_prefix_cdcl_dev(cnf,tmp_path,r)
    with pytest.raises(ValueError):persistent_prefix_cdcl_dev(cnf,tmp_path,depth=3)


def test_persistent_sat_limit(tmp_path):
    rng=Random(771)
    for i in range(50):
        n=rng.randrange(1,8);cs=[tuple(rng.choice((-1,1))*rng.randrange(1,n+1) for _ in range(rng.randrange(4))) for _ in range(rng.randrange(15))];c=CNFDEV(n,cs,clause_count=len(cs));d=min(2,n)
        r=persistent_prefix_cdcl_dev(c,tmp_path/str(i),depth=d);assert r.status==('SAT' if any(all(p&x or q&~x for p,q in c.clauses) for x in range(1<<n)) else 'UNSAT');assert verify_persistent_prefix_cdcl_dev(c,tmp_path/str(i),r)
    c=CNFDEV(3,[(1,2,3),(-1,-2)],clause_count=2);r=persistent_prefix_cdcl_dev(c,tmp_path/'limit',depth=0,max_clause_visits=1);assert r.status=='LIMIT';assert not verify_persistent_prefix_cdcl_dev(c,tmp_path/'limit',r)


def test_distributed_tour():
    rng=Random(772)
    for i in range(60):
        n=rng.randrange(1,8);a=[[rng.randrange(-15,16) for _ in range(n)] for _ in range(n)];P=rng.randrange(1,5)
        rs=run(P,lambda c:distributed_hamiltonian_tour_dev(a,comm=c),alltoall=bool(i%2));assert all(r==rs[0] for r in rs);r=rs[0];assert verify_hamiltonian_tour_dev(a,r)
        assert r.cost==(0 if n==1 else min(sum(a[u][v] for u,v in zip((0,*p),(*p,0))) for p in permutations(range(1,n))))
    with pytest.raises(ValueError):distributed_hamiltonian_tour_dev([[0]*8]*8,max_work=1)


def test_vertex_cover():
    rng=Random(773)
    for _ in range(100):
        n=rng.randrange(9);e=[(i,j,1) for i in range(n) for j in range(i+1,n) if rng.random()<.5];g=GraphCSRDEV(n,e,edge_count=len(e),directed=False);k=rng.randrange(n+1)
        r=parameterized_vertex_cover_dev(g,k);assert verify_parameterized_vertex_cover_dev(g,k,r);exists=any(s.bit_count()<=k and all((s>>u&1) or (s>>v&1) for u,v,_ in e) for s in range(1<<n));assert (r is not None)==exists


def test_gpu_knapsack_admission():
    with pytest.raises(OverflowError):gpu_knapsack_dev([1,1],[2**63-1,1],1)
    with pytest.raises(MemoryError):gpu_knapsack_dev([1],[1],10,max_workspace_bytes=10)


def test_real_gpu_knapsack():
    import os
    if os.environ.get('CBI_TEST_CUDA')!='1':pytest.skip('CUDA required')
    w=[0,3,2,5,4];v=[2,5,4,-9,7];r=gpu_knapsack_dev(w,v,6);assert verify_knapsack_dev(w,v,6,r)


def test_real_mpi_persistent(tmp_path):
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('MPI launch required')
    from mpi4py import MPI
    from tempfile import mkdtemp
    import shutil
    c=MPI.COMM_WORLD;rank=c.Get_rank();d=c.bcast(mkdtemp(prefix='cbi-proof-') if rank==0 else None,root=0)
    cnf=CNFDEV(2,[(1,),(-1,)],clause_count=2)
    r=persistent_prefix_cdcl_dev(cnf,d,depth=2,comm=c);assert r.status=='UNSAT' and verify_persistent_prefix_cdcl_dev(cnf,d,r,comm=c)
    a=[[0,-2,3],[1,0,-4],[3,5,0]];assert verify_hamiltonian_tour_dev(a,distributed_hamiltonian_tour_dev(a,comm=c));c.Barrier()
    if rank==0:shutil.rmtree(d)


def test_array_tour_cpu_reference():
    import numpy as np
    from certified_intervals.stage71_persistent_dev import _array_tour
    rng=Random(774)
    for i in range(50):
        n=rng.randrange(1,8);a=tuple(tuple(rng.randrange(-20,21) for _ in range(n)) for _ in range(n));r=_array_tour(a,np,rng.randrange(1,7));assert verify_hamiltonian_tour_dev(a,r)


def test_array_cdcl_cpu_reference():
    import numpy as np
    from certified_intervals.stage71_persistent_dev import _gpu_cdcl_engine,_array_verify_rup
    from certified_intervals import verify_cdcl_dev,solve_watched_cdcl_dev
    rng=Random(775)
    for i in range(100):
        n=rng.randrange(1,9);cs=[tuple(rng.choice((-1,1))*rng.randrange(1,n+1) for _ in range(rng.randrange(1,5))) for _ in range(rng.randrange(20))];c=CNFDEV(n,cs,clause_count=len(cs));tile=rng.randrange(1,6)
        r=_gpu_cdcl_engine(c,np,tile,10000,1000000);assert r.status==solve_watched_cdcl_dev(c).status and verify_cdcl_dev(c,r) and _array_verify_rup(c,r,np,tile,10000,1000000)
        if r.status=='UNSAT' and len(r.proof)>1:assert not _array_verify_rup(c,replace(r,proof=((0,0),)),np,tile,10000,1000000) or verify_cdcl_dev(c,replace(r,proof=((0,0),)))
    c=CNFDEV(65,[(65,),(-65,)],clause_count=2);r=_gpu_cdcl_engine(c,np,1,100,1000);assert r.status=='UNSAT' and _array_verify_rup(c,r,np,1,100,1000)


def test_real_gpu_array_paths():
    import os
    if os.environ.get('CBI_TEST_CUDA')!='1':pytest.skip('CUDA required')
    from certified_intervals import gpu_hamiltonian_tour_dev,solve_gpu_cdcl_dev,verify_gpu_cdcl_dev
    c=CNFDEV(65,[(65,),(-65,)],clause_count=2);r=solve_gpu_cdcl_dev(c,tile_rows=1);assert r.status=='UNSAT' and verify_gpu_cdcl_dev(c,r,tile_rows=1)
    a=[[0,-2,3],[1,0,-4],[3,5,0]];assert verify_hamiltonian_tour_dev(a,gpu_hamiltonian_tour_dev(a,tile_states=1))


def test_array_knapsack_cpu_reference():
    import numpy as np
    from certified_intervals.stage71_persistent_dev import _array_knapsack
    rng=Random(776)
    for i in range(100):
        n=rng.randrange(10);w=tuple(rng.randrange(10) for _ in range(n));v=tuple(rng.randrange(-5,15) for _ in range(n));C=rng.randrange(20);r=_array_knapsack(w,v,C,np);assert verify_knapsack_dev(w,v,C,r)


def test_persistent_csp_and_forged_proof(tmp_path):
    from certified_intervals import finite_domain_cnf_dev
    from hashlib import sha256
    # Every combination forbidden: persistent UNSAT with prefix proof replay.
    c=finite_domain_cnf_dev([2,2],[(0,i,1,j) for i in range(2) for j in range(2)])
    r=persistent_prefix_cdcl_dev(c,tmp_path,depth=2);assert r.status=='UNSAT' and verify_persistent_prefix_cdcl_dev(c,tmp_path,r)
    p=next(tmp_path.rglob('*.proof'));b=p.read_bytes();body=bytearray(b[32:]);body[36]=1;body[37:45]=bytes(8);body=bytes(body[:45])+bytes(max(1,(c.n+7)//8));p.write_bytes(sha256(body).digest()+body)
    assert not verify_persistent_prefix_cdcl_dev(c,tmp_path,r)
    with pytest.raises(ValueError):persistent_prefix_cdcl_dev(c,tmp_path,depth=2,backend='invalid')
