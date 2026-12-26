from random import Random
from fractions import Fraction as Q
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import pytest
from certified_intervals import (CNFDEV,GraphCSRDEV,resumable_prefix_cdcl_dev,verify_persistent_prefix_cdcl_dev,decomposed_treewidth_dev,verify_decomposed_treewidth_dev,exact_treewidth_dev,verify_elimination_width_dev,hybrid_knapsack_dev,verify_knapsack_dev,distributed_correlation_dimension_dev,dyadic_correlation_dimension_dev,conservative_heat_step_dev)
from test_stage71_persistent import run


def test_recovery(tmp_path):
    n=5;cs=[tuple((j+1)*(-1 if x>>j&1 else 1) for j in range(n)) for x in range(1<<n)];c=CNFDEV(n,cs,clause_count=len(cs))
    # Find a quantum that commits a nonempty verified learned prefix.
    partial=None
    for q in range(36,200,4):
        d=tmp_path/str(q);r=resumable_prefix_cdcl_dev(c,d,depth=0,max_clause_visits=q)
        files=list(d.rglob('*.partial'))
        if files and r.status=='LIMIT':partial=files[0];break
    assert partial is not None
    original=partial.read_bytes();r=resumable_prefix_cdcl_dev(c,d,depth=0);assert r.status=='UNSAT' and verify_persistent_prefix_cdcl_dev(c,d,r)
    assert partial.read_bytes()==original
    # Recomputed checksum cannot legitimize a semantically invalid RUP prefix.
    e=tmp_path/'tamper';a=CNFDEV(3,[(1,2)],clause_count=1)
    from certified_intervals.stage71_persistent_dev import _identity
    from certified_intervals.stage71_recovery_dev import _write_partial
    key,w=_identity(a,0);folder=e/key;folder.mkdir(parents=True)
    _write_partial(folder/'0000.partial',key,0,w,((4,0),))
    with pytest.raises(ValueError):resumable_prefix_cdcl_dev(a,e,depth=0)
    # Valid completed proofs survive changing rank counts.
    rr=run(3,lambda comm:resumable_prefix_cdcl_dev(c,tmp_path/'mpi',depth=2,comm=comm));assert all(x==rr[0] for x in rr) and rr[0].status=='UNSAT'
    assert all(run(5,lambda comm:verify_persistent_prefix_cdcl_dev(c,tmp_path/'mpi',rr[0],comm=comm)))


def test_recovery_random(tmp_path):
    rng=Random(781)
    for i in range(80):
        n=rng.randrange(1,8);cs=[tuple(rng.choice((-1,1))*rng.randrange(1,n+1) for _ in range(rng.randrange(5))) for _ in range(rng.randrange(20))];c=CNFDEV(n,cs,clause_count=len(cs));d=tmp_path/str(i)
        resumable_prefix_cdcl_dev(c,d,depth=min(n,2),max_clause_visits=12,rounds=2)
        r=resumable_prefix_cdcl_dev(c,d,depth=min(n,2));assert r.status==('SAT' if any(all(p&x or q&~x for p,q in c.clauses) for x in range(1<<n)) else 'UNSAT');assert verify_persistent_prefix_cdcl_dev(c,d,r)


def test_decomposed_treewidth():
    rng=Random(782)
    for i in range(120):
        n=rng.randrange(9);e=[(u,v) for u in range(n) for v in range(u+1,n) if rng.random()<.35];g=GraphCSRDEV(n,e,edge_count=len(e),directed=False)
        r=decomposed_treewidth_dev(g);assert r.width==exact_treewidth_dev(g).width;assert verify_decomposed_treewidth_dev(g,r);assert verify_elimination_width_dev(g,r.order,r.width)
        assert not verify_decomposed_treewidth_dev(g,replace(r,width=r.width+1))
    n=10001;e=[(i-1,i) for i in range(1,n)];g=GraphCSRDEV(n,e,edge_count=len(e),directed=False);r=decomposed_treewidth_dev(g,max_block_vertices=2);assert r.width==1 and verify_decomposed_treewidth_dev(g,r,max_block_vertices=2)
    # Chain of 100 triangles sharing articulation vertices.
    e=[edge for i in range(100) for edge in ((2*i,2*i+1),(2*i+1,2*i+2),(2*i,2*i+2))];g=GraphCSRDEV(201,e,edge_count=len(e),directed=False);r=decomposed_treewidth_dev(g,max_block_vertices=3);assert r.width==2 and verify_decomposed_treewidth_dev(g,r,max_block_vertices=3)
    with pytest.raises(ValueError):decomposed_treewidth_dev(g,max_block_vertices=2)


def test_hybrid_knapsack():
    rng=Random(783)
    for i in range(60):
        n=rng.randrange(1,12);w=[rng.randrange(8) for _ in range(n)];v=[rng.randrange(-5,20) for _ in range(n)];C=rng.randrange(16);P=rng.randrange(1,6)
        rr=run(P,lambda comm:hybrid_knapsack_dev(w,v,C,comm=comm),alltoall=bool(i%2));assert all(r==rr[0] for r in rr) and verify_knapsack_dev(w,v,C,rr[0]);assert rr[0].value==max(sum(v[i] for i in range(n) if x>>i&1) for x in range(1<<n) if sum(w[i] for i in range(n) if x>>i&1)<=C)
    r=hybrid_knapsack_dev([0]*64,[1]*64,0);assert r.value==64 and r.selected==tuple(range(64))
    with pytest.raises(ValueError):hybrid_knapsack_dev([0,0],[2**63-1,1],0)


def test_distributed_correlation():
    rng=Random(784)
    for i in range(60):
        a=[[Q(rng.randrange(-8,9),8) for _ in range(2)] for _ in range(rng.randrange(2,20))];lv=[0,1,2,3,4]
        expected=dyadic_correlation_dimension_dev(a,lv);rr=run(rng.randrange(1,6),lambda comm:distributed_correlation_dimension_dev(a,lv,comm=comm));assert all(r==expected for r in rr)


def test_heat():
    rng=Random(785)
    for i in range(100):
        n=rng.randrange(1,20);t=[rng.randrange(100) for _ in range(n)];c=[rng.randrange(1,10) for _ in range(n)];g=[rng.randrange(10) for _ in range(n+1)];dt=Q(1,20);l=None if i%2 else 20;r=None if i%3 else 30
        z=conservative_heat_step_dev(t,c,g,dt,left=l,right=r);data=t+([l] if l is not None else [])+([r] if r is not None else [])
        assert z.energy_after-z.energy_before==z.boundary_energy;assert all(min(data)<=x<=max(data) for x in z.temperature)
        expected=[Q(t[j])+dt/c[j]*((g[j]*((t[j-1] if j else l)-t[j])) if j or l is not None else 0)+dt/c[j]*((g[j+1]*((t[j+1] if j<n-1 else r)-t[j])) if j<n-1 or r is not None else 0) for j in range(n)]
        assert z.temperature==tuple(expected)
    with pytest.raises(ValueError):conservative_heat_step_dev([1,2],[1,1],[0,2,0],1)


def test_real_gpu_hybrid():
    import os
    if os.environ.get('CBI_TEST_CUDA')!='1':pytest.skip('CUDA required')
    w=[0,2,3,4];v=[1,3,4,7];assert verify_knapsack_dev(w,v,6,hybrid_knapsack_dev(w,v,6,backend='gpu'))


def test_prefix_lemma_sharing(tmp_path):
    from certified_intervals import collect_prefix_lemmas_dev
    from certified_intervals.stage71_recovery_dev import _validate_partial
    n=5;cs=[tuple((j+1)*(-1 if x>>j&1 else 1) for j in range(n)) for x in range(1<<n)];c=CNFDEV(n,cs,clause_count=len(cs))
    r=resumable_prefix_cdcl_dev(c,tmp_path/'first',depth=2);assert r.status=='UNSAT'
    bank=collect_prefix_lemmas_dev(c,tmp_path/'first',depth=2,max_lemmas=20);assert 0<len(bank)<=20
    _validate_partial(c,bank,20,100_000_000,256*1024**2)
    out=run(3,lambda comm:resumable_prefix_cdcl_dev(c,tmp_path/'second',depth=1,comm=comm,shared_proof=bank));assert all(x==out[0] for x in out) and out[0].status=='UNSAT';assert verify_persistent_prefix_cdcl_dev(c,tmp_path/'second',out[0])
    satisfiable=CNFDEV(3,[(1,2)],clause_count=1)
    with pytest.raises(ValueError):resumable_prefix_cdcl_dev(satisfiable,tmp_path/'bad',depth=0,shared_proof=((4,0),))


def test_parallel_rup():
    from certified_intervals import parallel_rup_verify_dev,solve_watched_cdcl_dev,verify_cdcl_dev
    rng=Random(786)
    for i in range(100):
        n=rng.randrange(1,8);cs=[tuple(rng.choice((-1,1))*rng.randrange(1,n+1) for _ in range(rng.randrange(4))) for _ in range(rng.randrange(20))];c=CNFDEV(n,cs,clause_count=len(cs));r=solve_watched_cdcl_dev(c);assert parallel_rup_verify_dev(c,r)==verify_cdcl_dev(c,r)
        if i<20:assert all(run(rng.randrange(1,6),lambda comm:parallel_rup_verify_dev(c,r,comm=comm)))
    c=CNFDEV(65,[(65,),(-65,)],clause_count=2);r=solve_watched_cdcl_dev(c);assert parallel_rup_verify_dev(c,r)
    with pytest.raises(ValueError):parallel_rup_verify_dev(c,r,max_word_work=1)
    c=CNFDEV(3,[(1,2)],clause_count=1)
    from certified_intervals.stage71_proof_search_dev import CDCLDEVResult
    assert not parallel_rup_verify_dev(c,CDCLDEVResult('UNSAT',None,((4,0),(0,0)),0))


def test_real_gpu_parallel_rup():
    import os
    if os.environ.get('CBI_TEST_CUDA')!='1':pytest.skip('CUDA required')
    from certified_intervals import parallel_rup_verify_dev,solve_watched_cdcl_dev
    c=CNFDEV(65,[(65,),(-65,)],clause_count=2);r=solve_watched_cdcl_dev(c);assert parallel_rup_verify_dev(c,r,backend='gpu')


def test_epoch_redistribution(tmp_path):
    n=6;cs=[tuple((j+1)*(-1 if x>>j&1 else 1) for j in range(n)) for x in range(1<<n)];c=CNFDEV(n,cs,clause_count=len(cs));d=tmp_path/'epochs'
    r=run(3,lambda comm:resumable_prefix_cdcl_dev(c,d,depth=2,comm=comm,schedule='epochs',share_limit=8,rounds=3,max_clause_visits=80));assert all(x==r[0] for x in r);assert r[0].status in ('LIMIT','UNSAT')
    rr=run(5,lambda comm:resumable_prefix_cdcl_dev(c,d,depth=2,comm=comm,schedule='epochs',share_limit=8,rounds=3));assert all(x==rr[0] for x in rr) and rr[0].status=='UNSAT';assert verify_persistent_prefix_cdcl_dev(c,d,rr[0])
    c=CNFDEV(3,[(1,2),(-1,-2)],clause_count=2);r=run(3,lambda comm:resumable_prefix_cdcl_dev(c,tmp_path/'sat',depth=2,comm=comm,schedule='epochs',share_limit=4,rounds=3));assert all(x==r[0] for x in r) and r[0].status=='SAT';assert verify_persistent_prefix_cdcl_dev(c,tmp_path/'sat',r[0])


def test_external_graph(tmp_path):
    from certified_intervals import graph_from_edges_external_dev
    rng=Random(787)
    for i in range(60):
        n=rng.randrange(1,20);directed=bool(i%2);e=[(u,v,rng.randrange(-100,100)) for u in range(n) for v in range(n) if u!=v and (directed or u<v) and rng.random()<.2];rng.shuffle(e)
        ref=GraphCSRDEV(n,e,edge_count=len(e),directed=directed);g=graph_from_edges_external_dev(n,iter(e),edge_count=len(e),directed=directed,chunk_arcs=3,fan_in=2,temp_directory=tmp_path)
        assert list(g.arcs())==list(ref.arcs()) and g.indptr.tolist()==ref.indptr.tolist() and g.indices.readonly
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError):graph_from_edges_external_dev(3,[(0,1),(1,0)],edge_count=2,directed=False,chunk_arcs=2,temp_directory=tmp_path)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError):graph_from_edges_external_dev(3,[(0,1)],edge_count=1,max_disk_bytes=1)


def test_temporal_reachability():
    from certified_intervals import temporal_reachability_dev
    rng=Random(788)
    for i in range(60):
        n=rng.randrange(2,9);e=[]
        for _ in range(rng.randrange(1,50)):
            u=rng.randrange(n);v=rng.choice([j for j in range(n) if j!=u]);d=rng.randrange(-5,20);e.append((u,v,d,d+rng.randrange(1,6)))
        e.sort(key=lambda row:row[2]);s=rng.randrange(n);t=rng.randrange(-5,5);r=temporal_reachability_dev(n,iter(e),s,t,event_count=len(e));ref=[None]*n;ref[s]=t
        # Independent repeated relaxation to fixed point on all events.
        while True:
            old=ref.copy()
            for u,v,d,a in reversed(e):
                if ref[u] is not None and ref[u]<=d and (ref[v] is None or a<ref[v]):ref[v]=a
            if old==ref:break
        assert r.arrival==tuple(ref)
        for v,idx in enumerate(r.predecessor_event):
            if idx is not None:
                u,j,d,a=e[idx];assert j==v and a==r.arrival[v] and r.arrival[u]<=d
    with pytest.raises(ValueError):temporal_reachability_dev(2,[(0,1,2,3),(1,0,1,2)],0,event_count=2)
