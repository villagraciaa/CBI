"""Deferred numerical/algorithmic campaign. Do not run before authorization."""
from dataclasses import replace
from itertools import combinations,product
import pytest
from certified_intervals import (CNFDEV, solve_sat_dev, verify_sat_assignment_dev,
    verify_unsat_proof_dev, GraphCSRDEV, solve_max_clique_dev, verify_clique_optimum_dev,
    greedy_graph_coloring_dev,verify_graph_coloring_dev,subset_sum_dev,verify_subset_sum_dev,
    max_flow_dev,verify_max_flow_dev)


def test_sat_exhaustive_small():
    clauses=[(),(1,),(-1,),(2,),(-2,),(1,2),(-1,-2),(1,-1)]
    for k in range(4):
        for cs in combinations(clauses,k):
            c=CNFDEV(2,cs,clause_count=k);r=solve_sat_dev(c)
            expected=any(all(any((x>>(abs(l)-1)&1)==(l>0) for l in cl) for cl in cs) for x in range(4))
            assert (r.status=='SAT_CANDIDATE')==expected
            if expected:assert verify_sat_assignment_dev(c,r.assignment)
            else:
                assert verify_unsat_proof_dev(c,r.proof)
                assert not verify_unsat_proof_dev(c,r.proof[:-1])
                assert not verify_unsat_proof_dev(c,(*r.proof,1))


def test_sat_split_assumptions_limits():
    cs=[(1,2),(-1,2),(1,-2),(-1,-2)];c=CNFDEV(2,cs,clause_count=4)
    r=solve_sat_dev(c);assert verify_unsat_proof_dev(c,r.proof)
    assert solve_sat_dev(c,max_steps=1).status=='LIMIT'
    for a in ((1,),(-1,)):
        r=solve_sat_dev(c,assumptions=a);assert verify_unsat_proof_dev(c,r.proof,assumptions=a)
    assert not verify_unsat_proof_dev(c,(-1,))
    with pytest.raises(MemoryError):solve_sat_dev(c,max_workspace_bytes=1024)


def test_graph_exhaustive_four_vertices():
    edges=list(combinations(range(4),2))
    for bits in range(1<<len(edges)):
        es=[e for i,e in enumerate(edges) if bits>>i&1];g=GraphCSRDEV(4,es,edge_count=len(es),directed=False)
        assert verify_graph_coloring_dev(g,greedy_graph_coloring_dev(g))
        for independent in (False,True):
            r=solve_max_clique_dev(g,independent=independent)
            k=max(len(s) for q in range(5) for s in combinations(range(4),q) if all((e in es)!=independent for e in combinations(s,2)))
            assert r.lower==r.upper==k and verify_clique_optimum_dev(g,r)
            assert not verify_clique_optimum_dev(g,replace(r,proof=r.proof[:-1]))
            assert not verify_clique_optimum_dev(g,replace(r,upper=k+1))
            q=solve_max_clique_dev(g,independent=independent,max_nodes=1)
            assert q.lower<=k<=q.upper


def test_subset_sum_small():
    for a in product(range(4),repeat=4):
        expected={sum(x for i,x in enumerate(a) if b>>i&1) for b in range(16)}
        for t in range(14):
            r=subset_sum_dev(a,t);assert verify_subset_sum_dev(a,r)
            assert (r.status=='FEASIBLE_CANDIDATE')==(t in expected)
    assert subset_sum_dev([1,2],3,max_bit_work=1).status=='LIMIT'
    with pytest.raises(MemoryError):subset_sum_dev([1,2],100,max_workspace_bytes=1)


def test_flow_cut_exhaustive():
    # Antiparallel arcs, cycles and zero capacities, exact cut oracle.
    es=[(0,1,3),(0,2,2),(1,2,2),(2,1,1),(1,3,2),(2,3,4),(3,0,7),(0,3,0)]
    g=GraphCSRDEV(4,es,edge_count=len(es));r=max_flow_dev(g,0,3)
    oracle=min(sum(c for u,v,c in es if u in S and v not in S) for S in ({0},{0,1},{0,2},{0,1,2}))
    assert r.value==oracle and verify_max_flow_dev(g,0,3,r)==(True,True)
    assert verify_max_flow_dev(g,0,3,replace(r,cut=()))==(True,False)
    assert verify_max_flow_dev(g,0,3,replace(r,value=r.value+1))==(False,False)
    q=max_flow_dev(g,0,3,max_work=1);assert q.status=='LIMIT' and verify_max_flow_dev(g,0,3,q)==(True,False)


def test_independent_sat_prefix_mpi():
    import os
    if os.getenv('CBI_TEST_MPI')!='1':pytest.skip('MPI deferred')
    from mpi4py import MPI
    from certified_intervals import stream_physics_batch_dev
    c=CNFDEV(2,[(1,2),(-1,2),(1,-2),(-1,-2)],clause_count=4)
    comm=MPI.COMM_WORLD;done=[]
    def assumptions(i):return (1 if i&1 else -1,2 if i&2 else -2)
    def compute(sl,xp):return [solve_sat_dev(c,assumptions=assumptions(i)) for i in range(sl.start,sl.stop)]
    def consume(sl,results):
        for i,r in zip(range(sl.start,sl.stop),results):
            assert r.status=='UNSAT_CANDIDATE' and verify_unsat_proof_dev(c,r.proof,assumptions=assumptions(i));done.append(i)
    # Admission includes conservative per-query solver proof allowance.
    rec=stream_physics_batch_dev(4,16*1024**2,compute,consume,comm=comm,max_chunk_items=1)
    assert rec.processed_local==len(done)
    assert sorted(i for a in comm.allgather(done) for i in a)==list(range(4))
