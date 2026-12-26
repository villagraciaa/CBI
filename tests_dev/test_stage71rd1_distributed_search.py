"""Deferred tests. Execute only in explicitly authorized certification campaign."""
import os
from itertools import product,combinations
import pytest
from certified_intervals import (CNFDEV,GraphCSRDEV,DistributedSearchDEV,
    verify_distributed_clique_task_dev,verify_distributed_search_cover_dev,verify_unsat_proof_dev,verify_sat_assignment_dev)

@pytest.fixture(params=['cpu','gpu'])
def engine(request):
    backend=request.param
    if backend=='gpu' and os.getenv('CBI_TEST_GPU')!='1':pytest.skip('explicit GPU campaign only')
    comm=None
    if os.getenv('CBI_TEST_MPI')=='1':
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    device=int(os.environ['CBI_GPU_DEVICE']) if backend=='gpu' and 'CBI_GPU_DEVICE' in os.environ else None
    return DistributedSearchDEV(comm=comm,backend=backend,gpu_device=device)

def test_sat_cover(engine):
    clauses=[(1,2),(1,-2),(-1,2),(-1,-2)]
    cnf=CNFDEV(2,clauses,clause_count=4);proofs=[]
    r=engine.sat(cnf,prefix_depth=1,quantum=1,on_proof=lambda *a:proofs.append(a))
    assert r.status=='UNSAT_PROOF_CHECKED_DEV' and r.tasks_closed==r.tasks_total==2
    assert verify_distributed_search_cover_dev(cnf,proofs,comm=engine.comm,prefix_depth=1)
    assert not verify_distributed_search_cover_dev(cnf,proofs+proofs,comm=engine.comm,prefix_depth=1)
    assert not verify_distributed_search_cover_dev(cnf,[],comm=engine.comm,prefix_depth=1)
    for task,proof,_ in proofs:
        a=(1 if task else -1,)
        assert verify_unsat_proof_dev(cnf,proof,assumptions=a)
        assert not verify_unsat_proof_dev(cnf,proof[:-1],assumptions=a)
    good=CNFDEV(2,clauses[:-1],clause_count=3);r=engine.sat(good,prefix_depth=1,quantum=1)
    assert r.status=='SAT_CANDIDATE' and verify_sat_assignment_dev(good,r.assignment)
    assert engine.sat(cnf,prefix_depth=0,max_task_nodes=1).status=='LIMIT'

def test_empty_and_multilimb(engine):
    assert engine.sat(CNFDEV(0,[],clause_count=0)).assignment==0
    assert engine.sat(CNFDEV(0,[()],clause_count=1)).status=='UNSAT_PROOF_CHECKED_DEV'
    c=CNFDEV(130,[(130,),(-130,)],clause_count=2)
    assert engine.sat(c,prefix_depth=0,quantum=1).status=='UNSAT_PROOF_CHECKED_DEV'

def test_clique_cover(engine):
    g=GraphCSRDEV(7,[(0,1),(0,2),(1,2),(3,4),(4,5),(5,6)],edge_count=6,directed=False)
    for ind in (False,True):
        proofs=[];r=engine.clique(g,independent=ind,quantum=1,on_proof=lambda *a:proofs.append(a))
        expected=max(len(s) for k in range(g.n+1) for s in combinations(range(g.n),k) if all((g.edge_weight(u,v) is None)==ind for u,v in combinations(s,2)))
        assert r.status=='OPTIMAL_PROOF_CHECKED_DEV' and r.lower==r.upper==expected and r.tasks_closed==g.n
        assert verify_distributed_search_cover_dev(g,proofs,comm=engine.comm,kind="clique",incumbent=r.vertices,independent=ind)
        for task,proof,w in proofs:
            assert verify_distributed_clique_task_dev(g,task,r.vertices,proof,independent=ind)
            assert not verify_distributed_clique_task_dev(g,task,r.vertices,proof[:-1],independent=ind)
    assert engine.clique(g,max_epochs=1,quantum=1).status in ('LIMIT','OPTIMAL_PROOF_CHECKED_DEV')
    empty=GraphCSRDEV(0,[],edge_count=0,directed=False)
    assert engine.clique(empty).lower==engine.clique(empty).upper==0

def test_multilimb_color(engine):
    g=GraphCSRDEV(130,[(0,65),(0,129),(65,129)],edge_count=3,directed=False)
    r=engine.clique(g,quantum=4);assert r.lower==r.upper==3 and r.tasks_closed==130
