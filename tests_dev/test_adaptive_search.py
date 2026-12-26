"""Deferred runtime tests; execute only on explicit certification authorization."""
import os
from itertools import combinations
from dataclasses import replace
import pytest
from certified_intervals import (CNFDEV,GraphCSRDEV,AdaptiveDistributedSearchDEV,
    AdaptiveSearchCheckpointDEV,verify_adaptive_search_checkpoint_dev,verify_sat_assignment_dev)

@pytest.fixture(params=['cpu','gpu'])
def engine(request):
    backend=request.param
    if backend=='gpu' and os.getenv('CBI_TEST_GPU')!='1':pytest.skip('GPU campaign only')
    comm=None
    if os.getenv('CBI_TEST_MPI')=='1':
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    device=int(os.environ['CBI_GPU_DEVICE']) if backend=='gpu' and 'CBI_GPU_DEVICE' in os.environ else None
    return AdaptiveDistributedSearchDEV(comm=comm,backend=backend,gpu_device=device)

def test_resume_unsat(engine,tmp_path):
    c=CNFDEV(2,[(1,2),(1,-2),(-1,2),(-1,-2)],clause_count=4)
    a=engine.sat(c,max_nodes=1,batch=1,max_records=100)
    assert a.status=='LIMIT' and a.pending==2
    cp=None
    if engine.rank==0:
        assert verify_adaptive_search_checkpoint_dev(c,a.checkpoint,max_records=100)
        assert not verify_adaptive_search_checkpoint_dev(c,a.checkpoint,require_complete=True,max_records=100)
        p=tmp_path/'checkpoint';a.checkpoint.save(p);cp=AdaptiveSearchCheckpointDEV.load(p,max_records=100)
        assert cp==a.checkpoint
        assert not verify_adaptive_search_checkpoint_dev(c,replace(cp,records=cp.records+cp.records),max_records=100)
        assert not verify_adaptive_search_checkpoint_dev(c,replace(cp,model_sha256='0'*64),max_records=100)
        p.write_bytes(p.read_bytes()+b'x')
        with pytest.raises(ValueError):AdaptiveSearchCheckpointDEV.load(p)
    r=engine.sat(c,checkpoint=cp,batch=2,max_records=100)
    assert r.status=='UNSAT_PROOF_CHECKED_DEV' and r.pending==0
    if engine.rank==0:assert verify_adaptive_search_checkpoint_dev(c,r.checkpoint,require_complete=True,max_records=100)

def test_sat_witness_and_empty(engine):
    c=CNFDEV(130,[(130,),(-1,2)],clause_count=2)
    r=engine.sat(c,max_records=100,batch=4)
    assert r.status=='SAT_CANDIDATE' and verify_sat_assignment_dev(c,r.assignment)
    assert engine.sat(CNFDEV(0,[],clause_count=0),max_records=100).assignment==0
    assert engine.sat(CNFDEV(0,[()],clause_count=1),max_records=100).status=='UNSAT_PROOF_CHECKED_DEV'

def test_clique_resume(engine):
    g=GraphCSRDEV(7,[(0,1),(0,2),(1,2),(3,4),(4,5),(5,6)],edge_count=6,directed=False)
    for ind in (False,True):
        a=engine.clique(g,independent=ind,max_nodes=1,max_records=1000,batch=1)
        r=engine.clique(g,independent=ind,checkpoint=a.checkpoint,batch=4,max_records=1000)
        expect=max(len(s) for k in range(g.n+1) for s in combinations(range(g.n),k) if all((g.edge_weight(u,v) is None)==ind for u,v in combinations(s,2)))
        assert r.lower==r.upper==expect and r.status=='OPTIMAL_PROOF_CHECKED_DEV'
        if engine.rank==0:
            assert verify_adaptive_search_checkpoint_dev(g,r.checkpoint,require_complete=True,max_records=1000)
            assert not verify_adaptive_search_checkpoint_dev(g,replace(r.checkpoint,best=0),require_complete=True,max_records=1000)
    g=GraphCSRDEV(130,[(0,65),(0,129),(65,129)],edge_count=3,directed=False)
    r=engine.clique(g,max_records=1000,batch=8);assert r.lower==r.upper==3
