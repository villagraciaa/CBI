"""Deferred runtime fixtures for batched scans, cross-engine replay and journals."""
import os
from dataclasses import replace
import pytest
from certified_intervals import (CNFDEV,GraphCSRDEV,BatchedSATScanDEV,BatchedAdaptiveSearchDEV,
    AdaptiveDistributedSearchDEV,SearchProofJournalDEV,verify_adaptive_search_checkpoint_dev)

@pytest.fixture(params=['cpu','gpu'])
def backend(request):
    b=request.param
    if b=='gpu' and os.getenv('CBI_TEST_GPU')!='1':pytest.skip('GPU campaign only')
    return b,int(os.environ['CBI_GPU_DEVICE']) if b=='gpu' and 'CBI_GPU_DEVICE' in os.environ else None

@pytest.fixture
def engine(backend):
    b,dev=backend;comm=None
    if os.getenv('CBI_TEST_MPI')=='1':
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    return BatchedAdaptiveSearchDEV(comm=comm,backend=b,gpu_device=dev)

def test_batched_scan(backend):
    b,dev=backend
    c=CNFDEV(130,[(1,-1),(65,130),(-65,),(-130,1)],clause_count=4)
    states=[(0,0),(1<<64,0),(0,(1<<64)|(1<<129)),(1<<129,1<<64)]
    scanner=BatchedSATScanDEV(c,backend=b,gpu_device=dev,batch=4)
    assert scanner(states)==BatchedSATScanDEV(c,batch=4)(states)
    assert scanner([])==[]
    with pytest.raises(ValueError):scanner([(1,1)])
    with pytest.raises(ValueError):scanner(states+[states[0]])
    assert BatchedSATScanDEV(CNFDEV(0,[],clause_count=0),backend=b,gpu_device=dev)([(0,0)])==[(0,0,0)]
    assert BatchedSATScanDEV(CNFDEV(0,[()],clause_count=1),backend=b,gpu_device=dev)([(0,0)])==[(0,1,1)]

def test_resume_and_journal(engine,tmp_path):
    c=CNFDEV(2,[(1,2),(1,-2),(-1,2),(-1,-2)],clause_count=4)
    j=SearchProofJournalDEV(tmp_path/'journal',max_records=100) if engine.rank==0 else None
    a=engine.sat(c,max_nodes=1,batch=4,max_records=100,on_checkpoint=j)
    assert a.status=='LIMIT'
    cp=None
    if engine.rank==0:
        cp=SearchProofJournalDEV(j.path,max_records=100).checkpoint;assert cp==a.checkpoint
        assert verify_adaptive_search_checkpoint_dev(c,cp,max_records=100)
    r=engine.sat(c,checkpoint=cp,batch=4,max_records=100,on_checkpoint=j)
    assert r.status=='UNSAT_PROOF_CHECKED_DEV'
    if engine.rank==0:
        recovered=SearchProofJournalDEV(j.path,max_records=100).checkpoint
        assert recovered==r.checkpoint
        assert verify_adaptive_search_checkpoint_dev(c,recovered,require_complete=True,max_records=100)
        with pytest.raises(ValueError):j.append(cp)
        with pytest.raises(ValueError):j.append(replace(recovered,model_sha256='0'*64))
        original=j.path.read_bytes();j.path.write_bytes(original+b'abc')
        with pytest.raises(ValueError):SearchProofJournalDEV(j.path,max_records=100)
        assert SearchProofJournalDEV(j.path,max_records=100,recover_tail=True).checkpoint==recovered
        assert j.path.read_bytes()==original
        j.path.write_bytes(original[:-1]+bytes([original[-1]^1]))
        with pytest.raises(ValueError):SearchProofJournalDEV(j.path,max_records=100,recover_tail=True)

def test_clique_inherited(engine):
    g=GraphCSRDEV(4,[(0,1),(0,2),(1,2),(2,3)],edge_count=4,directed=False)
    a=engine.clique(g,max_records=100,batch=4);assert a.lower==a.upper==3
    if engine.rank==0:assert verify_adaptive_search_checkpoint_dev(g,a.checkpoint,max_records=100,require_complete=True)
