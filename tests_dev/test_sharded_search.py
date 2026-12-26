"""Deferred serial/MPI/GPU source fixtures; shared filesystem required in MPI."""
import hashlib,json,os,shutil,tempfile
from pathlib import Path
import pytest
from certified_intervals import (CNFDEV,GraphCSRDEV,ShardedAsyncSearchDEV,verify_sharded_search_dev)

@pytest.fixture(params=['cpu','gpu'])
def engine(request):
    b=request.param
    if b=='gpu' and os.getenv('CBI_TEST_GPU')!='1':pytest.skip('GPU campaign only')
    comm=None
    if os.getenv('CBI_TEST_MPI')=='1':
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    dev=int(os.environ['CBI_GPU_DEVICE']) if b=='gpu' and 'CBI_GPU_DEVICE' in os.environ else None
    return ShardedAsyncSearchDEV(comm=comm,backend=b,gpu_device=dev)

@pytest.fixture
def directory(engine):
    comm=engine.comm
    p=tempfile.mkdtemp(prefix='cbi-shards-',dir=os.getenv('CBI_SHARED_TEST_DIR')) if engine.rank==0 else None
    if comm is not None:p=comm.bcast(p,root=0)
    yield Path(p)
    if comm is not None:comm.Barrier()
    if engine.rank==0:shutil.rmtree(p)
    if comm is not None:comm.Barrier()

def test_unsat_resume_and_replay(engine,directory):
    c=CNFDEV(2,[(1,2),(1,-2),(-1,2),(-1,-2)],clause_count=4)
    opts=dict(depth=1,max_records=100,batch=4,quantum=1)
    a=engine.sat(c,directory,max_dispatches=1,**opts)
    assert a.status=='LIMIT'
    r=engine.sat(c,directory,**opts)
    assert r.status=='UNSAT_PROOF_CHECKED_DEV' and r.completed==r.tasks==2
    v=verify_sharded_search_dev(c,directory,comm=engine.comm,depth=1,max_records=100)
    assert v.status==r.status and v.completed==2
    if engine.rank==0:next(directory.glob('*.proof')).unlink()
    if engine.comm is not None:engine.comm.Barrier()
    assert verify_sharded_search_dev(c,directory,comm=engine.comm,depth=1,max_records=100).status=='LIMIT'

def test_sat(engine,directory):
    c=CNFDEV(3,[(1,),(-2,),(3,)],clause_count=3)
    r=engine.sat(c,directory,depth=2,batch=4,quantum=2,max_records=100)
    assert r.status=='SAT_CANDIDATE' and r.assignment==5

def test_clique_and_independent(engine,directory):
    g=GraphCSRDEV(4,[(0,1),(0,2),(1,2),(2,3)],edge_count=4,directed=False)
    for ind,k in [(False,3),(True,2)]:
        r=engine.clique(g,directory,depth=2,independent=ind,quantum=1,batch=4,max_records=100)
        assert r.status=='OPTIMAL_PROOF_CHECKED_DEV' and r.lower==r.upper==k
        v=verify_sharded_search_dev(g,directory,kind='clique',depth=2,independent=ind,comm=engine.comm,max_records=100)
        assert v.status==r.status and v.lower==v.upper==k

def test_tampering(engine,directory):
    c=CNFDEV(1,[(1,),(-1,)],clause_count=2)
    r=engine.sat(c,directory,depth=0,max_records=100)
    assert r.status=='UNSAT_PROOF_CHECKED_DEV'
    if engine.rank==0:
        p=next(directory.glob('*.proof'));obj=json.loads(p.read_bytes().split(b'\n',1)[1]);obj['records'][0][1]=0
        body=json.dumps(obj).encode();p.write_bytes(hashlib.sha256(body).hexdigest().encode()+b'\n'+body)
    if engine.comm is not None:engine.comm.Barrier()
    with pytest.raises(ValueError):verify_sharded_search_dev(c,directory,comm=engine.comm,max_records=100)
