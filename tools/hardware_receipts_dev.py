"""Per-rank pytest receipts for explicit DEV hardware campaigns."""
import json,os,sys
from pathlib import Path
import pytest

rank=0;size=1;gpu=None;reports=[]
def pytest_sessionstart(session):
    global rank,size,gpu
    expect=int(os.environ['CBI_RECEIPT_RANKS'])
    if expect>1:
        from mpi4py import MPI
        rank=MPI.COMM_WORLD.Get_rank();size=MPI.COMM_WORLD.Get_size()
    if size!=expect:raise pytest.UsageError('unexpected MPI world size')
    if os.environ['CBI_RECEIPT_MODE'] in ('gpu','hybrid'):
        import cupy as cp
        # One allocated visible device is sufficient for small parity fixtures;
        # all ranks may share that device. This is NOT a scaling benchmark.
        device=int(os.environ.get('CBI_GPU_DEVICE','0'))
        cp.cuda.Device(device).use();a=cp.arange(4,dtype=cp.int64)
        if int(cp.sum(a).get())!=6:raise pytest.UsageError('GPU smoke failure')
        gpu={'device':device,'runtime':cp.cuda.runtime.runtimeGetVersion(),'cupy':cp.__version__}

def pytest_runtest_logreport(report):
    reports.append({'nodeid':report.nodeid,'phase':report.when,'outcome':report.outcome})

def pytest_sessionfinish(session,exitstatus):
    if 'CBI_RECEIPT_DIR' not in os.environ:return
    path=Path(os.environ['CBI_RECEIPT_DIR'])/f'rank_{rank}.json'
    data={'rank':rank,'size':size,'mode':os.environ['CBI_RECEIPT_MODE'],'nonce':os.environ['CBI_RECEIPT_NONCE'],'exitstatus':int(exitstatus),'gpu':gpu,'python':sys.version,'reports':reports}
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,sort_keys=True));os.replace(tmp,path)
