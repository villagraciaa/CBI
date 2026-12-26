from random import Random
import numpy as np
import pytest
from certified_intervals import CNFDEV,verify_cdcl_dev
from certified_intervals.stage71_acceleration_dev import _solve_watched_cdcl
from certified_intervals.stage71_resident_watch_dev import _resident_watch_proposer,solve_gpu_resident_watched_cdcl_dev


def test_resident_watch_parity():
    rng=Random(1055)
    for k in range(100):
        n=rng.randrange(1,8);cs=[tuple(s*(j+1) for j in range(n) for s in (-1,1) if rng.random()<.2) for _ in range(rng.randrange(1,25))]
        if k%4==0:cs=[tuple(j+1 if not x>>j&1 else -j-1 for j in range(n)) for x in range(1<<n)]
        c=CNFDEV(n,cs,clause_count=len(cs));kw=dict(max_clause_visits=1000000,max_learned=1000,max_workspace_bytes=2**28)
        prop,stats=_resident_watch_proposer(np,n,len(cs)+1000,1+k%13)
        z=_solve_watched_cdcl(c,**kw,proposer=prop);ref=_solve_watched_cdcl(c,**kw)
        assert z.status==ref.status and z.status!='LIMIT' and verify_cdcl_dev(c,z)
        assert stats['clause_rows_uploaded']<=len(cs)+len(z.proof)


def test_resident_payload_reuse():
    n=129;db=[(1|(1<<64)|(1<<128),0),(0,1|(1<<65))];watch=[[0,128],[1,131]]
    prop,stats=_resident_watch_proposer(np,n,4,1);tick=lambda _:None
    for _ in range(20):
        assert prop(db,watch,[0],0,0,1,n,tick)=={0:256}
    db.append((1|(1<<67)|(1<<100),0));watch.append([0,134])
    assert prop(db,watch,[0,2],0,0,1,n,tick)=={0:256,2:200}
    assert stats['clause_rows_uploaded']==3 and stats['bucket_rows_examined']==22
    with pytest.raises(ValueError):prop(list(db),watch,[0],0,0,1,n,tick)
    c=CNFDEV(1,[(1,)],clause_count=1)
    with pytest.raises(MemoryError):solve_gpu_resident_watched_cdcl_dev(c,max_workspace_bytes=1)


def test_real_gpu_resident_watch():
    import os
    if os.environ.get('CBI_TEST_CUDA')!='1':pytest.skip('real CUDA opt-in')
    import cupy
    c=CNFDEV(4,[(1,2),(-1,2),(1,-2),(-1,-2)],clause_count=4)
    z=solve_gpu_resident_watched_cdcl_dev(c,max_learned=100)
    assert z.status=='UNSAT' and verify_cdcl_dev(c,z)
