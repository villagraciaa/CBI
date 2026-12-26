"""DEV storage fixtures, not a numerical or distributed certification suite."""
import hashlib
import json
import pytest
from certified_intervals import CNFDEV, GraphCSRDEV, IncrementalShardedAsyncSearchDEV, verify_incremental_sharded_search_dev, ShardedAsyncSearchDEV

def test_incremental_resume(tmp_path):
    c=CNFDEV(2,[(1,2),(1,-2),(-1,2),(-1,-2)],clause_count=4)
    e=IncrementalShardedAsyncSearchDEV();o=dict(depth=1,quantum=1,batch=2,max_records=100)
    assert e.sat(c,tmp_path,max_dispatches=1,**o).status=='LIMIT'
    old={p:p.read_bytes() for p in tmp_path.rglob('*.seg.[0-9]*')}
    assert old
    r=e.sat(c,tmp_path,**o)
    assert r.status=='UNSAT_PROOF_CHECKED_DEV' and r.completed==2
    assert all(p.read_bytes()==b for p,b in old.items())
    v=verify_incremental_sharded_search_dev(c,tmp_path,depth=1,max_records=100)
    assert v.status==r.status
    p=sorted(tmp_path.rglob('*.seg.[0-9]*'))[0];p.unlink()
    with pytest.raises(ValueError):verify_incremental_sharded_search_dev(c,tmp_path,depth=1,max_records=100)

def test_sat_witness_only_and_graph(tmp_path):
    e=IncrementalShardedAsyncSearchDEV()
    c=CNFDEV(0,[],clause_count=0)
    assert e.sat(c,tmp_path).status=='SAT_CANDIDATE'
    assert verify_incremental_sharded_search_dev(c,tmp_path).assignment==0
    g=GraphCSRDEV(4,[(0,1),(1,2),(0,2),(2,3)],edge_count=4,directed=False)
    for ind,k in [(False,3),(True,2)]:
        r=e.clique(g,tmp_path,independent=ind,depth=2,quantum=1,max_records=100)
        assert r.status=='OPTIMAL_PROOF_CHECKED_DEV' and r.lower==r.upper==k
        assert verify_incremental_sharded_search_dev(g,tmp_path,kind='clique',independent=ind,depth=2,max_records=100).lower==k

def test_semantic_tamper(tmp_path):
    c=CNFDEV(1,[(1,),(-1,)],clause_count=2)
    e=IncrementalShardedAsyncSearchDEV();e.sat(c,tmp_path)
    p=next(tmp_path.rglob('*.seg.[0-9]*'));obj=json.loads(p.read_bytes().split(b'\n',1)[1]);obj['delta'][0][1]=0
    b=json.dumps(obj).encode();p.write_bytes(hashlib.sha256(b).hexdigest().encode()+b'\n'+b)
    with pytest.raises(ValueError):verify_incremental_sharded_search_dev(c,tmp_path)

def test_legacy_rejected(tmp_path):
    c=CNFDEV(1,[(1,),(-1,)],clause_count=2)
    ShardedAsyncSearchDEV().sat(c,tmp_path)
    with pytest.raises(ValueError):IncrementalShardedAsyncSearchDEV().sat(c,tmp_path)
