import json
from hashlib import sha256
from itertools import combinations
import pytest
from certified_intervals import (CNFDEV, GraphCSRDEV, DiskShardedModelDEV,
    DiskShardedAsyncSearchDEV, verify_disk_sharded_search_dev, IncrementalShardedAsyncSearchDEV)
from certified_intervals.disk_sharded_model_dev import _scan_batch, _header
from certified_intervals.distributed_search_dev import _cpu_scan

@pytest.mark.parametrize('clauses',[[(1,),(-1,)],[(1,2),(-1,3),(-2,-3)],[],[()]])
def test_sat(tmp_path,clauses):
    m=DiskShardedModelDEV.create_cnf(tmp_path/'model',3,iter(clauses),clause_count=len(clauses),block_bytes=2,cache_bytes=260)
    c=CNFDEV(3,clauses,clause_count=len(clauses))
    states=[(a,b) for a in range(8) for b in range(8) if not a&b]
    assert [tuple(x) for x in _scan_batch(m,states)]==[(x,len(clauses),len(clauses)) if x<len(clauses) else (x,y,z) for x,y,z in (_cpu_scan(c,*s) for s in states)]
    assert m.cache_used_bytes<=m.cache_bytes
    for path in ['proof','ref']:(tmp_path/path).mkdir()
    a=DiskShardedAsyncSearchDEV().sat(m,tmp_path/'proof',depth=1,quantum=1,max_dispatches=1)
    reopened=DiskShardedModelDEV(tmp_path/'model',cache_bytes=260,expected_digest=m.digest)
    a=DiskShardedAsyncSearchDEV().sat(reopened,tmp_path/'proof',depth=1,quantum=1)
    b=IncrementalShardedAsyncSearchDEV().sat(c,tmp_path/'ref',depth=1,quantum=1)
    v=verify_disk_sharded_search_dev(reopened,tmp_path/'proof',depth=1)
    assert a.status==b.status==v.status
    assert v.assignment==a.assignment

@pytest.mark.parametrize('ind',[False,True])
def test_graph(tmp_path,ind):
    edges=[(0,1),(0,2),(1,2),(2,3),(3,4)]
    g=GraphCSRDEV(5,edges,edge_count=len(edges),directed=False)
    m=DiskShardedModelDEV.create_graph(tmp_path/'model',g,block_bytes=2,cache_bytes=258)
    assert m.cache_used_bytes<=258
    for p in ['proof','ref']:(tmp_path/p).mkdir()
    a=DiskShardedAsyncSearchDEV().clique(m,tmp_path/'proof',independent=ind,depth=2,quantum=1)
    b=IncrementalShardedAsyncSearchDEV().clique(g,tmp_path/'ref',independent=ind,depth=2,quantum=1)
    v=verify_disk_sharded_search_dev(m,tmp_path/'proof',kind='clique',independent=ind,depth=2)
    assert a.status==b.status==v.status=='OPTIMAL_PROOF_CHECKED_DEV'
    assert a.lower==a.upper==b.lower==v.lower==v.upper
    assert all(((u,v) in edges)==(not ind) for u,v in combinations(a.vertices,2))

def test_corruption_and_admission(tmp_path):
    d=tmp_path/'model';m=DiskShardedModelDEV.create_cnf(d,3,[(1,),(2,)],clause_count=2,block_bytes=2,cache_bytes=258)
    # Open ends with block 1 cached; changed block 0 must fail on cache miss.
    (d/'00000000.bin').write_bytes(b'\x00\x00')
    with pytest.raises(ValueError,match='checksum'):m[0]
    with pytest.raises(ValueError,match='checksum'):DiskShardedModelDEV(d,cache_bytes=258)
    with pytest.raises(MemoryError):DiskShardedModelDEV(d,max_workspace_bytes=10)
    with pytest.raises(ValueError,match='unexpected'):DiskShardedModelDEV(d,expected_digest='0'*64)

def test_asymmetry_even_with_recomputed_hash(tmp_path):
    d=tmp_path/'model';g=GraphCSRDEV(2,[(0,1)],edge_count=1,directed=False)
    DiskShardedModelDEV.create_graph(d,g,block_bytes=1,cache_bytes=257)
    (d/'00000001.bin').write_bytes(b'\0');p=d/'manifest.json';o=json.loads(p.read_text());o['hashes'][1]=sha256(b'\0').hexdigest();o['digest']=sha256(_header('clique',2,2)+b'\x02\0').hexdigest();p.write_text(json.dumps(o))
    with pytest.raises(ValueError,match='asymmetric'):DiskShardedModelDEV(d,cache_bytes=257)

def test_random_small_exact_and_reblocking(tmp_path):
    import random
    rng=random.Random(71202)
    for k in range(12):
        n=5;clauses=[tuple(rng.choice((-1,1))*rng.randrange(1,n+1) for _ in range(rng.randrange(0,5))) for _ in range(rng.randrange(0,10))]
        d=tmp_path/f's{k}';d.mkdir();(d/'proof').mkdir()
        a=DiskShardedModelDEV.create_cnf(d/'a',n,clauses,clause_count=len(clauses),block_bytes=2,cache_bytes=258)
        b=DiskShardedModelDEV.create_cnf(d/'b',n,clauses,clause_count=len(clauses),block_bytes=6,cache_bytes=262)
        assert a.digest==b.digest
        DiskShardedAsyncSearchDEV().sat(a,d/'proof',depth=2,quantum=2,max_dispatches=1)
        r=DiskShardedAsyncSearchDEV().sat(b,d/'proof',depth=2,quantum=2)
        exact=[x for x in range(1<<n) if all(any(bool(x&(1<<(abs(l)-1)))==(l>0) for l in cl) for cl in clauses)]
        assert (r.assignment in exact) if exact else r.status=='UNSAT_PROOF_CHECKED_DEV'
        assert verify_disk_sharded_search_dev(b,d/'proof',depth=2).status==r.status
        edges=[e for e in combinations(range(n),2) if rng.random()<0.5];es=set(edges)
        g=GraphCSRDEV(n,edges,edge_count=len(edges),directed=False)
        m=DiskShardedModelDEV.create_graph(d/'g',g,block_bytes=1,cache_bytes=257)
        for ind in (False,True):
            p=d/f'graph{ind}';p.mkdir()
            r=DiskShardedAsyncSearchDEV().clique(m,p,independent=ind,depth=2,quantum=2)
            exact=max(x.bit_count() for x in range(1<<n) if all((e in es)==(not ind) for e in combinations([i for i in range(n) if x&(1<<i)],2)))
            assert r.status=='OPTIMAL_PROOF_CHECKED_DEV' and r.lower==r.upper==exact
            assert verify_disk_sharded_search_dev(m,p,kind='clique',independent=ind,depth=2).lower==exact
