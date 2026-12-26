"""Bounded model-scan cache parity, exact identities, and MPI read benchmark."""
from pathlib import Path
from itertools import product
from time import perf_counter
from statistics import median
import json, shutil, sys
import pytest
from certified_intervals import CNFDEV, DiskShardedModelDEV, RankLocalModelDEV
from certified_intervals.stage71_paged_cnf_dev import _PagedCNF,_already_original,_CACHE_RESERVE
from certified_intervals.stage71_persistent_dev import _identity
from certified_intervals.stage71_acceleration_dev import _prefix_cnf

class MockModel:
    kind='sat';n=9;width=2;count=3;logical_bytes=4096;max_workspace_bytes=2**28;_closed=False
    rows=((1,0),(0,2),(256,256));hashes=('a','b','c')
    def __init__(self):self.reads=0
    def _block(self,i):
        self.reads+=1;return b''.join(x.to_bytes(2,'little') for x in self.rows[i])
    def __iter__(self):
        for i in range(3):
            b=self._block(i);yield int.from_bytes(b[:2],'little'),int.from_bytes(b[2:],'little')
    def __getitem__(self,i):return self.rows[i]

def test_cache_scope_and_limits():
    m=MockModel();a=_PagedCNF(m,cap=2**28);r=CNFDEV(9,[(1,),(-2,),(9,-9)],clause_count=3)
    for d in range(5):
        for t in range(1<<d):
            b=a.prefix(d,t,2**28);c=_prefix_cnf(r,d,t,2**28)
            assert _identity(b,0)==_identity(c,0)
    assert m.reads==15
    for d in range(25):assert _identity(a,d)==_identity(r,d)
    assert len(a._scan_cache.hashes)==16
    assert _identity(a,0)==_identity(r,0)
    for p in range(40):assert _already_original(a,(p,0))==((p,0) in m.rows)
    assert len(a._scan_cache.members)==32
    before=m.reads;assert not _already_original(a,(39,0));assert m.reads==before
    assert _already_original(a.prefix(2,0,2**28),(0,1))
    assert not _already_original(a.prefix(2,3,2**28),(0,1))
    b=_PagedCNF(m,cap=8192);assert b._scan_cache is None;assert _identity(b,0)==_identity(r,0)
    assert _already_original(b,(1,0))
    m2=MockModel()
    with pytest.raises(ValueError):_PagedCNF(m2,cap=2**28,_cache=a._scan_cache)
    m._closed=True
    with pytest.raises(ValueError):_identity(a,0)
    with pytest.raises(ValueError):_already_original(a,(39,0))

def main(out):
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;r=comm.rank;P=comm.size;out=Path(out);src=out/'source';loc=out/f'rank{r}'
    if r==0:out.mkdir(parents=True);DiskShardedModelDEV.create_cnf(src,9,[tuple(i+1 if not x>>i&1 else -i-1 for i in range(9)) for x in range(512)],clause_count=512,block_bytes=16,cache_bytes=272)
    comm.Barrier();loc.mkdir();shutil.copyfile(src/'manifest.json',loc/'manifest.json');meta=json.loads((loc/'manifest.json').read_text())
    for i in range(r,len(meta['hashes']),P):shutil.copyfile(src/f'{i:08d}.bin',loc/f'{i:08d}.bin')
    comm.Barrier()
    if r==0:shutil.rmtree(src)
    comm.Barrier()
    class CountModel(RankLocalModelDEV):
        __slots__=('reads',)
        def _block(self,i):
            object.__setattr__(self,'reads',getattr(self,'reads',0)+1);return super()._block(i)
    from hashlib import sha256
    from struct import pack
    def old(c,d):
        w=max(1,(c.n+7)//8);h=sha256(b'CBI-CDCL-PREFIX-1'+pack('<IIQ',c.n,d,len(c.clauses)))
        for p,q in c.clauses:h.update(p.to_bytes(w,'little'));h.update(q.to_bytes(w,'little'))
        return h.hexdigest(),w
    with CountModel(loc,comm=comm,expected_digest=meta['digest'],cache_bytes=272) as m:
        trials=[]
        for rep in range(3):
            a=_PagedCNF(m,cap=2**28);views=[a.prefix(4,t,2**28) for t in range(16)]
            queries=[(1,0),(0,1),(511,0),(0,511)]*8
            object.__setattr__(m,'reads',0);t0=perf_counter();ref=[old(b,0) for b in views]*1;ref+=[old(b,0) for b in views];refm=[q in a.clauses for q in queries];dt0=perf_counter()-t0;c0=m.reads
            object.__setattr__(m,'reads',0);t0=perf_counter();got=[_identity(b,0) for b in views]+[_identity(b,0) for b in views];gotm=[_already_original(a,q) for q in queries];dt1=perf_counter()-t0;c1=m.reads
            assert ref==got and refm==gotm and c1<c0
            trials.append(dict(old_reads=c0,new_reads=c1,old_s=dt0,new_s=dt1))
        receipt=dict(rank=r,ranks=P,status='PASS',blocks=len(m.hashes),trials=trials,median_old_s=median(x['old_s'] for x in trials),median_new_s=median(x['new_s'] for x in trials))
    (out/f'rank-{r}.json').write_text(json.dumps(receipt,indent=2)+'\n');comm.Barrier()
    if r==0:print('SCAN CACHE PASS',P,receipt,flush=True)
if __name__=='__main__':main(sys.argv[1])
