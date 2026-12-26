"""Byte-bounded owner posting LRU, MPI parity and timing."""
import json, shutil, sys
from pathlib import Path
from time import perf_counter
from statistics import median
import pytest
from certified_intervals import DiskShardedModelDEV, RankLocalModelDEV
from certified_intervals.stage71_owner_postings_dev import (
    _build_owner_postings,_attach_owner_postings,_posting_charge)
from certified_intervals.stage71_block_frontier_dev import _build_block_frontier
from certified_intervals.stage71_paged_cnf_dev import _PagedCNF,_new_clause_db
from test_stage71_dev116_block_frontier import run


def test_charge():
    for rows in (1,7,8,9,32,65,4096):
        w=(rows+7)//8
        for s in (0,1,3,100,8192):
            assert _posting_charge(rows,w+s*(w+2))==1024+(s+1)*(512+16*w)


def main(path):
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;r=comm.rank;P=comm.size
    out=Path(path).absolute();src=out/'src';loc=out/f'rank{r}'
    n=129;rows=[(1,2,129) if j%64==0 else (3,4,129) for j in range(4096)]
    if r==0:
        out.mkdir(parents=True);DiskShardedModelDEV.create_cnf(src,n,rows,clause_count=len(rows),block_bytes=2176,cache_bytes=4352)
    comm.Barrier();loc.mkdir();shutil.copyfile(src/'manifest.json',loc/'manifest.json')
    meta=json.loads((loc/'manifest.json').read_text())
    for i in range(r,len(meta['hashes']),P):shutil.copyfile(src/f'{i:08d}.bin',loc/f'{i:08d}.bin')
    comm.Barrier()
    if r==0:shutil.rmtree(src)
    comm.Barrier()
    with RankLocalModelDEV(loc,comm=comm,expected_digest=meta['digest'],cache_bytes=4352) as m:
        base=_build_block_frontier(m,comm,2**28,watch_templates=True)
        rep=_build_block_frontier(m,comm,2**28,watch_templates=True,row_index=True)
        ref=_new_clause_db(_PagedCNF(m,cap=2**28,_frontier=rep))
        with _build_owner_postings(m,comm,2**28,base) as cold:
            charge=[_posting_charge(min(m.rows_per_block,m.count-i*m.rows_per_block),row[1]) for i,row in enumerate(cold.directory)]
            with pytest.raises(ValueError):
                _build_owner_postings(m,comm,m.logical_bytes+base.logical_bytes+cold.logical_bytes+4096,base,cache_bytes=1)
            if P>1:
                with pytest.raises(ValueError):_build_owner_postings(m,comm,2**28,base,cache_bytes=r)
            with _build_owner_postings(m,comm,2**28,base,cache_bytes=1) as bypass:
                assert bypass[0]==cold[0];assert bypass[0]==cold[0]
                assert bypass.cache_used==bypass.cache_hits==0 and bypass.cache_misses==2
            with _build_owner_postings(m,comm,2**28,base,cache_bytes=charge[0]+charge[1]) as tiny:
                assert tiny[0]==rep.row_postings[0];assert tiny[1]==rep.row_postings[1]
                assert tiny[0]==rep.row_postings[0]
                assert tiny[2]==rep.row_postings[2]
                assert tiny.cache_used<=tiny.cache_bytes and tiny.cache_hits==1 and tiny.cache_evictions>=1
                assert 1 not in tiny._cache
                with pytest.raises(TypeError):tiny[0][0][0]=0
                # Cold corruption check: evict all, then reject a tampered block.
                tiny._cache.clear();tiny.cache_used=0
                comm.Barrier()
                if r==0:tiny.owned[0]^=1;tiny.win.Sync()
                comm.Barrier()
                with pytest.raises(ValueError,match='checksum'):tiny[0]
                comm.Barrier()
                if r==0:tiny.owned[0]^=1;tiny.win.Sync()
                comm.Barrier();assert tiny[0]==rep.row_postings[0]
            with pytest.raises(ValueError,match='closed'):tiny[0]
            # Full budget for this fixture, not globally preloaded; working set populated lazily.
            with _build_owner_postings(m,comm,2**28,base,cache_bytes=sum(charge)) as hot:
                a=_new_clause_db(_PagedCNF(m,cap=2**28,_frontier=_attach_owner_postings(base,cold)))
                b=_new_clause_db(_PagedCNF(m,cap=2**28,_frontier=_attach_owner_postings(base,hot)))
                assert hot.logical_bytes-cold.logical_bytes==sum(charge)
                queries=[(1,0),(0,1),(3,0),(0,3),(0,0)]+[(i,j) for i in range(8) for j in range(8)]
                for q in queries:
                    assert run(ref,q,False)==run(a,q,True)==run(b,q,True)
                    assert run(ref,q,True,17)==run(b,q,True,17)
                assert hot.cache_used<=hot.cache_bytes
                trials=[]
                for t in range(5):
                    rec={}
                    for label,db,store in ((('uncached',a,cold),('cached',b,hot)) if t%2==0 else (('cached',b,hot),('uncached',a,cold))):
                        m._cache.clear();object.__setattr__(m,'_used',0)
                        # Include cold posting-cache fill in every trial.
                        store._cache.clear();store.cache_used=0
                        before=(store.remote_gets,store.remote_bytes,store.cache_hits,store.cache_misses)
                        comm.Barrier();start=perf_counter()
                        assert [run(db,(1,0),True) for _ in range(16)]==[(False,4096)]*16
                        elapsed=perf_counter()-start
                        rec[label+'_max_s']=comm.allreduce(elapsed,op=MPI.MAX)
                        for k,v0,v1 in zip(('remote_gets','remote_bytes','hits','misses'),before,(store.remote_gets,store.remote_bytes,store.cache_hits,store.cache_misses)):
                            rec[label+'_'+k]=v1-v0
                    trials.append(rec)
                record=dict(status='PASS',rank=r,ranks=P,blocks=len(m.hashes),parity_queries=len(queries),cache_bytes=hot.cache_bytes,cache_used=hot.cache_used,cache_evictions=hot.cache_evictions,uncached_logical=base.logical_bytes+cold.logical_bytes,cached_logical=base.logical_bytes+hot.logical_bytes,replicated_logical=rep.logical_bytes,trials=trials,uncached_median_max_s=median(t['uncached_max_s'] for t in trials),cached_median_max_s=median(t['cached_max_s'] for t in trials))
            assert hot.cache_used==0
    (out/f'rank-{r}.json').write_text(json.dumps(record,indent=2)+'\n');comm.Barrier()
    if r==0:print('POSTING CACHE PASS',P,record,flush=True)

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[2]=='--integration':
        import test_stage71_dev114_rank_local_cdcl as original
        fn=original.async_rank_local_prefix_cdcl_dev
        original.async_rank_local_prefix_cdcl_dev=lambda *a,**kw:fn(*a,**kw,occurrence_frontier=True,watch_templates=True,row_index=True,sharded_row_index=True,posting_cache_bytes=32768)
        original.main(sys.argv[1])
    else:main(sys.argv[1])
