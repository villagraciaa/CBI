"""Sparse owner-only posting window qualification and resident replay."""
from pathlib import Path
from random import Random
import json, shutil, sys
from time import perf_counter
from statistics import median
import pytest
from certified_intervals import DiskShardedModelDEV,RankLocalModelDEV
from certified_intervals.stage71_owner_postings_dev import (_encode_postings,_decode_postings,_owner_reserve,_build_owner_postings,_attach_owner_postings)
from certified_intervals.stage71_row_frontier_dev import _row_index,_row_reserve
from certified_intervals.stage71_block_frontier_dev import _build_block_frontier
from certified_intervals.stage71_paged_cnf_dev import _PagedCNF,_new_clause_db
from test_stage71_dev116_block_frontier import run


def test_codec_exact():
    rng=Random(120);checks=0
    for n in (0,1,3,65,129,4096):
        w=max(1,(n+7)//8)
        for rows in (1,7,8,9,31,32,33,65):
            for _ in range(10):
                data=bytearray()
                for j in range(rows):
                    p=q=0
                    for i in rng.sample(range(n),min(n,rng.randrange(8))):
                        sign=rng.randrange(3);p|=(1<<i) if sign!=1 else 0;q|=(1<<i) if sign!=0 else 0
                    data+=p.to_bytes(w,'little')+q.to_bytes(w,'little')
                idx=_row_index(data,w);raw=_encode_postings(idx,rows)
                assert _decode_postings(raw,rows,n)==idx
                assert len(raw)<=((rows+7)//8)+2*n*(2+(rows+7)//8)
                checks+=1
    print('CODEC PARITY',checks)
    for raw in (b'',b'\x00\x01',b'\x80',b'\x00\x02\x00\x01',b'\x00\x00\x00\x00',b'\x00\x00\x00\x01\x00\x00\x01'):
        with pytest.raises(ValueError):_decode_postings(raw,1,1)


def main(path):
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;r=comm.rank;P=comm.size;out=Path(path).absolute();src=out/'src';loc=out/f'rank{r}'
    n=129;rows=[(1,2,129) if j%64==0 else (3,4,129) for j in range(4096)]
    if r==0:out.mkdir(parents=True);DiskShardedModelDEV.create_cnf(src,n,rows,clause_count=len(rows),block_bytes=2176,cache_bytes=4352)
    comm.Barrier();loc.mkdir();shutil.copyfile(src/'manifest.json',loc/'manifest.json');meta=json.loads((loc/'manifest.json').read_text())
    for i in range(r,len(meta['hashes']),P):shutil.copyfile(src/f'{i:08d}.bin',loc/f'{i:08d}.bin')
    comm.Barrier()
    if r==0:shutil.rmtree(src)
    comm.Barrier()
    with RankLocalModelDEV(loc,comm=comm,expected_digest=meta['digest'],cache_bytes=4352) as m:
        a=_build_block_frontier(m,comm,2**28,watch_templates=True,row_index=True)
        base=_build_block_frontier(m,comm,2**28,watch_templates=True)
        with pytest.raises(ValueError):_build_owner_postings(m,comm,m.logical_bytes+base.logical_bytes+4096,base)
        with _build_owner_postings(m,comm,2**28,base) as store:
            b=_attach_owner_postings(base,store);assert all(store[i]==a.row_postings[i] for i in range(len(m.hashes)))
            expected=sum(len(_encode_postings(p,min(m.rows_per_block,m.count-i*m.rows_per_block))) for i,p in enumerate(a.row_postings))
            assert sum(comm.allgather(len(store.owned)))==expected
            assert len(store.owned)==sum(store.directory[i][1] for i in range(r,len(m.hashes),P))
            aa=_new_clause_db(_PagedCNF(m,cap=2**28,_frontier=a));bb=_new_clause_db(_PagedCNF(m,cap=2**28,_frontier=b))
            rng=Random(1200+r);queries=[(1,0),(0,1),(3,0),(0,3),(0,0)]+[(rng.randrange(32),rng.randrange(32)) for _ in range(16)]
            for q in queries:
                assert run(aa,q,False)==run(aa,q,True)==run(bb,q,True)
                assert run(aa,q,True,17)==run(bb,q,True,17)
            # Tamper one owner byte, publish, test local and remote checksum rejection.
            comm.Barrier()
            if r==0:store.owned[0]^=1;store.win.Sync()
            comm.Barrier()
            with pytest.raises(ValueError,match='checksum'):store[0]
            comm.Barrier()
            if r==0:store.owned[0]^=1;store.win.Sync()
            comm.Barrier();assert store[0]==a.row_postings[0]
            trials=[]
            for t in range(3):
                record={}
                for label,db in ((('replicated',aa),('sharded',bb)) if t%2==0 else (('sharded',bb),('replicated',aa))):
                    m._cache.clear();object.__setattr__(m,'_used',0)
                    before=store.remote_gets;comm.Barrier();start=perf_counter()
                    assert [run(db,(1,0),True) for _ in range(16)]==[(False,4096)]*16
                    elapsed=perf_counter()-start
                    record[label+'_max_s']=comm.allreduce(elapsed,op=MPI.MAX)
                    record[label+'_remote_gets']=store.remote_gets-before
                trials.append(record)
            result=dict(trials=trials,replicated_median_max_s=median(t['replicated_max_s'] for t in trials),sharded_median_max_s=median(t['sharded_max_s'] for t in trials),status='PASS',rank=r,ranks=P,blocks=len(m.hashes),owned=len(store.owned),global_encoded_bytes=expected,replicated_logical=a.logical_bytes,sharded_logical=b.logical_bytes,postings_logical=store.logical_bytes,remote_gets=store.remote_gets,remote_bytes=store.remote_bytes,queries=len(queries),codec_block_comparisons=len(m.hashes))
        with pytest.raises(ValueError,match='closed'):store[0]
    (out/f'rank-{r}.json').write_text(json.dumps(result,indent=2)+'\n');comm.Barrier()
    if r==0:print('OWNER POSTINGS PASS',P,result,flush=True)

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[2]=='--integration':
        import test_stage71_dev114_rank_local_cdcl as original
        fn=original.async_rank_local_prefix_cdcl_dev
        original.async_rank_local_prefix_cdcl_dev=lambda *a,**kw:fn(*a,**kw,occurrence_frontier=True,watch_templates=True,row_index=True,sharded_row_index=True)
        original.main(sys.argv[1])
    else:main(sys.argv[1])
