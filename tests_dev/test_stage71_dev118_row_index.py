"""Exact ordered RUP posting-index parity and actual MPI benchmark."""
from pathlib import Path
from random import Random
from itertools import product
from statistics import median
from time import perf_counter
import json,shutil,sys
import pytest
from certified_intervals.stage71_block_frontier_dev import _BlockFrontier,_summarize,_build_block_frontier
from certified_intervals.stage71_row_frontier_dev import _row_index,_row_reserve
from certified_intervals.stage71_paged_cnf_dev import _PagedCNF,_new_clause_db
from certified_intervals.stage71_proof_search_dev import verify_cdcl_dev,CDCLDEVResult
from certified_intervals import RankLocalModelDEV,DiskShardedModelDEV
from test_stage71_dev116_block_frontier import Mock,run

def test_ordered_index_parity():
    rng=Random(118);clauses=[(sum(1<<i for i,x in enumerate(a) if x==1),sum(1<<i for i,x in enumerate(a) if x==2)) for a in product(range(3),repeat=3)]
    checks=limits=0
    for case in range(300):
        m=Mock([(rng.randrange(8),rng.randrange(8)) for _ in range(rng.randrange(24))]);data=[m._block(i) for i in m.hashes];summary=tuple(_summarize(b,1) for b in data);idx=tuple(_row_index(b,1) for b in data)
        a=_PagedCNF(m,cap=2**28,_frontier=_BlockFrontier(m,summary,65536));b=_PagedCNF(m,cap=2**28,_frontier=_BlockFrontier(m,summary,65536+_row_reserve(m),row_postings=idx))
        for d in range(3):
            task=rng.randrange(1<<d);suffix=tuple(rng.choices(clauses,k=2));aa=_new_clause_db(a.prefix(d,task,2**28),suffix);bb=_new_clause_db(b.prefix(d,task,2**28),suffix)
            for q in clauses:
                assert run(aa,q,False)==run(aa,q,True)==run(bb,q,True);checks+=1
            q=rng.choice(clauses);budget=rng.randrange(1,30);assert run(aa,q,False,budget)==run(bb,q,True,budget);limits+=1
        m._closed=True
        with pytest.raises(ValueError):run(bb,(0,0),True)
    print('PARITY',checks,'BUDGET',limits)

def test_assignment_changes_within_block():
    # First unit assigns x1 true, second row becomes unit and assigns x2 true,
    # third row becomes contradictory; a static initial frontier misses these.
    m=Mock([(1,0),(2,1),(0,2)])
    data=m._block(0);idx=_row_index(data,1)
    b=_PagedCNF(m,cap=2**28,_frontier=_BlockFrontier(m,(_summarize(data,1),),65536,row_postings=(idx,)))
    assert run(_new_clause_db(b),(0,0),True)==(True,3)
    assert verify_cdcl_dev(b,CDCLDEVResult('UNSAT',None,((0,0),),0))

def test_wide_and_dense_parity():
    from test_stage71_dev117_watch_templates import Mock as WideMock
    rng=Random(1181);checks=0
    for n in (0,1,65,129,4096):
        for case in range(12):
            def row():
                p=q=0
                for v in rng.sample(range(n),min(n,rng.randrange(17))):
                    sign=rng.randrange(3);p|=(1<<v) if sign!=1 else 0;q|=(1<<v) if sign!=0 else 0
                return p,q
            m=WideMock(n,[row() for _ in range(21)]);data=[m._block(i) for i in m.hashes]
            idx=tuple(_row_index(b,m.width) for b in data);summary=tuple(_summarize(b,m.width) for b in data)
            a=_PagedCNF(m,cap=2**28,_frontier=_BlockFrontier(m,summary,65536));b=_PagedCNF(m,cap=2**28,_frontier=_BlockFrontier(m,summary,65536+_row_reserve(m),row_postings=idx))
            aa=_new_clause_db(a);bb=_new_clause_db(b)
            for _ in range(15):
                q=row();assert run(aa,q,False)==run(aa,q,True)==run(bb,q,True);checks+=1
    print('WIDE PARITY',checks)


def test_independent_replay_does_not_trust_index():
    m=Mock([(1,0),(0,1)]);data=m._block(0)
    wrong=_BlockFrontier(m,(_summarize(data,1),),65536,row_postings=(({}, {}, 0),))
    view=_PagedCNF(m,cap=2**28,_frontier=wrong)
    assert run(_new_clause_db(view),(0,0),True)[0] is False
    assert verify_cdcl_dev(view,CDCLDEVResult('UNSAT',None,((0,0),),0))


def main(out):
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;r=comm.rank;P=comm.size;out=Path(out);src=out/'source';loc=out/f'rank{r}'
    n=129;rows=[(1,2,129) if j%64==0 else (3,4,129) for j in range(4096)]
    if r==0:out.mkdir(parents=True);DiskShardedModelDEV.create_cnf(src,n,rows,clause_count=len(rows),block_bytes=2176,cache_bytes=4352)
    comm.Barrier();loc.mkdir();shutil.copyfile(src/'manifest.json',loc/'manifest.json');meta=json.loads((loc/'manifest.json').read_text())
    for i in range(r,len(meta['hashes']),P):shutil.copyfile(src/f'{i:08d}.bin',loc/f'{i:08d}.bin')
    comm.Barrier()
    if r==0:shutil.rmtree(src)
    comm.Barrier()
    class CountModel(RankLocalModelDEV):
        __slots__=('reads',)
        def _block(self,i):
            object.__setattr__(self,'reads',getattr(self,'reads',0)+1);return super()._block(i)
    with CountModel(loc,comm=comm,expected_digest=meta['digest'],cache_bytes=4352) as m:
        object.__setattr__(m,'reads',0);front=_build_block_frontier(m,comm,2**28,watch_templates=True,row_index=True);build_reads=m.reads
        assert build_reads==len(range(r,len(m.hashes),P))
        a=_new_clause_db(_PagedCNF(m,cap=2**28,_frontier=_BlockFrontier(m,front.summaries,65536)));b=_new_clause_db(_PagedCNF(m,cap=2**28,_frontier=front))
        qs=[(1,0)]*16;trials=[]
        for _ in range(3):
            object.__setattr__(m,'reads',0);start=perf_counter();ref=[run(a,q,True) for q in qs];old=perf_counter()-start;old_reads=m.reads
            object.__setattr__(m,'reads',0);start=perf_counter();got=[run(b,q,True) for q in qs];new=perf_counter()-start;new_reads=m.reads
            assert ref==got==[(False,4096)]*16
            trials.append(dict(old_s=old,new_s=new,old_reads=old_reads,new_reads=new_reads,clause_visits=sum(x[1] for x in got)))
        # Count decoded rows without changing RUP semantics for the benchmark's constant assignment.
        old_decoded=sum(x is not None for x in a.rup_rows(lambda:(0,1)));new_decoded=sum(x is not None for x in b.rup_rows(lambda:(0,1)))
        assert old_decoded==4096 and new_decoded==64
        with pytest.raises((ValueError,MemoryError)):_build_block_frontier(m,comm,m.logical_bytes+4096,row_index=True)
        receipt=dict(rank=r,ranks=P,status='PASS',build_reads=build_reads,old_decoded=old_decoded,new_decoded=new_decoded,logical_reserve=front.logical_bytes,trials=trials,median_old_s=median(x['old_s'] for x in trials),median_new_s=median(x['new_s'] for x in trials))
    (out/f'rank-{r}.json').write_text(json.dumps(receipt,indent=2)+'\n');comm.Barrier()
    if r==0:print('ROW INDEX PASS',P,receipt,flush=True)

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[2]=='--integration':
        import test_stage71_dev114_rank_local_cdcl as original
        fn=original.async_rank_local_prefix_cdcl_dev
        original.async_rank_local_prefix_cdcl_dev=lambda *a,**kw:fn(*a,**kw,occurrence_frontier=True,watch_templates=True,row_index=True)
        original.main(sys.argv[1])
    else:main(sys.argv[1])
