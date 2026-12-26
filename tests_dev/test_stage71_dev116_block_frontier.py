"""DEV116 exact block frontier parity, budget preservation, real MPI benchmark."""
from itertools import product
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
import json,shutil,sys
import pytest
from certified_intervals.stage71_block_frontier_dev import _BlockFrontier,_summarize,_build_block_frontier
from certified_intervals.stage71_paged_cnf_dev import _PagedCNF,_new_clause_db
from certified_intervals.stage71_proof_search_dev import _rup,_Limit,verify_cdcl_dev,CDCLDEVResult
from certified_intervals import RankLocalModelDEV,DiskShardedModelDEV

class Mock:
    kind='sat';n=3;width=1;rowbytes=2;rows_per_block=3;logical_bytes=4096;max_workspace_bytes=2**28;_closed=False
    def __init__(self,rows):
        self.rows=tuple(rows);self.count=len(rows);self.hashes=tuple(range((self.count+2)//3));self.reads=0
    def _block(self,i):
        self.reads+=1;return bytes(x for row in self.rows[3*i:3*i+3] for x in row)
    def __iter__(self):
        for i in self.hashes:
            b=self._block(i);yield from zip(b[::2],b[1::2])
    def __getitem__(self,i):return self.rows[i]


def run(db,cl,enabled,budget=100000):
    visits=0
    def tick():
        nonlocal visits
        visits+=1
        if visits>budget:raise _Limit
    try:r=_rup(db,cl,db.base.model.n,tick,use_frontier=enabled)
    except _Limit:r='LIMIT'
    return r,visits


def test_exact_frontier_parity():
    rng=Random(116);clauses=[(sum(1<<i for i,x in enumerate(a) if x==1),sum(1<<i for i,x in enumerate(a) if x==2)) for a in product(range(3),repeat=3)]
    for case in range(300):
        rows=[(rng.randrange(8),rng.randrange(8)) for _ in range(rng.randrange(18))];m=Mock(rows)
        front=_BlockFrontier(m,tuple(_summarize(m._block(i),1) for i in m.hashes),65536)
        a=_PagedCNF(m,cap=2**28,_frontier=front)
        for d in range(3):
            t=rng.randrange(1<<d);db=_new_clause_db(a.prefix(d,t,2**28),tuple(rng.choices(clauses,k=2)))
            for cl in clauses:
                assert run(db,cl,False)==run(db,cl,True)
            cl=rng.choice(clauses);budget=rng.randrange(1,12)
            assert run(db,cl,False,budget)==run(db,cl,True,budget)
        with pytest.raises(ValueError):_PagedCNF(Mock(rows),cap=2**28,_frontier=front)
        m._closed=True
        with pytest.raises(ValueError):run(db,(0,0),True)


def test_independent_replay_ignores_frontier():
    m=Mock([(1,0),(0,1)])
    wrong=_BlockFrontier(m,((0,0,False),),65536)
    a=_PagedCNF(m,cap=2**28,_frontier=wrong)
    db=_new_clause_db(a)
    assert run(db,(0,0),True)[0] is False
    assert verify_cdcl_dev(a,CDCLDEVResult("UNSAT",None,((0,0),),0))
    with pytest.raises(MemoryError):_PagedCNF(m,cap=8192,_frontier=wrong)

def main(out):
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;r=comm.rank;P=comm.size;out=Path(out);src=out/'source';loc=out/f'rank{r}'
    rows=[(3,4)]*510+[(1,2),(1,-2)]
    if r==0:out.mkdir(parents=True);DiskShardedModelDEV.create_cnf(src,9,rows,clause_count=len(rows),block_bytes=16,cache_bytes=272)
    comm.Barrier();loc.mkdir();shutil.copyfile(src/'manifest.json',loc/'manifest.json');meta=json.loads((loc/'manifest.json').read_text())
    for i in range(r,len(meta['hashes']),P):shutil.copyfile(src/f'{i:08d}.bin',loc/f'{i:08d}.bin')
    comm.Barrier()
    if r==0:shutil.rmtree(src)
    comm.Barrier()
    class CountModel(RankLocalModelDEV):
        __slots__=('reads',)
        def _block(self,i):
            object.__setattr__(self,'reads',getattr(self,'reads',0)+1);return super()._block(i)
    with CountModel(loc,comm=comm,expected_digest=meta['digest'],cache_bytes=272) as m:
        object.__setattr__(m,'reads',0);front=_build_block_frontier(m,comm,2**28);build_reads=m.reads
        assert build_reads==len(range(r,len(m.hashes),P))
        a=_PagedCNF(m,cap=2**28,_frontier=front);db=_new_clause_db(a)
        qs=[(1,0),(0,1),(0,0)]*16;trials=[]
        for _ in range(3):
            object.__setattr__(m,'reads',0);t=perf_counter();ref=[run(db,q,False) for q in qs];old=perf_counter()-t;old_reads=m.reads
            object.__setattr__(m,'reads',0);t=perf_counter();got=[run(db,q,True) for q in qs];new=perf_counter()-t;new_reads=m.reads
            assert ref==got and old_reads>new_reads and ref[:3]==[(True,512),(False,512),(False,512)]
            trials.append(dict(old_s=old,new_s=new,old_reads=old_reads,new_reads=new_reads,clause_visits=sum(x[1] for x in got)))
        # Final verifier must ignore frontier hints. Deliberately replace all
        # metadata by incorrect empty summaries and show invalid UNSAT rejected.
        wrong=_BlockFrontier(m,tuple((0,0,False) for _ in m.hashes),front.logical_bytes)
        bad=_PagedCNF(m,cap=2**28,_frontier=wrong)
        assert not verify_cdcl_dev(bad,CDCLDEVResult('UNSAT',None,((0,0),),0))
        receipt=dict(rank=r,ranks=P,status='PASS',build_reads=build_reads,trials=trials,median_old_s=median(x['old_s'] for x in trials),median_new_s=median(x['new_s'] for x in trials))
    (out/f'rank-{r}.json').write_text(json.dumps(receipt,indent=2)+'\n');comm.Barrier()
    if r==0:print('BLOCK FRONTIER PASS',P,receipt,flush=True)

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[2]=='--integration':
        import test_stage71_dev114_rank_local_cdcl as original
        fn=original.async_rank_local_prefix_cdcl_dev
        original.async_rank_local_prefix_cdcl_dev=lambda *a,**kw:fn(*a,**kw,occurrence_frontier=True)
        original.main(sys.argv[1])
    else:main(sys.argv[1])
