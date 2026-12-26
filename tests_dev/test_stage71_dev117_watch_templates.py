"""Owner-built watch template parity and MPI scan-cost fixture."""
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
import json,shutil,sys
import pytest
from certified_intervals import CNFDEV,DiskShardedModelDEV,RankLocalModelDEV
from certified_intervals.stage71_block_frontier_dev import _BlockFrontier,_summarize,_build_block_frontier
from certified_intervals.stage71_watch_templates_dev import _encode_watch_block,_watch_seed_rows
from certified_intervals.stage71_paged_cnf_dev import _PagedCNF,_new_clause_db
from certified_intervals.trail_cdcl_dev import resume_trail_cdcl_dev
from certified_intervals.stage71_persistent_dev import _identity

class Mock:
    kind='sat';rows_per_block=3;logical_bytes=4096;max_workspace_bytes=2**28;_closed=False
    def __init__(self,n,rows):
        self.n=n;self.width=max(1,(n+7)//8);self.rowbytes=2*self.width
        self.rows=tuple(rows);self.count=len(rows);self.hashes=tuple(range((self.count+2)//3));self.reads=0
    def _block(self,i):
        self.reads+=1;return b''.join(v.to_bytes(self.width,'little') for row in self.rows[3*i:3*i+3] for v in row)
    def __iter__(self):
        for i in self.hashes:
            b=self._block(i);w=self.width
            for j in range(0,len(b),2*w):yield int.from_bytes(b[j:j+w],'little'),int.from_bytes(b[j+w:j+2*w],'little')
    def __getitem__(self,i):return self.rows[i]
    def __contains__(self,c):return c in self.rows

def views(m):
    data=[m._block(i) for i in m.hashes];summaries=tuple(_summarize(b,m.width) for b in data)
    templates=tuple(_encode_watch_block(b,m.width) for b in data)
    return (_PagedCNF(m,cap=2**28,_frontier=_BlockFrontier(m,summaries,65536)),
            _PagedCNF(m,cap=2**28,_frontier=_BlockFrontier(m,summaries,65536+16*m.count,templates)))

def watch_pair(row,t=None,f=None,levels=None):
    p,q=row
    if p&q:return 'tautology'
    if t is None:z=p|q
    else:z=(p&~f)|(q&~t)
    if not z:return 'empty_or_conflict'
    a=z&-z;z^=a;la=2*(a.bit_length()-1)+int(not p&a)
    if z:b=z&-z
    elif t is None:b=a
    else:
        if not (p&t or q&f):return 'not_fixpoint'
        dead=(p|q)^a
        b=1<<max((j for j in range(dead.bit_length()) if dead>>j&1),key=lambda j:levels[j]) if dead else a
    return la,2*(b.bit_length()-1)+int(not p&b)

def test_watch_pair_parity():
    rng=Random(117);checks=0
    for n in (0,1,3,9,65,4096):
        for case in range(30):
            # Include sparse/dense, empty, unit and tautological rows.
            rows=[]
            for _ in range(21):
                p=q=0
                for j in rng.sample(range(n),min(n,rng.randrange(7))):
                    sign=rng.randrange(3);p|=(1<<j) if sign!=1 else 0;q|=(1<<j) if sign!=0 else 0
                rows.append((p,q))
            m=Mock(n,rows);a,b=views(m);depth=min(2,n);task=rng.randrange(1<<depth)
            aa=_new_clause_db(a.prefix(depth,task,2**28),((0,0),));bb=_new_clause_db(b.prefix(depth,task,2**28),((0,0),))
            ref=list(aa);m.reads=0;got=list(_watch_seed_rows(bb));assert m.reads==0
            assert [watch_pair(c) for c in ref]==[watch_pair(c) for c in got];checks+=len(ref)
            for _ in range(4):
                t=f=0
                for j in rng.sample(range(n),min(n,8)):
                    if rng.randrange(2):t|=1<<j
                    else:f|=1<<j
                levels=[rng.randrange(6) for _ in range(n)]
                m.reads=0;got=list(_watch_seed_rows(bb,t,f));assert m.reads<=len(m.hashes)
                assert [watch_pair(c,t,f,levels) for c in ref]==[watch_pair(c,t,f,levels) for c in got];checks+=len(ref)
            m._closed=True
            with pytest.raises(ValueError):list(_watch_seed_rows(bb))
    print('WATCH PAIR CHECKS',checks)

def test_live_trail_exact_parity():
    rng=Random(117);quanta=0
    for case in range(150):
        n=rng.randrange(1,7);rows=[]
        for _ in range(rng.randrange(1,28)):
            # Include many satisfiable and nontrivial UNSAT cases.
            p=q=0
            for j in rng.sample(range(n),rng.randrange(1,min(n,4)+1)):
                if rng.randrange(2):p|=1<<j
                else:q|=1<<j
            rows.append((p,q))
        if case%7==0:rows.append((1,1))
        if case%11==0:rows.append((0,0))
        m=Mock(n,rows);a,b=views(m);d=min(n,case%3);task=rng.randrange(1<<d);a=a.prefix(d,task,2**28);b=b.prefix(d,task,2**28)
        assert _identity(a,0)==_identity(b,0)
        cp=None
        for _ in range(100):
            x=resume_trail_cdcl_dev(a,cp,max_transitions=1);y=resume_trail_cdcl_dev(b,cp,max_transitions=1)
            assert x==y;quanta+=1
            if x.result.clause_visits>1:
                budget=x.result.clause_visits-1
                for view in (a,b):
                    with pytest.raises(ValueError,match='budget'):resume_trail_cdcl_dev(view,cp,max_transitions=1,max_clause_visits=budget)
            cp=x.checkpoint
            if cp is None:break
        else:raise AssertionError('quantum limit')
    print('LIVE QUANTA',quanta)

def main(out):
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;r=comm.rank;P=comm.size;out=Path(out);src=out/'source';loc=out/f'rank{r}'
    n=129;rows=[(3,4,129)]*1022+[(1,2,129),(1,-2,129)]
    if r==0:out.mkdir(parents=True);DiskShardedModelDEV.create_cnf(src,n,rows,clause_count=len(rows),block_bytes=272,cache_bytes=528)
    comm.Barrier();loc.mkdir();shutil.copyfile(src/'manifest.json',loc/'manifest.json');meta=json.loads((loc/'manifest.json').read_text())
    for i in range(r,len(meta['hashes']),P):shutil.copyfile(src/f'{i:08d}.bin',loc/f'{i:08d}.bin')
    comm.Barrier()
    if r==0:shutil.rmtree(src)
    comm.Barrier()
    class CountModel(RankLocalModelDEV):
        __slots__=('reads',)
        def _block(self,i):
            object.__setattr__(self,'reads',getattr(self,'reads',0)+1);return super()._block(i)
    with CountModel(loc,comm=comm,expected_digest=meta['digest'],cache_bytes=528) as m:
        object.__setattr__(m,'reads',0);front=_build_block_frontier(m,comm,2**28,watch_templates=True);build_reads=m.reads
        assert build_reads==len(range(r,len(m.hashes),P))
        a=_new_clause_db(_PagedCNF(m,cap=2**28));b=_new_clause_db(_PagedCNF(m,cap=2**28,_frontier=front))
        levels=[0]*n;states=[(None,None),(0,0),(0,1),(0,4)]*4;trials=[]
        for _ in range(3):
            object.__setattr__(m,'reads',0);start=perf_counter();ref=[[watch_pair(c,t,f,levels) for c in _watch_seed_rows(a,t,f)] for t,f in states];old=perf_counter()-start;old_reads=m.reads
            object.__setattr__(m,'reads',0);start=perf_counter();got=[[watch_pair(c,t,f,levels) for c in _watch_seed_rows(b,t,f)] for t,f in states];new=perf_counter()-start;new_reads=m.reads
            assert ref==got and new_reads<old_reads
            trials.append(dict(old_s=old,new_s=new,old_reads=old_reads,new_reads=new_reads,watch_pairs=len(rows)*len(states)))
        with pytest.raises((MemoryError,ValueError)):_build_block_frontier(m,comm,m.logical_bytes+4096,watch_templates=True)
        receipt=dict(rank=r,ranks=P,status='PASS',build_reads=build_reads,templates_bytes=sum(map(len,front.watch_templates)),trials=trials,median_old_s=median(x['old_s'] for x in trials),median_new_s=median(x['new_s'] for x in trials))
    (out/f'rank-{r}.json').write_text(json.dumps(receipt,indent=2)+'\n');comm.Barrier()
    if r==0:print('WATCH TEMPLATE PASS',P,receipt,flush=True)

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[2]=='--integration':
        import test_stage71_dev114_rank_local_cdcl as original
        fn=original.async_rank_local_prefix_cdcl_dev
        original.async_rank_local_prefix_cdcl_dev=lambda *a,**kw:fn(*a,**kw,occurrence_frontier=True,watch_templates=True)
        original.main(sys.argv[1])
    else:main(sys.argv[1])
