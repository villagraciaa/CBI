"""Independent exact parity and actual rank-local symmetry-validation benchmark."""
from pathlib import Path
import hashlib,json,random,shutil,statistics,sys,time
from certified_intervals.stage71_graph_transpose_dev import _transpose32,_symmetric_pair
from certified_intervals import RankLocalModelDEV
from certified_intervals.disk_sharded_model_dev import _header


def test_transpose_basis():
    for i in range(32):
        for j in range(32):
            assert _transpose32(1<<(32*i+j))==1<<(32*j+i)
    rng=random.Random(119)
    for _ in range(100):
        x=rng.getrandbits(1024)
        expected=sum(((x>>(32*i+j))&1)<<(32*j+i) for i in range(32) for j in range(32))
        assert _transpose32(x)==expected
        assert _transpose32(_transpose32(x))==x


def _rows(n,rng,dense=True):
    rows=[0]*n
    for i in range(n):
        for j in range(i+1,n):
            if rng.randrange(2 if dense else 20)==0:
                rows[i]|=1<<j;rows[j]|=1<<i
    return rows


def _bytes(rows,w):return b''.join(x.to_bytes(w,'little') for x in rows)


def test_rectangles():
    rng=random.Random(1191);checks=0
    for n in (1,7,8,9,17,31,32,33,63,64,65,97,129):
        w=(n+7)//8
        for rp in (1,7,8,17,31,32,33,65):
            rows=_rows(n,rng)
            for i in range(0,n,rp):
                for j in range(i,n,rp):
                    a=rows[i:i+rp];b=rows[j:j+rp]
                    assert _symmetric_pair(_bytes(a,w),_bytes(b,w),w,i,j)
                    checks+=1
                    if i==j and len(a)<2:continue
                    u=rng.randrange(len(a));v=rng.randrange(len(b))
                    if i==j and u==v:v=(v+1)%len(b)
                    a=a.copy();a[u]^=1<<(j+v)
                    assert not _symmetric_pair(_bytes(a,w),_bytes(a if i==j else b,w),w,i,j)
                    checks+=1
    print('rectangle parity cases',checks)


def _write_local(d,rows,rp,rank,p):
    d.mkdir(parents=True);n=len(rows);w=max(1,(n+7)//8)
    h=hashlib.sha256(_header('clique',n,n));hs=[]
    for i,start in enumerate(range(0,n,rp)):
        raw=_bytes(rows[start:start+rp],w);h.update(raw);hs.append(hashlib.sha256(raw).hexdigest())
        if i%p==rank:(d/f'{i:08d}.bin').write_bytes(raw)
    meta=dict(schema=1,kind='clique',n=n,count=n,rows_per_block=rp,hashes=hs,digest=h.hexdigest())
    (d/'manifest.json').write_text(json.dumps(meta));return meta['digest']


def main(out):
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;r,p=comm.rank,comm.size;out=Path(out).absolute();out.mkdir(parents=True,exist_ok=True)
    local=out/f'local{r}';rng=random.Random(1192)
    # All ranks independently create only their own files; no complete on-disk model.
    # Small fixtures deliberately include unaligned tiles and partial final blocks.
    results={}
    for name,n,rp,corrupt in [('empty',0,1,None),('tiny',5,2,None),('unaligned',97,33,None),('asym_cross',97,33,(2,96)),('asym_diagonal',97,33,(34,60)),('loop',97,33,(96,96)),('range',97,33,(96,97)),('fallback',65,33,None)]:
        rows=_rows(n,rng)
        if corrupt:rows[corrupt[0]]^=1<<corrupt[1]
        d=local/name;digest=_write_local(d,rows,rp,r,p);comm.Barrier()
        cap=30_000 if name=='fallback' else 64*1024**2
        if corrupt:
            try:
                with RankLocalModelDEV(d,comm=comm,expected_digest=digest,max_workspace_bytes=cap,cache_bytes=max(512,rp*max(1,(n+7)//8))):pass
            except ValueError as exc:
                assert ('asymmetric graph' if name.startswith('asym') else 'graph self loop' if name=='loop' else 'model bits out of range') in str(exc),str(exc)
                results[name]='REJECTED'
            else:raise AssertionError(name)
        else:
            with RankLocalModelDEV(d,comm=comm,expected_digest=digest,max_workspace_bytes=cap,cache_bytes=max(512,rp*max(1,(n+7)//8))) as m:
                assert list(m)==rows
                m._validate_owned_symmetry_scalar()
                if name=='fallback':assert m.logical_bytes+16384>cap,(m.logical_bytes,cap)
                results[name]='PASS'
    # Dense benchmark, exact bitwise checks with identical traversal and cold LRU.
    n,rp=1025,65;rows=_rows(n,rng);d=local/'bench';digest=_write_local(d,rows,rp,r,p);del rows
    with RankLocalModelDEV(d,comm=comm,expected_digest=digest,cache_bytes=2*rp*((n+7)//8)) as m:
        times=[]
        for trial in range(3):
            t={}
            order=(('old',m._validate_owned_symmetry_scalar),('new',m._validate_owned_symmetry))
            for label,fn in order if trial%2==0 else reversed(order):
                m._cache.clear();object.__setattr__(m,'_used',0);comm.Barrier();start=time.perf_counter();fn();elapsed=time.perf_counter()-start
                t[label]=elapsed;t[label+'_max']=comm.allreduce(elapsed,op=MPI.MAX)
            times.append(t)
        result=dict(status='PASS',rank=r,ranks=p,cases=results,n=n,rp=rp,blocks=len(m.hashes),trials=times,old_median=statistics.median(t['old'] for t in times),new_median=statistics.median(t['new'] for t in times),old_max_median=statistics.median(t['old_max'] for t in times),new_max_median=statistics.median(t['new_max'] for t in times))
    (out/f'rank-{r}.json').write_text(json.dumps(result,indent=2)+'\n');comm.Barrier()
    if r==0:print('GRAPH_TRANSPOSE: PASS',p,'ranks',result)

if __name__=='__main__':main(sys.argv[1])
