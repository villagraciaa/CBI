"""Append-only resident clause proposal cache. Host CDCL remains authoritative."""
from .combinatorial_dev import CNFDEV,_nat,_guard,_CAP
from .stage71_acceleration_dev import _solve_watched_cdcl
from .stage71_proof_search_dev import verify_cdcl_dev


def _resident_watch_proposer(xp,n,capacity,tile):
    import numpy as np
    L=max(1,(n+63)//64);w=8*L
    resident=xp.empty((capacity,2,L),dtype=xp.uint64)
    loaded=0;identity=None
    stats={'clause_rows_uploaded':0,'bucket_rows_examined':0,'calls':0}
    def pack(z):return z.to_bytes(w,'little')
    def propose(db,watch,bucket,dead,t,f,nn,tick):
        nonlocal loaded,identity
        # The private host engine uses one append-only db per invocation.
        if nn!=n or len(db)>capacity or loaded>len(db) or (identity is not None and identity is not db):
            raise ValueError('resident clause cache identity or capacity mismatch')
        identity=db
        if not bucket:return {}
        for start in range(loaded,len(db),tile):
            end=min(len(db),start+tile);tick(end-start)
            data=bytearray()
            for i in range(start,end):
                p,q=db[i];data.extend(pack(p));data.extend(pack(q))
            resident[start:end]=xp.asarray(np.frombuffer(data,dtype='<u8').reshape(-1,2,L))
            stats['clause_rows_uploaded']+=end-start
            loaded=end
        T=xp.asarray(np.frombuffer(pack(t),dtype='<u8'));F=xp.asarray(np.frombuffer(pack(f),dtype='<u8'))
        stats['calls']+=1;out={}
        for start in range(0,len(bucket),tile):
            ids=bucket[start:start+tile];tick(len(ids));stats['bucket_rows_examined']+=len(ids)
            exclusions=bytearray()
            for ci in ids:
                a,b=watch[ci];other=b if a==dead else a
                exclusions.extend(pack((1<<(dead//2))|(1<<(other//2))))
            e=xp.asarray(np.frombuffer(exclusions,dtype='<u8').reshape(-1,L))
            z=resident[xp.asarray(ids,dtype=xp.int64)]
            p=z[:,0,:]&~F&~e;q=z[:,1,:]&~T&~e
            positive=xp.any(p!=0,axis=1);live=xp.where(positive[:,None],p!=0,q!=0)
            idx=xp.argmax(live,axis=1);row=xp.arange(len(ids));word=xp.where(positive,p[row,idx],q[row,idx])
            ans=xp.stack((idx.astype(xp.uint64),word,positive.astype(xp.uint64)),axis=1)
            host=xp.asnumpy(ans) if hasattr(xp,'asnumpy') else np.asarray(ans)
            for ci,(j,v,pos) in zip(ids,host):
                j=int(j);v=int(v);pos=int(pos)
                if v and 0<=j<L and pos in (0,1):
                    var=64*j+(v&-v).bit_length()-1
                    if var<n:out[ci]=2*var+(not pos)
        return out
    return propose,stats


def solve_gpu_resident_watched_cdcl_dev(cnf,*,device=None,tile_rows=1024,max_learned=10000,max_clause_visits=10_000_000,max_verify_visits=100_000_000,max_workspace_bytes=_CAP):
    """Explicit CuPy resident clause payloads; host watches, assignments, UIP and CPU replay.
    Not fully device-resident CDCL. No automatic backend selection. Logical
    admission covers reserved clause rows and tile staging, not allocator RSS.
    """
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    tile=_nat(tile_rows,1,65536);k=_nat(max_learned,1,1000000);limit=_nat(max_clause_visits,1);L=max(1,(cnf.n+63)//64)
    cap=len(cnf.clauses)+k
    extra=65536+16*L*cap+tile*(768+256*L)+256*L
    _guard(max_workspace_bytes,extra+cnf.logical_bytes+16384+512*cnf.n+512*len(cnf.clauses)+k*(768+4*((cnf.n+7)//8)))
    import cupy as cp
    with cp.cuda.Device() if device is None else cp.cuda.Device(_nat(device)):
        proposer,_=_resident_watch_proposer(cp,cnf.n,cap,tile)
        result=_solve_watched_cdcl(cnf,max_clause_visits=limit,max_learned=k,max_workspace_bytes=max_workspace_bytes-extra,proposer=proposer)
    if result.status!='LIMIT' and not verify_cdcl_dev(cnf,result,max_learned=k,max_clause_visits=max_verify_visits,max_workspace_bytes=max_workspace_bytes):raise ArithmeticError('resident GPU watched CDCL failed independent CPU replay')
    return result
