"""DEV83 GPU-assisted watched-literal replacement proposals.
Host watch mutation and first-UIP remain authoritative. Missing/stale proposals
fall back to exact CPU masks. GPU source path is not runtime certified.
"""
from .combinatorial_dev import CNFDEV,_nat,_guard,_CAP
from .stage71_acceleration_dev import _solve_watched_cdcl
from .stage71_proof_search_dev import verify_cdcl_dev


def _array_watch_proposer(xp,tile):
    import numpy as np
    def propose(db,watch,bucket,dead,t,f,n,tick):
        L=max(1,(n+63)//64);w=8*L
        def pack(z):return z.to_bytes(w,'little')
        def mask(z):return xp.asarray(np.frombuffer(pack(z),dtype='<u8'))
        T,F=mask(t),mask(f);out={}
        for start in range(0,len(bucket),tile):
            ids=bucket[start:start+tile];tick(len(ids))
            data=bytearray()
            for ci in ids:
                a,b=watch[ci];other=b if a==dead else a;p,q=db[ci]
                data.extend(pack(p));data.extend(pack(q));data.extend(pack((1<<(dead//2))|(1<<(other//2))))
            z=xp.asarray(np.frombuffer(data,dtype='<u8').reshape(-1,3,L));e=z[:,2,:]
            p=z[:,0,:]&~F&~e;q=z[:,1,:]&~T&~e
            pos=xp.any(p!=0,axis=1);live=p!=0
            live=xp.where(pos[:,None],live,q!=0);idx=xp.argmax(live,axis=1)
            row=xp.arange(len(ids));word=xp.where(pos,p[row,idx],q[row,idx])
            ans=xp.stack((idx.astype(xp.uint64),word,pos.astype(xp.uint64)),axis=1)
            host=xp.asnumpy(ans) if hasattr(xp,'asnumpy') else np.asarray(ans)
            for ci,(j,v,positive) in zip(ids,host):
                j=int(j);v=int(v);positive=int(positive)
                if v and 0<=j<L and positive in (0,1):
                    var=64*j+(v&-v).bit_length()-1
                    if var<n:out[ci]=2*var+(not positive)
        return out
    return propose


def solve_gpu_watched_cdcl_dev(cnf,*,device=None,tile_rows=1024,max_learned=10000,max_clause_visits=10_000_000,max_verify_visits=100_000_000,max_workspace_bytes=_CAP):
    """Explicit CuPy bucket-tiled replacement search, exact CPU watch updates.
    Per-bucket transfer, not a fully device-resident watched database. Independent
    CPU replay required for SAT/UNSAT acceptance. Logical memory cap only.
    """
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    tile=_nat(tile_rows,1,65536);k=_nat(max_learned,1,1000000);limit=_nat(max_clause_visits,1);L=max(1,(cnf.n+63)//64)
    extra=65536+256*(len(cnf.clauses)+k)+tile*(512+192*L)+256*L
    _guard(max_workspace_bytes,extra+cnf.logical_bytes+16384+512*cnf.n+512*len(cnf.clauses)+k*(768+4*((cnf.n+7)//8)))
    import cupy as cp
    with cp.cuda.Device() if device is None else cp.cuda.Device(_nat(device)):
        result=_solve_watched_cdcl(cnf,max_clause_visits=limit,max_learned=k,max_workspace_bytes=max_workspace_bytes-extra,proposer=_array_watch_proposer(cp,tile))
    if result.status!='LIMIT' and not verify_cdcl_dev(cnf,result,max_learned=k,max_clause_visits=max_verify_visits,max_workspace_bytes=max_workspace_bytes):raise ArithmeticError('GPU watched CDCL failed independent CPU replay')
    return result
