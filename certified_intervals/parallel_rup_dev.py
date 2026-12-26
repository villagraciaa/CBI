"""DEV78 independent parallel RUP checks, CPU/MPI and CUDA source.
Proof rows are replicated and admitted before device allocation; no proof promotion.
"""
from __future__ import annotations
from itertools import islice
from hashlib import sha256
from importlib import resources
from .combinatorial_dev import CNFDEV,_nat,_guard,_CAP,verify_sat_assignment_dev
from .stage71_proof_search_dev import CDCLDEVResult
from .advanced_quantum_dev import _collective,_same


def _rup_at(db,i,m,n):
    p,q=db[m+i];t,f=q,p
    for _ in range(n+1):
        for j in range(m+i):
            a,b=db[j]
            if a&b or a&t or b&f:continue
            u=(a|b)&~(t|f)
            if not u:return True
            if u&(u-1):continue
            if a&u:t|=u
            else:f|=u
            break
        else:return False
    return False


def parallel_rup_verify_dev(cnf,result,*,backend='cpu',comm=None,gpu_device=None,max_learned=10000,max_word_work=1_000_000_000,max_workspace_bytes=_CAP,launch_blocks=256):
    """Independently verify each RUP addition against its preceding database.
    All checks must succeed: this implies correctness by induction even when
    executed out of order. CUDA block per addition, no host propagation proposals;
    CPU checks remain mandatory for GPU results. Explicit backend, no fallback.
    Returns False for invalid certificate; rejected resources raise. GPU/MPI DEV.
    """
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def admit():
        if not isinstance(cnf,CNFDEV) or not isinstance(result,CDCLDEVResult):raise TypeError('CNFDEV and CDCLDEVResult required')
        if backend not in ('cpu','gpu'):raise ValueError('invalid backend')
        k=_nat(max_learned,1,100000);b=_nat(launch_blocks,1,65535);cap=_nat(max_workspace_bytes,1);work=_nat(max_word_work,1)
        n=cnf.n;L=max(1,(n+63)//64);m=len(cnf.clauses);W=8*L
        if result.status=='SAT':
            _guard(cap,65536+cnf.logical_bytes+512*P)
            try:ok=verify_sat_assignment_dev(cnf,result.assignment)
            except (ValueError,TypeError):ok=False
            h=sha256(f'{n}/{m}/SAT/'.encode())
            for p,q in cnf.clauses:h.update(p.to_bytes(W,'little'));h.update(q.to_bytes(W,'little'))
            if ok:h.update(int(result.assignment).to_bytes(W,'little'))
            return n,L,m,(),(),bool(ok),b,h.hexdigest()
        if result.status!='UNSAT' or result.assignment is not None or not 1<=len(result.proof)<=k:return n,L,m,(),(),False,b,'invalid'
        K=len(result.proof);_guard(cap,65536+cnf.logical_bytes+(m+K)*(256+64*L)+512*K+512*P)
        if (K*m+K*(K-1)//2)*(n+1)*L>work:raise ValueError('parallel RUP worst-case word-work admission exceeded')
        full=(1<<n)-1;proof=[]
        try:
            for i,(p,q) in enumerate(result.proof):
                p=_nat(p,0,full);q=_nat(q,0,full)
                if p&q or (not(p|q) and i!=K-1):return n,L,m,(),(),False,b,'invalid'
                proof.append((p,q))
        except (TypeError,ValueError):return n,L,m,(),(),False,b,'invalid'
        if proof[-1]!=(0,0):return n,L,m,(),(),False,b,'invalid'
        db=cnf.clauses+tuple(proof);h=sha256(f'{n}/{m}/{K}/'.encode())
        for p,q in db:h.update(p.to_bytes(W,'little'));h.update(q.to_bytes(W,'little'))
        return n,L,m,db,tuple(range(rank,K,P)),True,b,h.hexdigest()
    n,L,m,db,ids,valid,b,digest=_collective(comm,admit);_same(comm,(backend,result.status,n,L,m,valid,digest,b,max_workspace_bytes,max_word_work,max_learned))
    if not valid:return False
    if result.status=='SAT':return True
    def local():
        if backend=='gpu' and ids:
            import numpy as np
            import cupy as cp
            with cp.cuda.Device() if gpu_device is None else cp.cuda.Device(_nat(gpu_device)):
                W=L*8;packed=b''.join(p.to_bytes(W,'little')+q.to_bytes(W,'little') for p,q in db)
                data=cp.asarray(np.frombuffer(packed,dtype='<u8'));out=cp.zeros(len(ids),dtype=cp.uint8)
                source=resources.files('certified_intervals').joinpath('gpu','parallel_rup_dev.cu').read_text();kernel=cp.RawKernel(source,'cbi_parallel_rup',options=('--std=c++14',),backend='nvrtc')
                for first in range(0,len(ids),b):
                    size=min(b,len(ids)-first);kernel((size,),(128,),(data,np.int32(m),np.int32(n),np.int32(L),np.int32(rank),np.int32(P),np.int32(first),np.int32(size),out))
                if not bool(cp.all(out==1).item()):return False
        return all(_rup_at(db,i,m,n) for i in ids)
    ok=_collective(comm,local);return ok if comm is None else all(comm.allgather(ok))
