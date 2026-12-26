"""Independent synchronous-unit RUP verification. CUDA source is DEV only."""
from dataclasses import dataclass
from importlib import resources
from hashlib import sha256
from .advanced_quantum_dev import _collective,_same
from .combinatorial_dev import CNFDEV,_nat,_guard,_CAP
from .stage71_proof_search_dev import CDCLDEVResult

@dataclass(frozen=True,slots=True)
class RoundRUPDEVResult:
    status:str
    backend:str
    checked_additions:int
    successful_additions:int
    propagation_rounds:int


def _round_at(db,end,n):
    p,q=db[end];t,f=q,p
    for k in range(1,n+2):
        ut=uf=0
        for j in range(end):
            a,b=db[j]
            if a&b or a&t or b&f:continue
            u=(a|b)&~(t|f)
            if not u:return True,k
            if not u&(u-1):
                if a&u:ut|=u
                else:uf|=u
        if ut&uf:return True,k
        if not (ut|uf):return False,k
        t|=ut;f|=uf
    return False,n+1


def round_rup_verify_dev(cnf,result,*,backend='cpu',gpu_device=None,max_learned=10000,max_word_work=1_000_000_000,max_workspace_bytes=_CAP,launch_blocks=256,comm=None):
    """Independent synchronous RUP, rank-strided additions, replicated input.
    CPU acceptance requires ALL additions to pass, including dependencies.
    CUDA remains explicitly uncertified, no host proof propagation fallback.
    Dedicated healthy communicator, no failure recovery. Total word-work
    admission is conservative (global, not per-rank)."""
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def call(fn):return fn() if comm is None else _collective(comm,fn)
    def admit():
        if backend not in ('cpu','gpu'):raise ValueError('invalid backend')
        if not isinstance(cnf,CNFDEV) or not isinstance(result,CDCLDEVResult):raise TypeError('CNFDEV and CDCLDEVResult required')
        K=_nat(max_learned,1,100000);b=_nat(launch_blocks,1,65535);cap=_nat(max_workspace_bytes,1);work=_nat(max_word_work,1)
        n=cnf.n;m=len(cnf.clauses);k=len(result.proof);L=max(1,(n+63)//64);W=8*L
        if result.status!='UNSAT' or result.assignment is not None or not 1<=k<=K:return None
        _guard(cap,cnf.logical_bytes+65536+(m+k)*(320+64*L)+256*k+512*P)
        if (k*m+k*(k-1)//2)*(n+1)*L>work:raise ValueError('round RUP worst-case word-work admission exceeded')
        proof=[];full=(1<<n)-1
        try:
            for i,(p,q) in enumerate(result.proof):
                p=_nat(p,0,full);q=_nat(q,0,full)
                if p&q or (not(p|q) and i!=k-1):return None
                proof.append((p,q))
        except (TypeError,ValueError):return None
        if proof[-1]!=(0,0):return None
        db=cnf.clauses+tuple(proof);h=sha256(f'{n}/{m}/{k}/'.encode())
        for p,q in db:h.update(p.to_bytes(W,'little'));h.update(q.to_bytes(W,'little'))
        return n,m,k,L,W,b,db,h.hexdigest()
    data=call(admit)
    _same(comm,(backend,max_learned,max_word_work,max_workspace_bytes,launch_blocks,None if data is None else data[-1]))
    if data is None:return RoundRUPDEVResult('INVALID',backend,0,0,0)
    n,m,k,L,W,b,db,_=data;count=len(range(rank,k,P))
    def local():
        if backend=='cpu':
            good=rounds=0
            for i in range(rank,k,P):
                ok,r=_round_at(db,m+i,n);good+=ok;rounds+=r
            return count,good,rounds
        if not count:return 0,0,0
        import numpy as np
        import cupy as cp
        with cp.cuda.Device() if gpu_device is None else cp.cuda.Device(_nat(gpu_device,0)):
            packed=bytearray((m+k)*2*W)
            for i,(p,q) in enumerate(db):
                offset=i*2*W;packed[offset:offset+W]=p.to_bytes(W,'little');packed[offset+W:offset+2*W]=q.to_bytes(W,'little')
            buf=cp.asarray(np.frombuffer(packed,dtype='<u8'));out=cp.zeros(count,dtype=cp.uint8);nr=cp.zeros(count,dtype=cp.int32)
            src=resources.files('certified_intervals').joinpath('gpu','round_rup_dev.cu').read_text()
            kernel=cp.RawKernel(src,'cbi_round_rup',options=('--std=c++14',),backend='nvrtc')
            for first in range(0,count,b):
                size=min(b,count-first);kernel((size,),(128,),(buf,np.int32(m),np.int32(n),np.int32(L),np.int32(rank),np.int32(P),np.int32(first),np.int32(size),out,nr))
            return count,int(cp.sum(out,dtype=cp.int64).item()),int(cp.sum(nr,dtype=cp.int64).item())
    rec=call(local);parts=[rec] if comm is None else comm.allgather(rec)
    checked,good,rounds=map(sum,zip(*parts))
    if checked!=k or not 0<=good<=k or not k<=rounds<=k*(n+1):raise ValueError('invalid RUP rank coverage')
    status=('VERIFIED' if good==k else 'INVALID') if backend=='cpu' else ('DEV_GPU_PASS_UNCERTIFIED' if good==k else 'DEV_GPU_REJECTED_UNCERTIFIED')
    return RoundRUPDEVResult(status,backend,k,good,rounds)
