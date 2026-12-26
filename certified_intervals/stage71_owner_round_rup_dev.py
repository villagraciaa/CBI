"""Rank-owned synchronous exact RUP; explicit uncertified CUDA local scans.
Only bounded model-hash blocks, target masks and collective units are exchanged.
Healthy dedicated MPI communicator and immutable local proof shard required.
"""
from dataclasses import dataclass
from bisect import bisect_left
from hashlib import sha256
from pathlib import Path
from importlib import resources
import struct
from .advanced_quantum_dev import _collective,_same
from .combinatorial_dev import _nat,_guard,_CAP,_bits
from .stage71_rank_proof_dev import _rank,_gather,_config,_model_rows,_header,_OFFSET,_record

@dataclass(frozen=True,slots=True)
class OwnerRoundRUPDEVResult:
    status:str
    backend:str
    checked_additions:int
    propagation_rounds:int
    clause_visits:int
    max_local_rows:int


def _scan(rows,end,t,f):
    T=F=0;conflict=False
    for i in range(end):
        p,q=rows[i]
        if p&q or p&t or q&f:continue
        u=(p|q)&~(t|f)
        if not u:conflict=True
        elif not u&(u-1):
            if p&u:T|=u
            else:F|=u
    return conflict,T,F


class _OwnerFrontier:
    """Local signed occurrence index, immutable row IDs and active-prefix filter.
    Future proof rows are indexed but never inspected before induction admits them.
    Each literal can become newly false at most once in each proof check.
    """
    def __init__(self,rows,cap,base):
        occ=sum((p|q).bit_count() for p,q in rows if not p&q)
        _guard(cap,base+128*len(rows)+96*occ+512*occ)
        self.rows=rows;self.pos={};self.neg={};self.units=[];self.occ=occ
        for i,(p,q) in enumerate(rows):
            if p&q:continue
            if (p|q).bit_count()<=1:self.units.append(i)
            for v in _bits(p):self.pos.setdefault(v,[]).append(i)
            for v in _bits(q):self.neg.setdefault(v,[]).append(i)
        self.reset()
    def reset(self):
        self.previous=None
    def scan(self,end,t,f):
        active=set()
        if self.previous is None:
            active.update(self.units[:bisect_left(self.units,end)]);dt,df=t,f
        else:
            pt,pf=self.previous
            if pt&~t or pf&~f:raise ValueError('nonmonotone owner frontier assignment')
            dt,df=t&~pt,f&~pf
        self.previous=(t,f)
        for mask,index in ((dt,self.neg),(df,self.pos)):
            for v in _bits(mask):
                ids=index.get(v,());active.update(ids[:bisect_left(ids,end)])
        T=F=0;conflict=False
        for i in active:
            p,q=self.rows[i]
            if p&t or q&f:continue
            u=(p|q)&~(t|f)
            if not u:conflict=True
            elif not u&(u-1):
                if p&u:T|=u
                else:F|=u
        return conflict,T,F,len(active)


def _pack(rows,W):
    return b''.join(x.to_bytes(W,'little') for row in rows for x in row)


class _GPUOwner:
    def __init__(self,rows,L,device):
        import numpy as np
        import cupy as cp
        self.cp=cp;self.np=np;self.L=L;self.W=8*L
        self.device=cp.cuda.Device() if device is None else cp.cuda.Device(_nat(device,0))
        with self.device:
            self.db=cp.asarray(np.frombuffer(_pack(rows,self.W),dtype='<u8'))
            self.state=cp.empty(2*L,dtype=cp.uint64);self.units=cp.empty_like(self.state);self.conflict=cp.empty(1,dtype=cp.int32)
            source=resources.files('certified_intervals').joinpath('gpu','owner_round_rup_dev.cu').read_text()
            self.kernel=cp.RawKernel(source,'cbi_owner_round_rup',options=('--std=c++14',),backend='nvrtc')
    def scan(self,end,t,f):
        if not end:return False,0,0
        cp,np,L,W=self.cp,self.np,self.L,self.W
        with self.device:
            self.state.set(np.frombuffer(_pack(((t,f),),W),dtype='<u8'))
            self.units.fill(0);self.conflict.fill(0)
            self.kernel((min(4096,(end+127)//128),),(128,),(self.db,np.int32(end),np.int32(L),self.state,self.units,self.conflict))
            a=cp.asnumpy(self.units).astype('<u8',copy=False).tobytes()
            return bool(self.conflict.item()),int.from_bytes(a[:W],'little'),int.from_bytes(a[W:],'little')


def verify_partitioned_round_rup_dev(n,clause_count,local_cnf_rows,local_path,*,model_sha256,depth,task,proof_count,comm=None,backend='cpu',gpu_device=None,block_records=1024,max_word_work=1_000_000_000,max_workspace_bytes=_CAP):
    """Inductive owner-local proof checks with simultaneous global unit masks.
    Prevalidated cached owner records remain immutable and only previously
    checked additions become active. CPU exact; GPU status always uncertified.
    Logical memory admission (not RSS); worst-case aggregate word-work bound.
    cpu_frontier is an opt-in signed occurrence indexed CPU backend.
    """
    r,P=_rank(comm)
    n,m,d,t,K,key,b,w=_collective(comm,lambda:_config(n,clause_count,depth,task,proof_count,model_sha256,block_records,max_workspace_bytes,P))
    L=max(1,(n+63)//64);W=8*L
    def admit():
        if backend not in ('cpu','gpu','cpu_frontier'):raise ValueError('invalid backend')
        work=_nat(max_word_work,1);count=len(range(r,m+d,P))+len(range(r,K,P))
        if (K*(m+d)+K*(K-1)//2)*(n+1)*L>work:raise ValueError('owner round RUP word-work admission')
        _guard(max_workspace_bytes,65536+(1024+16*w)*P+16*w*b+256*b+count*(512+12*W))
        return _model_rows(local_cnf_rows,n,m,r,P,w,max_workspace_bytes,b)
    _same(comm,(n,m,d,t,K,key,b,backend,max_word_work,max_workspace_bytes))
    local=_collective(comm,admit)
    dig=sha256(b'CBI-CDCL-PREFIX-1'+struct.pack('<IIQ',n,d,m))
    for start in range(0,m,b):
        stop=min(m,start+b);first=start+(r-start)%P
        data=_collective(comm,lambda:_pack((local[i//P] for i in range(first,stop,P)),w))
        parts=_gather(comm,data)
        for i in range(start,stop):
            owner=i%P;off=2*w*((i-(start+(owner-start)%P))//P);dig.update(parts[owner][off:off+2*w])
    if dig.digest()!=key:raise ValueError('original CNF model digest mismatch')
    h=_header(key,d,t,r,P,K)
    def load():
        rows=list(local)
        for j in range(d):
            if (m+j)%P==r:rows.append((1<<j,0) if t>>j&1 else (0,1<<j))
        base=len(rows);count=len(range(r,K,P));dg=sha256(h)
        with Path(local_path).open('rb') as f:
            want=f.read(32)
            if len(want)!=32 or f.read(len(h))!=h:raise ValueError('invalid proof shard identity')
            for start in range(0,count,b):
                size=2*w*min(b,count-start);z=f.read(size)
                if len(z)!=size:raise ValueError('truncated proof shard')
                dg.update(z)
                for j in range(0,size,2*w):rows.append(_record(int.from_bytes(z[j:j+w],'little'),int.from_bytes(z[j+w:j+2*w],'little'),n,r+P*(start+j//(2*w)),K))
            if f.read(1) or dg.digest()!=want:raise ValueError('proof shard checksum mismatch')
        return tuple(rows),base
    rows,base=_collective(comm,load);localmax=max(_gather(comm,len(rows)))
    dev=_collective(comm,lambda:_GPUOwner(rows,L,gpu_device) if backend=='gpu' else None)
    frontier=None
    if backend=='cpu_frontier':
        # Admit indexing work before allocating occurrence lists. Counting is
        # itself bounded by the already admitted row storage.
        total_occ=sum(_gather(comm,_collective(comm,lambda:sum((p|q).bit_count() for p,q in rows if not p&q))))
        if (K*(m+d)+K*(K-1)//2)*(n+1)*L+4*(K+1)*(total_occ+m+d+K)>max_word_work:
            raise ValueError('owner frontier RUP word-work admission')
        frontier=_collective(comm,lambda:_OwnerFrontier(rows,max_workspace_bytes,65536+(1024+16*w)*P+16*w*b+256*b+len(rows)*(512+12*W)))
    rounds=visits=checked=0
    def result(ok):
        status=('VERIFIED' if ok else 'INVALID') if backend!='gpu' else ('DEV_GPU_PASS_UNCERTIFIED' if ok else 'DEV_GPU_REJECTED_UNCERTIFIED')
        return OwnerRoundRUPDEVResult(status,backend,checked,rounds,visits,localmax)
    for i in range(K):
        p,q=_gather(comm,rows[base+i//P] if i%P==r else None)[i%P];T,F=q,p
        end=base+len(range(r,i,P));ok=False
        if frontier is not None:frontier.reset()
        for _ in range(n+1):
            z=_collective(comm,lambda:frontier.scan(end,T,F) if frontier is not None else (*(_scan(rows,end,T,F) if dev is None else dev.scan(end,T,F)),end))
            nt=nf=0;conflict=False
            for flag,a,c,count in _gather(comm,z):conflict|=flag;nt|=a;nf|=c;visits+=count
            rounds+=1
            if conflict or nt&nf or nt&F or nf&T:ok=True;break
            if not(nt|nf):break
            T|=nt;F|=nf
        checked+=1
        if not ok:return result(False)
    return result(True)
