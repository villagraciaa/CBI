"""Independent cyclic owner-local occurrence-indexed RUP replay. DEV only.
Healthy dedicated communicator, trusted model digest, immutable local proof files.
No GPU or actual MPI certification. No complete CNF or proof replicated.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import struct
from .advanced_quantum_dev import _collective,_same
from .combinatorial_dev import _nat,_guard,_CAP,_bits
from .stage71_rank_proof_dev import _rank,_gather,_config,_model_rows,_header,_inspect,_OFFSET,_record

@dataclass(frozen=True,slots=True)
class DistributedIndexedRUPDEVResult:
    status:str
    clause_visits:int
    propagation_rounds:int
    max_local_occurrences:int

class _Index:
    def __init__(self,n,base,cap,occ_limit):
        self.db=[];self.pos=[[] for _ in range(n)];self.neg=[[] for _ in range(n)];self.units=[];self.empty=False;self.occ=0;self.base=base;self.cap=cap;self.occ_limit=occ_limit
    def add(self,p,q):
        if p&q:return
        k=(p|q).bit_count();total=self.occ+k
        if total>self.occ_limit:raise MemoryError('local occurrence admission')
        _guard(self.cap,self.base+64*total)
        i=len(self.db);self.db.append((p,q));self.occ=total
        if k==0:self.empty=True
        elif k==1:self.units.append((p,q))
        else:
            for j in _bits(p):self.pos[j].append(i)
            for j in _bits(q):self.neg[j].append(i)
    def propagate(self,t,f,old_t,old_f,first,limit):
        # Each newly falsified literal visits its owner-local occurrence list
        # once per addition. Locally discovered implications propagate now.
        if self.empty or t&old_f or f&old_t:return True,False,0,0,0
        nt=t&~old_t;nf=f&~old_f;t|=old_t;f|=old_f
        queue=[(j,True) for j in _bits(nt)]+[(j,False) for j in _bits(nf)];visits=0
        def clause(p,q):
            nonlocal t,f,visits
            if visits>=limit:return 2
            visits+=1
            if p&t or q&f:return 0
            u=(p|q)&~(t|f)
            if not u:return 1
            if not u&(u-1):
                truth=bool(p&u)
                if truth:t|=u
                else:f|=u
                queue.append((u.bit_length()-1,truth))
            return 0
        if first:
            for p,q in self.units:
                c=clause(p,q)
                if c:return c==1,c==2,t,f,visits
        j=0
        while j<len(queue):
            v,truth=queue[j];j+=1
            for i in (self.neg[v] if truth else self.pos[v]):
                c=clause(*self.db[i])
                if c:return c==1,c==2,t,f,visits
        return False,False,t,f,visits


def verify_partitioned_indexed_rup_dev(n,clause_count,local_cnf_rows,local_path,*,model_sha256,depth,task,proof_count,comm=None,block_records=1024,max_clause_visits=100_000_000,max_local_occurrences=2_000_000,max_workspace_bytes=_CAP):
    """RUP additions in global order; only verified owner-local additions indexed.

    VERIFIED/INVALID/LIMIT result; malformed data or memory admission raises
    collectively. Work limit counts aggregate clause visits (not index build,
    hashing or MPI). Each round can spend at most remaining budget per rank;
    if aggregate exceeds budget, return LIMIT (no acceptance). Files immutable
    during replay, with complete header/digest checks before and after success.
    """
    r,P=_rank(comm)
    n,m,d,t,K,key,b,w=_collective(comm,lambda:_config(n,clause_count,depth,task,proof_count,model_sha256,block_records,max_workspace_bytes,P))
    lim,O,cap=_collective(comm,lambda:(_nat(max_clause_visits,1),_nat(max_local_occurrences,0),_nat(max_workspace_bytes,1)))
    _same(comm,(n,m,d,t,K,key,b,lim,O,cap))
    local=_collective(comm,lambda:_model_rows(local_cnf_rows,n,m,r,P,w,cap,b))
    dig=sha256(b'CBI-CDCL-PREFIX-1'+struct.pack('<IIQ',n,d,m))
    for start in range(0,m,b):
        stop=min(m,start+b);first=start+(r-start)%P
        data=_collective(comm,lambda:b''.join(p.to_bytes(w,'little')+q.to_bytes(w,'little') for p,q in (local[i//P] for i in range(first,stop,P))))
        parts=_gather(comm,data)
        for i in range(start,stop):
            owner=i%P;off=2*w*((i-(start+(owner-start)%P))//P);dig.update(parts[owner][off:off+2*w])
    if dig.digest()!=key:raise ValueError('original CNF model digest mismatch')
    h=_header(key,d,t,r,P,K);f=None;visits=rounds=0
    def prepare():
        nonlocal f
        base=65536+(1024+16*w)*P+16*w*b+256*b+512*n+(len(local)+len(range(r,K,P))+d)*(512+8*w)
        _guard(cap,base)
        f=Path(local_path).open('rb');want=_inspect(f,h,n,r,P,K,b,w)
        ix=_Index(n,base,cap,O)
        for p,q in local:ix.add(p,q)
        for j in range(d):
            if (m+j)%P==r:ix.add(1<<j,0) if t>>j&1 else ix.add(0,1<<j)
        return ix,want
    try:
        ix,want=_collective(comm,prepare)
        def result(status):return DistributedIndexedRUPDEVResult(status,visits,rounds,max(_gather(comm,ix.occ)))
        for i in range(K):
            def target():
                if i%P!=r:return None
                f.seek(_OFFSET+2*w*(i//P));z=f.read(2*w)
                if len(z)!=2*w:raise ValueError('truncated addition')
                return _record(int.from_bytes(z[:w],'little'),int.from_bytes(z[w:],'little'),n,i,K)
            p,q=_gather(comm,_collective(comm,target))[i%P];F,T=p,q;ot=of=0;ok=False
            for j in range(n+1):
                part=_collective(comm,lambda:ix.propagate(T,F,ot,of,j==0,max(0,lim-visits)))
                ot,of=part[2:4];parts=_gather(comm,part);rounds+=1;visits+=sum(x[4] for x in parts)
                if visits>lim or any(x[1] for x in parts):return result('LIMIT')
                nt,nf=T,F
                for _,_,a,z,_ in parts:nt|=a;nf|=z
                if any(x[0] for x in parts) or nt&nf:ok=True;break
                if (nt,nf)==(T,F):break
                T,F=nt,nf
            if not ok:return result('INVALID')
            # Only the verified target is inserted, on its owner.
            def append():
                if i%P==r:
                    ix.add(p,q)
            _collective(comm,append)
        if not all(_gather(comm,_collective(comm,lambda:_inspect(f,h,n,r,P,K,b,w)==want))):raise ValueError('proof changed during replay')
        return result('VERIFIED')
    finally:
        if f is not None:f.close()
