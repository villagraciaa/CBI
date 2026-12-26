"""Bounded-memory independent RUP replay of existing DEV77 prefix files.
Shared immutable POSIX file, replicated original CNF, disjoint proof checks.
No live MPI or device certification. No proof database allocation.
"""
from hashlib import sha256
from pathlib import Path
import struct
from .combinatorial_dev import CNFDEV,_nat,_guard,_CAP,verify_sat_assignment_dev
from .stage71_acceleration_dev import _prefix_cnf
from .stage71_persistent_dev import _identity
from .advanced_quantum_dev import _collective,_same


def verify_streamed_prefix_cdcl_dev(cnf,directory,*,depth,task,comm=None,block_records=1024,max_learned=100000,max_word_work=1_000_000_000,max_workspace_bytes=_CAP):
    """Existing immutable .proof file; all ranks independently hash and check
    format, then rank i checks additions i,i+P,... by streaming prior rows.
    Memory O(original CNF + block_records*word_width + assignment masks).
    Worst-case reread work quadratic in proof length; no runtime speed claim.
    Valid SAT witness or complete UNSAT refutation returns True. Missing file,
    malformed input and resource limits raise; semantically invalid proof False.
    """
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def admit():
        if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
        d=_nat(depth,0,min(12,cnf.n));t=_nat(task,0,(1<<d)-1);k=_nat(max_learned,1,1000000);b=_nat(block_records,1,65536);work=_nat(max_word_work,1)
        key,w=_identity(cnf,d);_guard(max_workspace_bytes,65536+4*cnf.logical_bytes+512*cnf.n+512*P+8*b*w)
        c=_prefix_cnf(cnf,d,t,max_workspace_bytes)
        return c,d,t,k,b,work,key,w,Path(directory)/key/f'{t:04x}.proof'
    c,d,t,k,b,work,key,w,path=_collective(comm,admit);_same(comm,(key,d,t,k,b,work,max_workspace_bytes))
    def inspect(f):
        f.seek(0);h=f.read(77)
        if len(h)!=77 or h[32:64]!=bytes.fromhex(key):raise ValueError('invalid proof header')
        tid,kind,K=struct.unpack('<IBQ',h[64:]);
        if tid!=t:raise ValueError('wrong proof task')
        if kind==1 and K==0: length=w
        elif kind==2 and 1<=K<=k:length=2*w*K
        else:raise ValueError('invalid proof kind/count')
        digest=sha256(h[32:]);last=None;full=(1<<c.n)-1
        if kind==1:
            z=f.read(w)
            if len(z)!=w:raise ValueError('short witness')
            digest.update(z);x=int.from_bytes(z,'little');valid=x<=full and verify_sat_assignment_dev(c,x)
        else:
            valid=True;x=None
            for j in range(0,K,b):
                size=min(b,K-j)*2*w;z=f.read(size)
                if len(z)!=size:raise ValueError('short proof block')
                digest.update(z)
                for a in range(0,size,2*w):
                    p=int.from_bytes(z[a:a+w],'little');q=int.from_bytes(z[a+w:a+2*w],'little');i=j+a//(2*w);last=(p,q)
                    if (p|q)>full or p&q or (not(p|q) and i!=K-1):valid=False
            if last!=(0,0):valid=False
        if f.read(1) or digest.digest()!=h[:32]:raise ValueError('proof checksum/length mismatch')
        return kind,K,valid,x,h[:32].hex()
    # Open each file under collective exception handling, close if any rank fails.
    f=None
    try:
        def op():
            nonlocal f
            f=path.open('rb');return inspect(f)
        kind,K,valid,x,digest=_collective(comm,op);_same(comm,(kind,K,valid,x,digest))
        if not valid:return False
        if kind==1:return True
        m=len(c.clauses);L=max(1,(c.n+63)//64)
        if (K*m+K*(K-1)//2)*(c.n+1)*L>work:raise ValueError('streamed proof worst-case work admission')
        def rows(i):
            yield from c.clauses
            f.seek(77)
            for j in range(0,i,b):
                z=f.read(min(b,i-j)*2*w)
                if len(z)!=min(b,i-j)*2*w:raise ValueError('truncated proof during replay')
                for a in range(0,len(z),2*w):yield int.from_bytes(z[a:a+w],'little'),int.from_bytes(z[a+w:a+2*w],'little')
        def local():
            for i in range(rank,K,P):
                f.seek(77+2*w*i);z=f.read(2*w)
                if len(z)!=2*w:raise ValueError('truncated proof addition')
                false=int.from_bytes(z[:w],'little');true=int.from_bytes(z[w:],'little');ok=False
                for _ in range(c.n+1):
                    for p,q in rows(i):
                        if p&q or p&true or q&false:continue
                        u=(p|q)&~(true|false)
                        if not u:ok=True;break
                        if u&(u-1):continue
                        if p&u:true|=u
                        else:false|=u
                        break
                    else:break
                    if ok:break
                if not ok:return False
            # Rehash from same descriptor after replay; assumes no concurrent writers.
            return inspect(f)==(kind,K,valid,x,digest)
        ok=_collective(comm,local);return ok if comm is None else all(comm.allgather(ok))
    finally:
        if f is not None:f.close()
