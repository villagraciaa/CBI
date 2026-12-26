"""DEV83 physical owner-local proof shards and collective exact RUP replay.
Dedicated healthy communicator; immutable local POSIX files, replicated CNF.
No pure-device or real MPI certification. No global proof database gathering.
"""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import os, struct
from .combinatorial_dev import CNFDEV, _nat, _guard, _CAP
from .advanced_quantum_dev import _collective, _same
from .stage71_persistent_dev import _identity
from .stage71_acceleration_dev import _prefix_cnf

_MAGIC=b'CBIRUP83'
_HEADER=struct.Struct('<8s32sIIIIQ')
_OFFSET=32+_HEADER.size


def _controls(cnf,depth,task,rank,ranks,proof_count,block_records,cap):
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    d=_nat(depth,0,min(12,cnf.n));t=_nat(task,0,(1<<d)-1)
    P=_nat(ranks,1,65536);r=_nat(rank,0,P-1);K=_nat(proof_count,1,1000000);b=_nat(block_records,1,65536)
    key,w=_identity(cnf,d)
    _guard(cap,65536+4*cnf.logical_bytes+512*cnf.n+512*P+8*b*w+16*P*w)
    h=_HEADER.pack(_MAGIC,bytes.fromhex(key),d,t,r,P,K)
    return d,t,r,P,K,b,w,h


def _record(p,q,n,i,K):
    p=_nat(p,0,(1<<n)-1);q=_nat(q,0,(1<<n)-1)
    if p&q or (not(p|q))!=(i==K-1):raise ValueError('noncanonical proof row or final empty clause')
    return p,q


def write_rank_owned_rup_shard_dev(cnf,local_rows,path,*,depth,task,rank,ranks,proof_count,block_records=1024,max_workspace_bytes=_CAP):
    """Publish immutable shard of (global proof index, positive mask, negative mask).
    Only indices rank,rank+ranks,... are accepted. No semantic proof claim.
    Caller supplies a separate writable local path per rank.
    """
    d,t,r,P,K,b,w,h=_controls(cnf,depth,task,rank,ranks,proof_count,block_records,max_workspace_bytes)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=None
    try:
        with NamedTemporaryFile(dir=path.parent,prefix='.rup-',delete=False) as f:
            tmp=f.name;f.write(bytes(32));f.write(h);digest=sha256(h);it=iter(local_rows)
            for i in range(r,K,P):
                j,p,q=next(it)
                if _nat(j)!=i:raise ValueError('incorrect owner index')
                p,q=_record(p,q,cnf.n,i,K);z=p.to_bytes(w,'little')+q.to_bytes(w,'little');f.write(z);digest.update(z)
            sentinel=object()
            if next(it,sentinel) is not sentinel:raise ValueError('extra owner rows')
            f.seek(0);f.write(digest.digest());f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
        return digest.hexdigest()
    finally:
        if tmp is not None:os.unlink(tmp)


def verify_rank_owned_rup_dev(cnf,local_path,*,depth,task,proof_count,comm=None,block_records=1024,max_word_work=1_000_000_000,max_workspace_bytes=_CAP):
    """Check complete prefix UNSAT by exact collective unit propagation.
    Each worker only opens its own file; original CNF is replicated and scanned
    cyclically. For each proof addition, gather owner masks, then gather OR-able
    unit proposals/conflict flags. Inductive proof verification in global order.
    No full learned database on any worker. Malformed shards raise collectively;
    semantic failure returns False. Resource bounds are logical, not RSS.
    """
    r=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    gather=lambda x:[x] if comm is None else comm.allgather(x)
    def admit():
        d,t,r,P2,K,b,w,h=_controls(cnf,depth,task,r0,P,proof_count,block_records,max_workspace_bytes)
        work=_nat(max_word_work,1);c=_prefix_cnf(cnf,d,t,max_workspace_bytes)
        if (K*len(c.clauses)+K*(K-1)//2)*(cnf.n+1)*max(1,(cnf.n+63)//64)>work:raise ValueError('RUP work cap')
        return d,t,K,b,w,h,work,c
    r0=r
    d,t,K,b,w,h,work,c=_collective(comm,admit)
    _same(comm,(h[:48],K,b,work,max_workspace_bytes,P))
    f=None;count=len(range(r,K,P));full=(1<<cnf.n)-1
    def inspect():
        f.seek(0);checksum=f.read(32);header=f.read(_HEADER.size)
        if len(checksum)!=32 or header!=h:raise ValueError('invalid shard header')
        digest=sha256(header)
        for k in range(0,count,b):
            size=2*w*min(b,count-k);z=f.read(size)
            if len(z)!=size:raise ValueError('truncated shard')
            digest.update(z)
            for j in range(0,size,2*w):
                _record(int.from_bytes(z[j:j+w],'little'),int.from_bytes(z[j+w:j+2*w],'little'),cnf.n,r+(k+j//(2*w))*P,K)
        if f.read(1) or digest.digest()!=checksum:raise ValueError('shard checksum/size mismatch')
        return checksum
    def open_shard():
        nonlocal f
        f=Path(local_path).open('rb');return inspect()
    def rows(i):
        for j in range(r,len(c.clauses),P):yield c.clauses[j]
        upto=len(range(r,i,P));f.seek(_OFFSET)
        for k in range(0,upto,b):
            size=2*w*min(b,upto-k);z=f.read(size)
            if len(z)!=size:raise ValueError('truncated shard during proof')
            for j in range(0,size,2*w):yield int.from_bytes(z[j:j+w],'little'),int.from_bytes(z[j+w:j+2*w],'little')
    try:
        checksum=_collective(comm,open_shard)
        for i in range(K):
            def target():
                if i%P!=r:return None
                f.seek(_OFFSET+2*w*(i//P));z=f.read(2*w)
                if len(z)!=2*w:raise ValueError('truncated addition')
                return _record(int.from_bytes(z[:w],'little'),int.from_bytes(z[w:],'little'),cnf.n,i,K)
            false,true=gather(_collective(comm,target))[i%P]
            ok=False
            for _ in range(cnf.n+1):
                def scan():
                    T=F=0
                    for p,q in rows(i):
                        if p&q or p&true or q&false:continue
                        u=(p|q)&(full^ (true|false))
                        if not u:return True,0,0
                        if u&(u-1):continue
                        if p&u:T|=u
                        else:F|=u
                    return False,T,F
                proposals=gather(_collective(comm,scan));T=F=0
                for conflict,a,z in proposals:
                    T|=a;F|=z;ok|=conflict
                if ok or T&F:ok=True;break
                if not(T|F):break
                true|=T;false|=F
            if not ok:return False
        return all(gather(_collective(comm,lambda:inspect()==checksum)))
    finally:
        if f is not None:f.close()
