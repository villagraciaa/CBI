"""Owner-local original CNF and streamed physical RUP proof transport (DEV85).
Healthy dedicated communicator only. No MPI fault recovery, no GPU certification.
Immutable source files required during calls; callers provide trusted model digest.
"""
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
import os, struct
from .combinatorial_dev import _nat,_guard,_CAP
from .advanced_quantum_dev import _collective,_same
from .rank_owned_rup_dev import _HEADER,_OFFSET,_MAGIC,_record


def _rank(comm):
    return (0,1) if comm is None else (comm.Get_rank(),comm.Get_size())


def _gather(comm,x):return [x] if comm is None else comm.allgather(x)


def _config(n,m,depth,task,K,key,b,cap,P):
    n=_nat(n,0,4096);m=_nat(m,0,1000000);d=_nat(depth,0,min(n,12));t=_nat(task,0,(1<<d)-1)
    K=_nat(K,1,1000000);b=_nat(b,1,65536);P=_nat(P,1,4096)
    if not isinstance(key,str) or len(key)!=64:raise ValueError('expected canonical model SHA256 hex')
    key=bytes.fromhex(key)
    if len(key)!=32:raise ValueError('invalid SHA256 digest')
    w=max(1,(n+7)//8)
    _guard(cap,65536+(1024+16*w)*P+16*w*b+256*b)
    return n,m,d,t,K,key,b,w


def _header(key,d,t,r,P,K):return _HEADER.pack(_MAGIC,key,d,t,r,P,K)


def _inspect(f,h,n,r,P,K,b,w):
    f.seek(0);want=f.read(32);head=f.read(_HEADER.size)
    if len(want)!=32 or head!=h:raise ValueError('invalid proof shard identity')
    dig=sha256(head);count=len(range(r,K,P))
    for k in range(0,count,b):
        z=f.read(2*w*min(b,count-k))
        if len(z)!=2*w*min(b,count-k):raise ValueError('truncated proof shard')
        dig.update(z)
        for j in range(0,len(z),2*w):_record(int.from_bytes(z[j:j+w],'little'),int.from_bytes(z[j+w:j+2*w],'little'),n,r+P*(k+j//(2*w)),K)
    if f.read(1) or dig.digest()!=want:raise ValueError('proof shard checksum mismatch')
    return want


def _model_rows(rows,n,m,r,P,w,cap,b):
    count=len(range(r,m,P));_guard(cap,65536+(1024+16*w)*P+16*w*b+256*b+count*(256+4*w))
    it=iter(rows);out=[];full=(1<<n)-1
    for i in range(r,m,P):
        j,p,q=next(it)
        if _nat(j)!=i:raise ValueError('original CNF owner/index mismatch')
        out.append((_nat(p,0,full),_nat(q,0,full)))
    sentinel=object()
    if next(it,sentinel) is not sentinel:raise ValueError('extra CNF rows')
    return tuple(out)


def verify_partitioned_cnf_rup_dev(n,clause_count,local_cnf_rows,local_path,*,model_sha256,depth,task,proof_count,comm=None,block_records=1024,max_word_work=1_000_000_000,max_workspace_bytes=_CAP,cache_proof=False):
    """Independent RUP verifier, cyclic ownership of original CNF and proof.
    Caller supplies trusted DEV83 model digest and local (index,pos,neg) rows.
    Hash original rows in global order in bounded blocks; only local model kept.
    All prefix assumptions checked on their cyclic owners. Semantic false -> False.
    Optional owner-local cache avoids repeated proof reads, within explicit logical
    workspace admission. Cache mode also propagates units locally during a scan.
    """
    r,P=_rank(comm)
    n,m,d,t,K,key,b,w=_collective(comm,lambda:_config(n,clause_count,depth,task,proof_count,model_sha256,block_records,max_workspace_bytes,P))
    work=_collective(comm,lambda:_nat(max_word_work,1));_same(comm,(n,m,d,t,K,key,b,work,max_workspace_bytes,cache_proof))
    def admit():
        if type(cache_proof) is not bool:raise TypeError('cache_proof must be bool')
        if cache_proof:
            _guard(max_workspace_bytes,65536+(1024+16*w)*P+16*w*b+256*b+(len(range(r,m,P))+len(range(r,K,P)))*(256+4*w))
        if (K*(m+d)+K*(K-1)//2)*(n+1)*max(1,(n+63)//64)>work:raise ValueError('RUP work admission')
        return _model_rows(local_cnf_rows,n,m,r,P,w,max_workspace_bytes,b)
    local=_collective(comm,admit)
    dig=sha256(b'CBI-CDCL-PREFIX-1'+struct.pack('<IIQ',n,d,m))
    # Each block has at most b globally ordered rows, no complete CNF gather.
    for start in range(0,m,b):
        stop=min(m,start+b);first=start+(r-start)%P
        data=b''.join(p.to_bytes(w,'little')+q.to_bytes(w,'little') for p,q in (local[i//P] for i in range(first,stop,P)))
        parts=_gather(comm,data)
        for i in range(start,stop):
            owner=i%P;offset=2*w*((i-(start+(owner-start)%P))//P)
            dig.update(parts[owner][offset:offset+2*w])
    if dig.digest()!=key:raise ValueError('original CNF model digest mismatch')
    h=_header(key,d,t,r,P,K);f=None;full=(1<<n)-1;cached=None
    def open_file():
        nonlocal f,cached
        f=Path(local_path).open('rb');want=_inspect(f,h,n,r,P,K,b,w)
        if cache_proof:
            # Bind precisely the bytes being cached to the validated checksum.
            f.seek(_OFFSET);dig=sha256(h);rows=[];count=len(range(r,K,P))
            for start in range(0,count,b):
                need=2*w*min(b,count-start);z=f.read(need)
                if len(z)!=need:raise ValueError('proof changed while caching')
                dig.update(z)
                for j in range(0,need,2*w):
                    rows.append(_record(int.from_bytes(z[j:j+w],'little'),int.from_bytes(z[j+w:j+2*w],'little'),n,r+P*(start+j//(2*w)),K))
            if f.read(1) or dig.digest()!=want:raise ValueError('proof changed while caching')
            cached=tuple(rows)
        return want
    def scan(i,true,false):
        T=F=0
        def rows():
            yield from local
            for j in range(d):
                if (m+j)%P==r:yield (1<<j,0) if t>>j&1 else (0,1<<j)
            count=len(range(r,i,P))
            if cached is not None:
                for j in range(count):yield cached[j]
                return
            f.seek(_OFFSET)
            for k in range(0,count,b):
                size=2*w*min(b,count-k);z=f.read(size)
                if len(z)!=size:raise ValueError('proof changed during replay')
                for j in range(0,size,2*w):yield int.from_bytes(z[j:j+w],'little'),int.from_bytes(z[j+w:j+2*w],'little')
        for p,q in rows():
            if p&q or p&true or q&false:continue
            u=(p|q)&(full^(true|false))
            if not u:return True,0,0
            if u&(u-1):continue
            if p&u:
                T|=u
                if cache_proof:true|=u
            else:
                F|=u
                if cache_proof:false|=u
        return False,T,F
    try:
        want=_collective(comm,open_file)
        for i in range(K):
            def target():
                if i%P!=r:return None
                if cached is not None:return cached[i//P]
                f.seek(_OFFSET+2*w*(i//P));z=f.read(2*w)
                if len(z)!=2*w:raise ValueError('truncated addition')
                return _record(int.from_bytes(z[:w],'little'),int.from_bytes(z[w:],'little'),n,i,K)
            false,true=_gather(comm,_collective(comm,target))[i%P];ok=False
            for _ in range(n+1):
                T=F=0
                for conflict,a,z in _gather(comm,_collective(comm,lambda:scan(i,true,false))):ok|=conflict;T|=a;F|=z
                if ok or T&F:ok=True;break
                if not(T|F):break
                true|=T;false|=F
            if not ok:return False
        return all(_gather(comm,_collective(comm,lambda:_inspect(f,h,n,r,P,K,b,w)==want)))
    finally:
        if f is not None:f.close()


def transport_rup_shards_dev(n,clause_count,local_sources,local_destination,*,model_sha256,depth,task,proof_count,old_ranks,comm=None,block_records=1024,max_disk_bytes=2**34,max_workspace_bytes=_CAP):
    """Collective physical migration. Old shard s is accessible only on rank s%P.
    local_sources yields (old_rank,path) in that order. New rank writes only its
    own destination. One old source block per round, alltoall owner routing.
    All inputs verified before publication; no cross-filesystem atomic commit.
    A failure during final publish can leave a subset of valid output files;
    never use an incomplete set. No semantic proof acceptance by transport.
    """
    r,P=_rank(comm)
    n,m,d,t,K,key,b,w=_collective(comm,lambda:_config(n,clause_count,depth,task,proof_count,model_sha256,block_records,max_workspace_bytes,P))
    old=_collective(comm,lambda:_nat(old_ranks,1,4096));disk=_collective(comm,lambda:_nat(max_disk_bytes,1));_same(comm,(n,m,d,t,K,key,b,old,disk,max_workspace_bytes))
    dest=Path(local_destination);tmp=None;out=None;src=None;h=_header(key,d,t,r,P,K)
    def setup():
        nonlocal tmp,out
        _guard(max_workspace_bytes,65536+1024*(P+old)+32*w*b+512*b)
        if comm is not None and not hasattr(comm,'alltoall'):raise ValueError('alltoall required')
        if _OFFSET+2*w*len(range(r,K,P))>disk:raise ValueError('local disk cap')
        it=iter(local_sources);paths={}
        for s in range(r,old,P):
            j,p=next(it)
            if _nat(j)!=s:raise ValueError('source owner/index mismatch')
            paths[s]=Path(p)
        sentinel=object()
        if next(it,sentinel) is not sentinel:raise ValueError('extra sources')
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        dest.parent.mkdir(parents=True,exist_ok=True)
        out=NamedTemporaryFile(dir=dest.parent,prefix='.cbi-transfer-',delete=False);tmp=out.name
        out.write(bytes(32));out.write(h);out.truncate(_OFFSET+2*w*len(range(r,K,P)))
        return paths
    try:
        paths=_collective(comm,setup);received=0
        for s in range(old):
            owner=s%P;count=len(range(s,K,old));sh=_header(key,d,t,s,old,K);dig=sha256(sh);want=None
            def open_source():
                nonlocal src,want
                if r==owner:
                    src=paths[s].open('rb');want=src.read(32)
                    if len(want)!=32 or src.read(_HEADER.size)!=sh:raise ValueError('source header mismatch')
            _collective(comm,open_source)
            for k in range(0,count,b):
                num=min(b,count-k)
                def route():
                    send=[[] for _ in range(P)]
                    if r==owner:
                        data=src.read(2*w*num)
                        if len(data)!=2*w*num:raise ValueError('source truncated')
                        dig.update(data)
                        for j in range(num):
                            i=s+old*(k+j);z=data[2*w*j:2*w*(j+1)]
                            _record(int.from_bytes(z[:w],'little'),int.from_bytes(z[w:],'little'),n,i,K)
                            send[i%P].append((i,z))
                    return send
                send=_collective(comm,route);recv=send if comm is None else comm.alltoall(send)
                def store():
                    expected=[i for i in range(s+old*k,s+old*(k+num),old) if i%P==r]
                    rows=recv[owner]
                    if any(recv[j] for j in range(P) if j!=owner) or [i for i,z in rows]!=expected:raise ValueError('transport index mismatch')
                    for i,z in rows:
                        if len(z)!=2*w:raise ValueError('transport record size')
                        out.seek(_OFFSET+2*w*(i//P))
                        if out.write(z)!=2*w:raise OSError('short write')
                    return len(rows)
                received+=_collective(comm,store)
            def finish_source():
                nonlocal src
                if r==owner:
                    if src.read(1) or dig.digest()!=want:raise ValueError('source checksum mismatch')
                    src.close();src=None
            _collective(comm,finish_source)
        def seal():
            if received!=len(range(r,K,P)):raise ValueError('incomplete output coverage')
            out.flush();out.seek(32);digest=sha256()
            while True:
                z=out.read(max(_HEADER.size,2*w*b))
                if not z:break
                digest.update(z)
            out.seek(0);out.write(digest.digest());out.flush();os.fsync(out.fileno());out.close()
            return digest.hexdigest()
        checksum=_collective(comm,seal)
        def publish():
            os.link(tmp,dest);fd=os.open(dest.parent,os.O_RDONLY)
            try:os.fsync(fd)
            finally:os.close(fd)
        _collective(comm,publish);return checksum
    finally:
        if src is not None:src.close()
        if out is not None:out.close()
        if tmp is not None:os.unlink(tmp)
