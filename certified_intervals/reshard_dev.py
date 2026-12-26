"""Bounded offline proof sharding and migration. No semantic proof acceptance.
Source shards must be accessible to this process; actual rank-local transfer
is a deployment operation. Destination parent must be private to the caller.
"""
from collections import OrderedDict
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
from itertools import islice
import os
from .combinatorial_dev import _nat,_guard,_CAP
from .rank_owned_rup_dev import _controls,_record,_OFFSET,_HEADER,_MAGIC


def _publish(cnf,rows,destination,depth,task,P,K,b,cap,disk,handles):
    P=_nat(P,1,4096);K=_nat(K,1,1000000);handles=_nat(handles,1,128);b=_nat(b,1,65536)
    d,t,_,_,_,_,w,header=_controls(cnf,depth,task,0,P,K,b,cap)
    key=_HEADER.unpack(header)[1]
    _guard(cap,65536+4*cnf.logical_bytes+4096*P+16*b*w+16384*handles)
    if _OFFSET*P+2*w*K>_nat(disk,1):raise ValueError('proof disk admission')
    dst=Path(destination);dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() or dst.is_symlink():raise FileExistsError(dst)
    with TemporaryDirectory(prefix='.cbi-reshard-',dir=dst.parent) as tmp:
        staging=Path(tmp)/'output';staging.mkdir();paths=[staging/f'rank-{r:05d}.rup' for r in range(P)]
        for r,p in enumerate(paths):
            h=_HEADER.pack(_MAGIC,key,d,t,r,P,K)
            with p.open('xb') as f:f.write(bytes(32));f.write(h);f.truncate(_OFFSET+2*w*len(range(r,K,P)))
        cache=OrderedDict();count=0
        try:
            for i,p,q in rows:
                i=_nat(i,0,K-1);p,q=_record(p,q,cnf.n,i,K);r=i%P
                if r not in cache:
                    if len(cache)==handles:cache.popitem(last=False)[1].close()
                    cache[r]=paths[r].open('r+b',buffering=0)
                cache.move_to_end(r);f=cache[r];f.seek(_OFFSET+2*w*(i//P));z=p.to_bytes(w,'little')+q.to_bytes(w,'little')
                if f.write(z)!=len(z):raise OSError('short proof write')
                count+=1
            if count!=K:raise ValueError('wrong proof count')
        finally:
            for f in cache.values():f.close()
        for p in paths:
            with p.open('r+b') as f:
                f.seek(32);h=sha256()
                while True:
                    z=f.read(max(_HEADER.size,2*w*b))
                    if not z:break
                    h.update(z)
                f.seek(0);f.write(h.digest());f.flush();os.fsync(f.fileno())
        fd=os.open(staging,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
        # Private parent: no concurrent destination creators. Never replace a known path.
        if dst.exists() or dst.is_symlink():raise FileExistsError(dst)
        os.rename(staging,dst)
        fd=os.open(dst.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    return tuple(dst/p.name for p in paths)


def shard_rup_proof_dev(cnf,proof,destination,*,depth,task,ranks,proof_count,block_records=1024,max_open_files=16,max_disk_bytes=2**34,max_workspace_bytes=_CAP):
    """Consume exactly K ordered (positive,negative) masks, stream to shards.
    Structurally valid output is not an UNSAT certificate until independent RUP replay.
    """
    K=_nat(proof_count,1,1000000)
    def rows():
        it=iter(proof)
        for i in range(K):
            try:p,q=next(it)
            except StopIteration as exc:raise ValueError('short proof') from exc
            yield i,p,q
        sentinel=object()
        if next(it,sentinel) is not sentinel:raise ValueError('extra proof row')
    return _publish(cnf,rows(),destination,depth,task,ranks,K,block_records,max_workspace_bytes,max_disk_bytes,max_open_files)


def reshard_rup_proof_dev(cnf,source_paths,destination,*,depth,task,old_ranks,new_ranks,proof_count,block_records=1024,max_open_files=16,max_disk_bytes=2**34,max_workspace_bytes=_CAP):
    """Offline migration between arbitrary cyclic rank counts. Every input row
    is read once, checksum validated before publication, and routed by index.
    Each old shard must be accessible locally; callers distribute outputs later.
    """
    P=_nat(old_ranks,1,4096);K=_nat(proof_count,1,1000000);b=_nat(block_records,1,65536)
    paths=tuple(islice(iter(source_paths),P+1))
    if len(paths)!=P:raise ValueError('source shard count mismatch')
    d,t,_,_,_,_,w,header=_controls(cnf,depth,task,0,P,K,b,max_workspace_bytes);key=_HEADER.unpack(header)[1]
    def rows():
        for r,path in enumerate(paths):
            h=_HEADER.pack(_MAGIC,key,d,t,r,P,K);count=len(range(r,K,P))
            with Path(path).open('rb') as f:
                want=f.read(32);header=f.read(_HEADER.size)
                if len(want)!=32 or header!=h:raise ValueError('invalid input shard identity')
                digest=sha256(header)
                for k in range(0,count,b):
                    length=2*w*min(b,count-k);z=f.read(length)
                    if len(z)!=length:raise ValueError('truncated input shard')
                    digest.update(z)
                    for j in range(0,length,2*w):
                        yield r+P*(k+j//(2*w)),int.from_bytes(z[j:j+w],'little'),int.from_bytes(z[j+w:j+2*w],'little')
                if f.read(1) or digest.digest()!=want:raise ValueError('input shard checksum/size mismatch')
    return _publish(cnf,rows(),destination,depth,task,new_ranks,K,b,max_workspace_bytes,max_disk_bytes,max_open_files)
