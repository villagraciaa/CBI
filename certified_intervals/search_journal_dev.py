"""Incremental, hash-chained adaptive-search checkpoint journal. DEV only.
This checks storage integrity, not mathematical correctness. Replay with the
original model before resuming. Exclusive single writer, no MPI fault tolerance.
"""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from struct import Struct
import os
from .adaptive_search_dev import AdaptiveSearchCheckpointDEV
from .combinatorial_dev import _nat, _guard

_MAGIC=b'CBISJ1\0\0'
_HEADER=42  # magic 8, model digest 32, kind and complement 2
_MASK=512   # 4096 bits, little endian
_LEN=Struct('<Q')
_RECORD=Struct('<Qq')


def _header(cp):
    if (not isinstance(cp,AdaptiveSearchCheckpointDEV) or type(cp.model_sha256) is not str
        or len(cp.model_sha256)!=64 or any(c not in '0123456789abcdef' for c in cp.model_sha256)
        or cp.kind not in ('sat','clique') or type(cp.independent) is not bool
        or (cp.kind=='sat' and cp.independent)):
        raise ValueError('invalid checkpoint header')
    return _MAGIC+bytes.fromhex(cp.model_sha256)+bytes((cp.kind=='clique',cp.independent))


def _check_best(kind,best,old):
    if type(best) is not int or best<0 or best.bit_length()>4096 or (kind=='sat' and best):
        raise ValueError('invalid incumbent representation')
    if best.bit_count()<old.bit_count():raise ValueError('incumbent cardinality decreased')


class SearchProofJournalDEV:
    """Append only the new proof records at each successful search epoch.

    Frames: little-endian uint64 payload length, 512-byte incumbent mask,
    repeated (uint64 node_id, int64 token), SHA256(prev_digest||length||payload).
    Strict replay checks every frame. Explicit recovery may truncate only an
    incomplete final frame, never a complete frame with an invalid digest.
    A mathematical verifier must still replay all tokens against the model.
    The current checkpoint is kept in memory, bounded by max_records. Prefix
    comparison is linear in the old ledger; disk traffic is incremental.
    Caller owns exclusive path access. No directory fsync or power-loss promise.
    """
    certified=False
    def __init__(self,path,*,max_bytes=32*1024**2,max_records=100_000,recover_tail=False):
        self.path=Path(path);self.cap=_nat(max_bytes,_HEADER);self.mr=_nat(max_records,1,10_000_000)
        if type(recover_tail) is not bool:raise TypeError('boolean recovery flag required')
        self.checkpoint=None;self._digest=None;self._offset=0;self._identity=None;self._failed=False
        if self.path.exists():self._read(recover_tail)

    def _read(self,recover):
        mode='r+b' if recover else 'rb'
        with self.path.open(mode) as f:
            stat=os.fstat(f.fileno());size=stat.st_size;_guard(self.cap,size)
            h=f.read(_HEADER)
            if len(h)!=_HEADER or h[:8]!=_MAGIC or h[40] not in (0,1) or h[41] not in (0,1) or (h[40]==0 and h[41]):
                raise ValueError('invalid journal header')
            kind='clique' if h[40] else 'sat';ind=bool(h[41]);model=h[8:40].hex()
            digest=sha256(h).digest();offset=_HEADER;records=[];best=0
            while offset<size:
                l=f.read(_LEN.size)
                if len(l)!=_LEN.size:
                    if not recover:raise ValueError('incomplete journal frame length')
                    break
                n=_LEN.unpack(l)[0]
                # Bound before allocation. A malformed length is not a recoverable tail.
                if n<_MASK or (n-_MASK)%_RECORD.size or (n-_MASK)//_RECORD.size>self.mr-len(records) or n+_LEN.size+32>self.cap-offset:
                    raise ValueError('invalid journal frame length or record limit')
                if size-offset<_LEN.size+n+32:
                    if not recover:raise ValueError('incomplete journal frame')
                    break
                payload=f.read(n);tag=f.read(32)
                expected=sha256(digest+l+payload).digest()
                if tag!=expected:raise ValueError('journal digest mismatch')
                new=int.from_bytes(payload[:_MASK],'little');_check_best(kind,new,best)
                for i,t in _RECORD.iter_unpack(memoryview(payload)[_MASK:]):
                    if i>2*self.mr:raise ValueError('journal node ID out of range')
                    records.append((i,t))
                best=new;digest=tag;offset+=_LEN.size+n+32
            if offset!=size:
                if not recover:raise ValueError('incomplete journal')
                f.truncate(offset);f.flush();os.fsync(f.fileno())
            self.checkpoint=AdaptiveSearchCheckpointDEV(model,kind,ind,best,tuple(records))
            self._digest=digest;self._offset=offset;self._identity=(stat.st_dev,stat.st_ino)

    def append(self,cp):
        if self._failed:raise RuntimeError('reopen journal after failed write')
        h=_header(cp);old=self.checkpoint
        if type(cp.records) is not tuple or len(cp.records)>self.mr:raise ValueError('journal record limit')
        k=0 if old is None else len(old.records)
        if old is not None and (_header(old)!=h or len(cp.records)<k or any(cp.records[i]!=r for i,r in enumerate(old.records))):
            raise ValueError('journal model or prefix mismatch')
        _check_best(cp.kind,cp.best,0 if old is None else old.best)
        # Validate only suffix; prefix has already been structurally validated.
        count=len(cp.records)-k
        payload_size=_MASK+_RECORD.size*count
        offset=_HEADER if old is None else self._offset
        write_frame=bool(count or cp.best!=(0 if old is None else old.best))
        end=offset+(_LEN.size+payload_size+32 if write_frame else 0);_guard(self.cap,end)
        payload=bytearray(payload_size if write_frame else 0)
        if write_frame:
            payload[:_MASK]=cp.best.to_bytes(_MASK,'little')
            for j in range(count):
                r=cp.records[k+j]
                if (type(r) is not tuple or len(r)!=2 or any(type(x) is not int for x in r)
                    or not 0<=r[0]<=2*self.mr or not -(1<<63)<=r[1]<(1<<63)):
                    raise ValueError('invalid journal record')
                _RECORD.pack_into(payload,_MASK+j*_RECORD.size,*r)
        if old is not None and not write_frame:return
        prev=sha256(h).digest() if old is None else self._digest
        length=_LEN.pack(payload_size)
        hasher=sha256(prev+length);hasher.update(payload)
        tag=hasher.digest() if write_frame else prev
        try:
            with self.path.open('xb' if old is None else 'r+b') as f:
                stat=os.fstat(f.fileno());identity=(stat.st_dev,stat.st_ino)
                if old is None:f.write(h)
                else:
                    if identity!=self._identity or stat.st_size!=self._offset:raise ValueError('journal changed outside writer')
                    f.seek(self._offset)
                if write_frame:f.write(length);f.write(payload);f.write(tag)
                f.flush();os.fsync(f.fileno())
        except BaseException:
            self._failed=True;raise
        self.checkpoint=cp;self._digest=tag;self._offset=end;self._identity=identity

    __call__=append
