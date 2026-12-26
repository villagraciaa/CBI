"""Owner-only sparse posting payloads, passive RMA and exact ordered RUP.

Trusted healthy ranks, immutable validated CNF model, collective lifecycle.
The directory and coarse block summaries are replicated; the optional bounded
LRU retains immutable decoded copies on demand. Logical memory admission is
conservative accounting, not an RSS or MPI-internal-buffer bound.
"""
from hashlib import sha256
from collections import OrderedDict
from types import MappingProxyType
from struct import pack, unpack_from
from dataclasses import replace
from .stage71_row_frontier_dev import _row_index
from .advanced_quantum_dev import _collective
from .combinatorial_dev import _guard, _nat


def _encode_postings(posts, rows):
    pos, neg, small = posts
    w = (rows + 7) // 8
    out = bytearray(small.to_bytes(w, 'little'))
    for k, mask in sorted([(2*k, m) for k,m in pos.items()] +
                          [(2*k+1, m) for k,m in neg.items()]):
        out.extend(pack('<H', k)); out.extend(mask.to_bytes(w, 'little'))
    return bytes(out)


def _decode_postings(raw, rows, n):
    w = (rows + 7) // 8
    if not w or len(raw) < w or (len(raw)-w) % (w+2):
        raise ValueError('posting length')
    small = int.from_bytes(raw[:w], 'little')
    if small >> rows: raise ValueError('posting range')
    pos = {}; neg = {}; prev = -1
    for off in range(w, len(raw), w+2):
        key = unpack_from('<H', raw, off)[0]
        mask = int.from_bytes(raw[off+2:off+2+w], 'little')
        if not prev < key < 2*n or not mask or mask >> rows:
            raise ValueError('posting key or mask range')
        (neg if key&1 else pos)[key//2] = mask
        prev = key
    return pos, neg, small


def _owner_reserve(model, ranks):
    # Bound storage by the largest owner's *dense worst-case* encoded payload.
    # All ranks use the same admission. Only one decoded block at a time is
    # requested. Include construction/sort/serialization and directory copies.
    J = len(model.hashes); max_block = 0; totals = [0]*ranks; scratch = 0
    for i in range(J):
        rows = min(model.rows_per_block, model.count-i*model.rows_per_block)
        w = (rows+7)//8; b = w+2*model.n*(w+2)
        totals[i%ranks] += b; max_block = max(max_block,b)
        scratch = max(scratch,(2*model.n+1)*(512+16*w)+1024)
    return 65536+1024*(J+ranks)+4*max(totals)+4*max_block+4*scratch


def _posting_charge(rows, size):
    # Conservative logical charge for the two decoded mappings, integer keys
    # and masks, immutable proxies and LRU node. Not a Python RSS bound.
    w = (rows+7)//8
    return 1024 + (1+(size-w)//(w+2))*(512+16*w)


class _OwnerPostings:
    __slots__ = ('model','comm','win','owned','directory','logical_bytes','closed',
                 'remote_gets','remote_bytes','cache_bytes','_cache','cache_used',
                 'cache_hits','cache_misses','cache_evictions')
    def __init__(self, model, comm, owned, directory, reserve, cache_bytes=0):
        self.model=model;self.comm=comm;self.owned=owned;self.directory=directory
        self.logical_bytes=reserve;self.closed=False;self.remote_gets=0;self.remote_bytes=0
        self.cache_bytes=cache_bytes;self._cache=OrderedDict();self.cache_used=0
        self.cache_hits=0;self.cache_misses=0;self.cache_evictions=0
        self.win=model._MPI.Win.Create(owned,disp_unit=1,comm=comm)
        self.win.Lock_all();self.win.Sync();comm.Barrier()
    def __getitem__(self,i):
        if self.closed or self.model._closed:raise ValueError('closed posting window')
        if not isinstance(i,int) or not 0<=i<len(self.directory):raise IndexError(i)
        if self.cache_bytes:
            hit=self._cache.get(i)
            if hit is not None:
                self._cache.move_to_end(i);self.cache_hits+=1
                return hit[1]
            self.cache_misses+=1
        off,size,digest=self.directory[i];owner=i%self.comm.size
        if owner==self.comm.rank:raw=bytes(memoryview(self.owned)[off:off+size])
        else:
            buf=bytearray(size)
            self.win.Get([buf,self.model._MPI.BYTE],owner,target=(off,size,self.model._MPI.BYTE))
            self.win.Flush(owner);raw=bytes(buf)
            self.remote_gets+=1;self.remote_bytes+=size
        if len(raw)!=size or sha256(raw).hexdigest()!=digest:raise ValueError('posting checksum mismatch')
        rows=min(self.model.rows_per_block,self.model.count-i*self.model.rows_per_block)
        posts=_decode_postings(raw,rows,self.model.n)
        if not self.cache_bytes:return posts
        charge=_posting_charge(rows,size)
        # Oversized entries bypass the cache without evicting useful entries.
        if charge<=self.cache_bytes:
            while self.cache_used+charge>self.cache_bytes:
                _,(old_charge,_)=self._cache.popitem(last=False)
                self.cache_used-=old_charge;self.cache_evictions+=1
            pos,neg,small=posts
            posts=(MappingProxyType(pos),MappingProxyType(neg),small)
            self._cache[i]=(charge,posts);self.cache_used+=charge
        return posts
    def close(self):
        if self.closed:return
        self.comm.Barrier();self.win.Unlock_all();self.win.Free()
        self.owned=bytearray();self._cache.clear();self.cache_used=0;self.closed=True
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()


def _build_owner_postings(model,comm,cap,frontier,*,cache_bytes=0):
    J=len(model.hashes);P=comm.size;r=comm.rank
    cache_bytes=_collective(comm,lambda:_nat(cache_bytes,0,cap))
    from .advanced_quantum_dev import _same
    _same(comm,cache_bytes)
    reserve=_owner_reserve(model,P)+cache_bytes
    def local():
        if model._closed or frontier.model is not model or model.kind!='sat':raise ValueError('open matching SAT model required')
        _guard(cap,model.logical_bytes+frontier.logical_bytes+reserve+4096)
        owned=bytearray();entries=[]
        for i in range(r,J,P):
            data=model._block(i);rows=len(data)//(2*model.width)
            raw=_encode_postings(_row_index(data,model.width),rows)
            entries.append((len(owned),len(raw),sha256(raw).hexdigest()));owned.extend(raw)
        return owned,tuple(entries)
    owned,entries=_collective(comm,local)
    parts=comm.allgather(entries)
    def assemble():
        if len(parts)!=P:raise ValueError('posting partition')
        for owner,part in enumerate(parts):
            if len(part)!=len(range(owner,J,P)):raise ValueError('posting partition')
            offset=0
            for i,(off,size,digest) in zip(range(owner,J,P),part):
                rows=min(model.rows_per_block,model.count-i*model.rows_per_block);w=(rows+7)//8
                if off!=offset or not w<=size<=w+2*model.n*(w+2) or (size-w)%(w+2) or len(digest)!=64:
                    raise ValueError('posting directory bounds')
                offset+=size
            if owner==r and offset!=len(owned):raise ValueError('posting payload length')
        return tuple(parts[i%P][i//P] for i in range(J))
    directory=_collective(comm,assemble)
    return _OwnerPostings(model,comm,owned,directory,reserve,cache_bytes)


def _attach_owner_postings(frontier,store):
    return replace(frontier,row_postings=store,logical_bytes=frontier.logical_bytes+store.logical_bytes)
