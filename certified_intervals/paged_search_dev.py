"""DEV71 bounded SAT GPU tiles and immutable MPI owner-routed blocks.
Shared disk is used for initial validation only in rank-owned mode. No runtime
MPI/GPU certification. All proof conclusions use inherited exact CPU replay.
"""
from __future__ import annotations
from hashlib import sha256
from itertools import islice
from .advanced_quantum_dev import _collective, _same
from .combinatorial_dev import _nat, _guard, _color
from .disk_sharded_model_dev import DiskShardedModelDEV, _DiskModel, _scan_batch, verify_disk_sharded_search_dev
from .incremental_sharded_search_dev import IncrementalShardedAsyncSearchDEV
from .batched_search_dev import _sat_batch_kernel
from .gpu_graph_bitset_dev import _pack
from .sharded_search_dev import _CAP


def _block_location(i, ranks, blocksize):
    return i % ranks, (i // ranks) * blocksize


def _owned_bytes(count, rows_per_block, rowbytes, rank, ranks):
    nb=(count+rows_per_block-1)//rows_per_block
    k=(nb+ranks-1-rank)//ranks
    if not k:return 0
    i=rank+(k-1)*ranks
    return (k-1)*rows_per_block*rowbytes+min(rows_per_block,count-i*rows_per_block)*rowbytes


class RankOwnedModelDEV(DiskShardedModelDEV):
    """Collectively open a validated model; distribute immutable blocks cyclically.
    Use as a context manager on *all* ranks. Passive-target RMA permits asynchronous
    search/replay without matching remote calls. No concurrent threads or writers.
    The original communicator must remain alive. MPI process failure is fatal.
    Startup still reads/validates disk on each rank; steady-state reads use RMA.
    """
    __slots__=('_comm','_win','_owned','_rank','_ranks','_closed','_MPI')
    def __init__(self,directory,*,comm,cache_bytes=4*1024**2,max_workspace_bytes=_CAP,expected_digest=None):
        if comm is None:raise ValueError('MPI communicator required')
        def prepare():
            from mpi4py import MPI
            # During base validation, _block uses the original disk implementation.
            super(RankOwnedModelDEV,self).__init__(directory,cache_bytes=cache_bytes,max_workspace_bytes=max_workspace_bytes,expected_digest=expected_digest)
            rank,ranks=comm.Get_rank(),comm.Get_size()
            n=_owned_bytes(self.count,self.rows_per_block,self.rowbytes,rank,ranks)
            _guard(self.max_workspace_bytes,self.logical_bytes+n)
            owned=bytearray(n);bs=self.rows_per_block*self.rowbytes
            for i in range(rank,len(self.hashes),ranks):
                data=super(RankOwnedModelDEV,self)._block(i);off=(i//ranks)*bs
                owned[off:off+len(data)]=data
            self._cache.clear();object.__setattr__(self,'_used',0)
            object.__setattr__(self,'logical_bytes',self.logical_bytes+n)
            return MPI,rank,ranks,owned
        MPI,rank,ranks,owned=_collective(comm,prepare)
        _same(comm,(self.kind,self.n,self.count,self.rows_per_block,self.digest,sha256("".join(self.hashes).encode()).hexdigest(),self.max_workspace_bytes,self.cache_bytes))
        # Include worst owner allocation on every rank in admission, so scheduler's
        # identical per-rank controls cannot hide a larger worker footprint.
        largest=_owned_bytes(self.count,self.rows_per_block,self.rowbytes,0,ranks)
        _collective(comm,lambda:_guard(self.max_workspace_bytes,self.logical_bytes-len(owned)+largest))
        object.__setattr__(self,'logical_bytes',self.logical_bytes-len(owned)+largest)
        for key,value in (('_comm',comm),('_MPI',MPI),('_rank',rank),('_ranks',ranks),('_owned',owned),('_closed',False)):
            object.__setattr__(self,key,value)
        win=MPI.Win.Create(owned,disp_unit=1,comm=comm)
        object.__setattr__(self,'_win',win)
        win.Lock_all();win.Sync();comm.Barrier()
    @classmethod
    def create_cnf(cls,*args,**kwargs):
        raise NotImplementedError('create with DiskShardedModelDEV, then collectively open RankOwnedModelDEV')
    @classmethod
    def create_graph(cls,*args,**kwargs):
        raise NotImplementedError('create with DiskShardedModelDEV, then collectively open RankOwnedModelDEV')
    @property
    def owned_payload_bytes(self):return len(self._owned)
    def _block(self,i):
        if not hasattr(self,'_win'):return super()._block(i)
        if self._closed:raise ValueError('closed MPI model')
        if i in self._cache:
            self._cache.move_to_end(i);return self._cache[i]
        n=min(self.rows_per_block,self.count-i*self.rows_per_block)*self.rowbytes
        rank,off=_block_location(i,self._ranks,self.rows_per_block*self.rowbytes)
        if rank==self._rank:data=bytes(memoryview(self._owned)[off:off+n])
        else:
            raw=bytearray(n);self._win.Get([raw,self._MPI.BYTE],rank,target=(off,n,self._MPI.BYTE));self._win.Flush(rank);data=bytes(raw)
        if len(data)!=n or sha256(data).hexdigest()!=self.hashes[i]:raise ValueError('MPI model block checksum mismatch')
        cost=n+256
        if cost<=self.cache_bytes:
            while self._used+cost>self.cache_bytes:
                _,old=self._cache.popitem(last=False);object.__setattr__(self,'_used',self._used-len(old)-256)
            self._cache[i]=data;object.__setattr__(self,'_used',self._used+cost)
        return data
    def close(self):
        if self._closed:return
        self._comm.Barrier();self._win.Unlock_all();self._win.Free()
        self._cache.clear();object.__setattr__(self,'_used',0);object.__setattr__(self,'_owned',bytearray());object.__setattr__(self,'_closed',True)
    def __enter__(self):
        if self._closed:raise ValueError('closed MPI model')
        return self
    def __exit__(self,*exc):self.close()


def _merge_scan(out, tile, offset, count):
    if len(tile)!=len(out):raise ArithmeticError('wrong tile result count')
    for a,b in zip(out,tile):
        if len(b)!=3 or not all(type(x) is int and 0<=x<=count for x in b):raise ArithmeticError('invalid tile scan indices')
        for j,x in enumerate(b):
            if x<count:a[j]=min(a[j],offset+x)


def _tile_budget(n,batch,rows):
    L=max(1,(n+63)//64)
    # Explicit host and GPU arrays, temporary staging, Python row masks and output.
    # Logical bytes only; CUDA context, allocator pools and MPI internals excluded.
    return 16384+rows*(64*L+256)+batch*(64*L+512)


class TiledSATScanDEV:
    """Exact clause-index proposals using bounded GPU staging, not a full CNF.
    CPU reference uses the identical tile/merge contract. GPU results are DEV
    proposals; the caller must independently replay tokens and verify witnesses.
    """
    certified=False
    def __init__(self,model,*,backend='cpu',gpu_device=None,batch=32,tile_rows=1024,max_workspace_bytes=_CAP):
        if not isinstance(model,DiskShardedModelDEV) or model.kind!='sat':raise ValueError('disk CNF required')
        if backend not in ('cpu','gpu'):raise ValueError('invalid backend')
        self.model=model;self.backend=backend;self.batch=_nat(batch,1,4096);self.tile_rows=_nat(tile_rows,1,65536);self.words=max(1,(model.n+63)//64)
        self.logical_bytes=_tile_budget(model.n,self.batch,self.tile_rows)
        _guard(min(_nat(max_workspace_bytes,1),model.max_workspace_bytes),model.logical_bytes+self.logical_bytes)
        if backend=='gpu':
            import numpy as np
            import cupy as cp
            self.np,self.cp=np,cp;self.device=cp.cuda.Device().id if gpu_device is None else _nat(gpu_device,0)
            L=self.words;b=self.batch;r=self.tile_rows
            self.hm=np.empty((2*r,L),dtype=np.uint64);self.ht=np.empty((2*b,L),dtype=np.uint64)
            with cp.cuda.Device(self.device):
                self.dm=cp.empty((2*r,L),dtype=cp.uint64);self.dt=cp.empty((2*b,L),dtype=cp.uint64);self.do=cp.empty((b,3),dtype=cp.int32)
    def __call__(self,states):
        states=list(islice(iter(states),self.batch+1));k=len(states);m=self.model.count
        if k>self.batch:raise ValueError('batch limit')
        mask=(1<<self.model.n)-1;checked=[]
        for a,b in states:
            a,b=_nat(a,0,mask),_nat(b,0,mask)
            if a&b:raise ValueError('overlapping assignment masks')
            checked.append((a,b))
        if not k:return []
        out=[[m,m,m] for _ in checked];it=iter(self.model);L=self.words
        if self.backend=='gpu':
            for i,(a,b) in enumerate(checked):_pack(self.np,self.ht,2*i,L,a);_pack(self.np,self.ht,2*i+1,L,b)
            with self.cp.cuda.Device(self.device):self.dt[:2*k].set(self.ht[:2*k])
        for offset in range(0,m,self.tile_rows):
            rows=list(islice(it,self.tile_rows));nr=len(rows)
            if nr!=min(self.tile_rows,m-offset):raise ValueError('incomplete model tile')
            if self.backend=='cpu':
                # The existing exact clause-major implementation accepts any
                # iterable with a count field; keep this reference independent of CUDA.
                class Tile(list):pass
                t=Tile(rows);t.count=nr;tile=_scan_batch(t,checked)
            else:
                np,cp=self.np,self.cp
                for i,(p,q) in enumerate(rows):_pack(np,self.hm,2*i,L,p);_pack(np,self.hm,2*i+1,L,q)
                tiles=(nr+255)//256
                with cp.cuda.Device(self.device):
                    self.dm[:2*nr].set(self.hm[:2*nr]);self.do[:k].fill(nr)
                    _sat_batch_kernel(self.device)((k*tiles,),(256,),(self.dm,self.dt,np.uint32(nr),np.uint32(L),np.uint32(tiles),self.do))
                    tile=cp.asnumpy(self.do[:k]).tolist()
            _merge_scan(out,tile,offset,nr)
            if all(a[0]<m for a in out):break
        return [(c,m,m) if c<m else (c,u,v) for c,u,v in out]


class _PagedModel(_DiskModel):
    def __init__(self,model,kind,ind,depth,cap,records,batch,size):
        # Reserve the additional scanner workspace before inherited combined
        # model/search admission. Graph CPU needs no tiled SAT buffers.
        reserve=_tile_budget(model.n,batch,1024) if kind=='sat' else 0
        cap=min(cap,model.max_workspace_bytes);_guard(cap,reserve+1)
        super().__init__(model,kind,ind,depth,cap-reserve,records,batch,size)
        self.scan_cap=cap


class PagedShardedAsyncSearchDEV(IncrementalShardedAsyncSearchDEV):
    """CPU/GPU SAT and CPU graph search over disk or rank-owned model blocks.
    Retains the DEV70 disk-v1 proof key and independent CPU replay.
    GPU graph coloring deliberately unsupported; no hidden full graph upload.
    """
    _model_class=_PagedModel
    def _make_worker(self,m,b):
        if m.kind=='sat':return TiledSATScanDEV(m.model,backend=self.backend,gpu_device=self.device,batch=b,max_workspace_bytes=m.scan_cap)
        return lambda ps:[_color(p,m.adj) for p in ps]
    def _run(self,model,directory,kind,ind,**kwargs):
        def check():
            if not isinstance(model,DiskShardedModelDEV):raise ValueError('disk model required')
            if isinstance(model,RankOwnedModelDEV):
                if model._closed or self.comm is not model._comm:raise ValueError('rank-owned model requires its original open communicator')
            if kind!='sat' and self.backend=='gpu':raise NotImplementedError('paged GPU graph coloring pending')
        _collective(self.comm,check)
        _same(self.comm,(type(model).__name__,model.digest,model.rows_per_block))
        return super()._run(model,directory,kind,ind,**kwargs)


def verify_paged_sharded_search_dev(model,directory,*,comm=None,**kwargs):
    """Independent CPU replay; require the owner window's original communicator."""
    def check():
        if not isinstance(model,DiskShardedModelDEV):raise ValueError('disk model required')
        if isinstance(model,RankOwnedModelDEV) and (model._closed or comm is not model._comm):
            raise ValueError('rank-owned model requires its original open communicator')
    _collective(comm,check)
    _same(comm,(type(model).__name__,model.digest,model.rows_per_block))
    return verify_disk_sharded_search_dev(model,directory,comm=comm,**kwargs)
