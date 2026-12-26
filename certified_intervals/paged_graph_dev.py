"""DEV72 bounded graph-color tiles and root-validated owner-local startup.
CUDA/MPI paths remain development-only. Exact CPU proof replay is authoritative.
"""
from __future__ import annotations
from itertools import islice
from pathlib import Path
from .advanced_quantum_dev import _collective, _same
from .combinatorial_dev import _nat, _guard
from .disk_sharded_model_dev import DiskShardedModelDEV, _Adj, _DiskModel
from .incremental_sharded_search_dev import IncrementalShardedAsyncSearchDEV
from .paged_search_dev import RankOwnedModelDEV, PagedShardedAsyncSearchDEV, TiledSATScanDEV, _tile_budget
from .gpu_graph_bitset_dev import _pack
from .sharded_search_dev import _CAP


class RootValidatedRankOwnedModelDEV(RankOwnedModelDEV):
    """One canonical full disk validation (rank 0); all ranks hash own blocks.

    Collective descriptor agreement binds every owner to the root-validated
    block hashes. Requires immutable shared disk through startup and a healthy
    communicator. The root's full graph-symmetry scan remains a bottleneck.
    """
    __slots__=('_startup_rank',)
    def __init__(self,directory,*,comm,**kwargs):
        if comm is None:raise ValueError('MPI communicator required')
        object.__setattr__(self,'_startup_rank',comm.Get_rank())
        super().__init__(directory,comm=comm,**kwargs)
    def _validate_contents(self):
        if self._startup_rank==0:super()._validate_contents()
        # Nonroot owner bytes are checked individually by the inherited prepare
        # before collective descriptor agreement and Win.Create. No user flag.


def _graph_tile_budget(n,batch,rows):
    L=max(1,(n+63)//64)
    return 16384+rows*(32*L+256)+batch*(80*L+512)


class TiledGraphColorDEV:
    """Greedy proper-color bound for batches of clique candidate masks.

    Scan vertices in ascending order, preserving DEV71 _color's partition.
    CPU reference and CUDA use identical tile boundaries; independently checked
    CPU bounds and witnesses remain mandatory in the search controller.
    """
    certified=False
    def __init__(self,model,*,independent=False,backend='cpu',gpu_device=None,batch=32,tile_rows=1024,max_workspace_bytes=_CAP):
        if not isinstance(model,DiskShardedModelDEV) or model.kind!='clique':raise ValueError('disk graph required')
        if type(independent) is not bool or backend not in ('cpu','gpu'):raise ValueError('invalid graph controls')
        self.model=model;self.adj=_Adj(model,independent);self.backend=backend;self.batch=_nat(batch,1,4096)
        self.rows=_nat(tile_rows,1,65536);self.words=max(1,(model.n+63)//64)
        self.logical_bytes=_graph_tile_budget(model.n,self.batch,self.rows)
        _guard(min(_nat(max_workspace_bytes,1),model.max_workspace_bytes),model.logical_bytes+self.logical_bytes)
        if backend=='gpu':
            import numpy as np
            import cupy as cp
            self.np,self.cp=np,cp;self.device=cp.cuda.Device().id if gpu_device is None else _nat(gpu_device,0)
            L=self.words;B=self.batch;r=self.rows
            self.host=np.empty((r,L),dtype=np.uint64);self.start=np.empty((B,L),dtype=np.uint64)
            with cp.cuda.Device(self.device):
                self.devrows=cp.empty((r,L),dtype=cp.uint64);self.rem=cp.empty((B,L),dtype=cp.uint64);self.avail=cp.empty_like(self.rem)
                self.kernel=cp.RawKernel(Path(__file__).with_name('gpu').joinpath('paged_graph_color_dev.cu').read_text(),'cbi_paged_graph_color_tile')
    def __call__(self,masks):
        masks=list(islice(iter(masks),self.batch+1));k=len(masks)
        if k>self.batch:raise ValueError('batch limit')
        limit=(1<<self.model.n)-1;masks=[_nat(x,0,limit) for x in masks]
        if not k or not any(masks):return [0]*k
        counts=[0]*k;n=self.model.n
        if self.backend=='cpu':
            rem=masks[:]
            while any(rem):
                avail=rem[:]
                for j,x in enumerate(rem):counts[j]+=bool(x)
                for offset in range(0,n,self.rows):
                    end=min(n,offset+self.rows)
                    # Only visit selected vertices; the same row serves all states.
                    todo=0
                    for a in avail:todo|=a
                    todo&=((1<<end)-1)^((1<<offset)-1)
                    while todo:
                        bit=todo&-todo;v=bit.bit_length()-1;row=self.adj[v];union=0
                        for j,a in enumerate(avail):
                            if a&bit:rem[j]^=bit;avail[j]=a&~(bit|row)
                            union|=avail[j]
                        todo&=union
            return counts
        np,cp=self.np,self.cp;L=self.words
        for j,p in enumerate(masks):_pack(np,self.start,j,L,p)
        with cp.cuda.Device(self.device):
            self.rem[:k].set(self.start[:k]);active=[bool(p) for p in masks]
            while any(active):
                for j,a in enumerate(active):counts[j]+=a
                if any(c>p.bit_count() for c,p in zip(counts,masks)):raise ArithmeticError('graph color made no progress')
                self.avail[:k]=self.rem[:k]
                for offset in range(0,n,self.rows):
                    nr=min(n-offset,self.rows)
                    for j in range(nr):_pack(np,self.host,j,L,self.adj[offset+j])
                    self.devrows[:nr].set(self.host[:nr])
                    self.kernel((k,),(64,),(self.devrows,self.rem,self.avail,np.uint32(offset),np.uint32(nr),np.uint32(L)))
                active=cp.asnumpy(cp.any(self.rem[:k],axis=1)).tolist()
        return counts


class _TiledGraphModel(_DiskModel):
    def __init__(self,model,kind,ind,depth,cap,records,batch,size):
        reserve=(_tile_budget if kind=='sat' else _graph_tile_budget)(model.n,batch,1024)
        cap=min(cap,model.max_workspace_bytes);_guard(cap,reserve+1)
        super().__init__(model,kind,ind,depth,cap-reserve,records,batch,size);self.scan_cap=cap


class TiledGraphPagedSearchDEV(PagedShardedAsyncSearchDEV):
    """Paged SAT and graph candidates, preserving disk-v1 proof semantics."""
    _model_class=_TiledGraphModel
    def _make_worker(self,m,b):
        if m.kind=='sat':return TiledSATScanDEV(m.model,backend=self.backend,gpu_device=self.device,batch=b,max_workspace_bytes=m.scan_cap)
        return TiledGraphColorDEV(m.model,independent=m.ind,backend=self.backend,gpu_device=self.device,batch=b,max_workspace_bytes=m.scan_cap)
    def _run(self,model,directory,kind,ind,**kwargs):
        def check():
            if not isinstance(model,DiskShardedModelDEV):raise ValueError('disk model required')
            if isinstance(model,RankOwnedModelDEV) and (model._closed or self.comm is not model._comm):raise ValueError('rank-owned model requires its original open communicator')
        _collective(self.comm,check)
        _same(self.comm,(type(model).__name__,model.digest,model.rows_per_block))
        return IncrementalShardedAsyncSearchDEV._run(self,model,directory,kind,ind,**kwargs)
