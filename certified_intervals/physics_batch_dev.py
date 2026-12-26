"""Stage 71N: logical preflight and independent streamed physics batches.
Callbacks are rank-local, noncollective, and may not retain chunk workspaces.
This is a scheduling adapter, not a numerical proof or measured memory cap.
"""
from __future__ import annotations
from dataclasses import dataclass
from operator import index
from .hamiltonian_md_dev import _backend


@dataclass(frozen=True, slots=True)
class PhysicsBatchPlanDEV:
    start: int
    stop: int
    chunk_items: int
    bytes_per_item: int
    fixed_bytes: int
    max_workspace_bytes: int

    @property
    def chunks(self):
        n = self.stop - self.start
        return (n + self.chunk_items - 1) // self.chunk_items

    @property
    def logical_peak_bytes(self):
        return self.fixed_bytes + min(self.chunk_items, self.stop-self.start)*self.bytes_per_item

    def slices(self):
        for a in range(self.start, self.stop, self.chunk_items):
            yield slice(a, min(a+self.chunk_items, self.stop))


def plan_physics_batch_dev(total_items, bytes_per_item, *, fixed_bytes=0,
                           max_workspace_bytes=256*1024**2, rank=0, size=1,
                           max_chunk_items=65536):
    """Allocation-free integer arithmetic; balanced contiguous global ranges.
    Bytes per item must conservatively include simultaneous input, output,
    conversion, solver and sink arrays; fixed_bytes includes persistent buffers.
    Empty shards are allowed. Neither callback allocations nor actual RSS/VRAM
    can be inferred automatically from this user-supplied logical model.
    """
    n,b,f,cap,r,p,k=map(index,(total_items,bytes_per_item,fixed_bytes,
                             max_workspace_bytes,rank,size,max_chunk_items))
    if n<0 or b<=0 or f<0 or cap<=0 or p<=0 or not 0<=r<p or k<=0:
        raise ValueError('invalid batch admission controls')
    if f>cap: raise ValueError('fixed workspace exceeds cap')
    q,rem=divmod(n,p)
    start=r*q+min(r,rem); count=q+int(r<rem)
    # Every rank has the same admission rule, including empty ranks.
    available=(cap-f)//b
    if n and available<1: raise ValueError('one item exceeds remaining workspace')
    return PhysicsBatchPlanDEV(start,start+count,max(1,min(k,available)),b,f,cap)


@dataclass(frozen=True, slots=True)
class PhysicsBatchReceiptDEV:
    plan: PhysicsBatchPlanDEV
    processed_local: int
    chunks_local: int
    status: str='DEV_STREAM_BATCH_PENDING'
    verification_certified: bool=False


def _check_collective(comm, error, config=None):
    if comm is None:
        if error is not None: raise ValueError(error)
        return
    rows=comm.allgather((error,config))
    for r,(err,_) in enumerate(rows):
        if err is not None: raise ValueError(f'batch rank {r}: {err}')
    if any(c!=rows[0][1] for _,c in rows):
        raise ValueError('inconsistent batch controls across ranks')


def stream_physics_batch_dev(total_items, bytes_per_item, compute, consume, *,
                             fixed_bytes=0,max_workspace_bytes=256*1024**2,
                             max_chunk_items=65536,backend='cpu',gpu_device=None,comm=None):
    """Compute(slice, xp) -> chunk result; consume(slice, result) -> None.
    No full input allocation or output collection here. Both callbacks MUST be
    rank-local (pass comm=None to nested solvers), use the selected device/current
    stream and not retain chunk buffers. A sink may write disjoint files/regions.
    Sink writes are not transactional; discard incomplete output after failure.
    All ranks enter once. GPU current stream synchronized per chunk before
    releasing output; callbacks using additional streams must synchronize them.
    No fault tolerance for process crashes, hung callbacks or MPI failure.
    """
    error=None; config=None; plan=None; xp=None
    try:
        r=0 if comm is None else comm.Get_rank(); p=1 if comm is None else comm.Get_size()
        plan=plan_physics_batch_dev(total_items,bytes_per_item,fixed_bytes=fixed_bytes,
              max_workspace_bytes=max_workspace_bytes,rank=r,size=p,max_chunk_items=max_chunk_items)
        config=(index(total_items),plan.bytes_per_item,plan.fixed_bytes,
                plan.max_workspace_bytes,index(max_chunk_items),backend)
        if not callable(compute) or not callable(consume): raise TypeError('callbacks required')
        xp=_backend(backend,gpu_device)
    except Exception as e: error=f'{type(e).__name__}: {e}'
    _check_collective(comm,error,config)
    done=chunks=0; error=None
    try:
        for sl in plan.slices():
            result=compute(sl,xp)
            consume(sl,result)
            if backend=='gpu': xp.cuda.get_current_stream().synchronize()
            del result
            done+=sl.stop-sl.start; chunks+=1
    except Exception as e: error=f'{type(e).__name__}: {e}'
    _check_collective(comm,error)
    return PhysicsBatchReceiptDEV(plan,done,chunks)
