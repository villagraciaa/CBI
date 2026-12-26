"""DEV114 owner-local model integration with existing asynchronous prefix CDCL.
No original clause list replication; exact prefix digest and proof format unchanged.
Healthy MPI communicator and open RankLocalModelDEV on every rank required.
"""
from .rank_local_model_dev import RankLocalModelDEV
from .stage71_paged_cnf_dev import _PagedCNF
from .stage71_async_peer_dev import async_peer_prefix_cdcl_dev,verify_async_peer_prefix_cdcl_dev
from .advanced_quantum_dev import _collective,_same
from .combinatorial_dev import _CAP,_nat

def _view(model,comm,cap,frontier=None):
    from mpi4py import MPI
    if not isinstance(model,RankLocalModelDEV) or model.kind!='sat' or model._closed:
        raise ValueError('open RankLocalModelDEV SAT model required')
    if MPI.Comm.Compare(comm,model._comm) not in (MPI.IDENT,MPI.CONGRUENT):
        raise ValueError('model communicator mismatch')
    cap=min(_nat(cap,1),model.max_workspace_bytes)
    return _PagedCNF(model,cap=cap,_frontier=frontier)

def async_rank_local_prefix_cdcl_dev(model,directory,*,comm,max_workspace_bytes=_CAP,occurrence_frontier=False,watch_templates=False,row_index=False,sharded_row_index=False,posting_cache_bytes=0,**kwargs):
    """Reuse the durable prefix scheduler using a lazy immutable RMA clause view."""
    cnf=_collective(comm,lambda:_view(model,comm,max_workspace_bytes))
    posting_cache_bytes=_collective(comm,lambda:_nat(posting_cache_bytes,0,cnf.max_workspace_bytes))
    _same(comm,(model.digest,cnf.max_workspace_bytes,occurrence_frontier,watch_templates,row_index,sharded_row_index,posting_cache_bytes))
    if posting_cache_bytes and not sharded_row_index:raise ValueError("posting_cache_bytes requires sharded_row_index")
    if (watch_templates or row_index) and not occurrence_frontier:raise ValueError("watch_templates and row_index require occurrence_frontier")
    if sharded_row_index and not row_index:raise ValueError("sharded_row_index requires row_index")
    if occurrence_frontier:
        from .stage71_block_frontier_dev import _build_block_frontier
        frontier=_build_block_frontier(model,comm,cnf.max_workspace_bytes,watch_templates=watch_templates,row_index=row_index and not sharded_row_index)
        if sharded_row_index:
            from .stage71_owner_postings_dev import _build_owner_postings,_attach_owner_postings
            with _build_owner_postings(model,comm,cnf.max_workspace_bytes,frontier,cache_bytes=posting_cache_bytes) as store:
                front=_attach_owner_postings(frontier,store)
                cnf=_collective(comm,lambda:_view(model,comm,max_workspace_bytes,front))
                return async_peer_prefix_cdcl_dev(cnf,directory,comm=comm,max_workspace_bytes=cnf.max_workspace_bytes,**kwargs)
        cnf=_collective(comm,lambda:_view(model,comm,max_workspace_bytes,frontier))
    return async_peer_prefix_cdcl_dev(cnf,directory,comm=comm,max_workspace_bytes=cnf.max_workspace_bytes,**kwargs)

def verify_rank_local_prefix_cdcl_dev(model,directory,result,*,comm,max_workspace_bytes=_CAP,**kwargs):
    """Replay durable certificates directly against the owner-routed original clauses."""
    try:
        cnf=_collective(comm,lambda:_view(model,comm,max_workspace_bytes))
        _same(comm,(model.digest,cnf.max_workspace_bytes))
        return verify_async_peer_prefix_cdcl_dev(cnf,directory,result,comm=comm,max_workspace_bytes=cnf.max_workspace_bytes,**kwargs)
    except (TypeError,ValueError,MemoryError,OSError):return False
