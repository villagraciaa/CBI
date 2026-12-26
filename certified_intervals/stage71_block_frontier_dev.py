"""Exact owner-built block occurrence summaries for immutable paged CNF.
Healthy MPI communicator; metadata replicated, original clause payload not.
Logical admission includes gathered temporary and persistent summary overhead.
"""
from dataclasses import dataclass
from .advanced_quantum_dev import _collective
from .combinatorial_dev import _guard

@dataclass(frozen=True,slots=True)
class _BlockFrontier:
    model: object
    summaries: tuple
    logical_bytes: int
    watch_templates: tuple|None = None
    row_postings: tuple|None = None


def _summarize(data,w):
    positive=negative=0;small=False
    for j in range(0,len(data),2*w):
        p=int.from_bytes(data[j:j+w],'little');q=int.from_bytes(data[j+w:j+2*w],'little')
        if p&q:continue
        positive|=p;negative|=q
        if (p|q).bit_count()<=1:small=True
    return positive,negative,small


def _build_block_frontier(model,comm,cap,*,watch_templates=False,row_index=False):
    # Build exactly once on the owning rank. Allgather only the summaries,
    # not clause payloads. Fail collectively before communication on low cap.
    J=len(model.hashes);w=model.width;P=comm.Get_size();r=comm.Get_rank()
    reserve=65536+J*(1024+16*w)+1024*P
    if watch_templates:reserve+=16*model.count
    if row_index:
        from .stage71_row_frontier_dev import _row_index,_row_reserve
        reserve+=_row_reserve(model)
    def local():
        if model._closed or model.kind!='sat':raise ValueError('open SAT model required')
        _guard(cap,model.logical_bytes+reserve+4096)
        if not watch_templates and not row_index:return tuple(_summarize(model._block(i),w) for i in range(r,J,P))
        from .stage71_watch_templates_dev import _encode_watch_block
        rows=[]
        for i in range(r,J,P):
            data=model._block(i);rows.append((_summarize(data,w),_encode_watch_block(data,w) if watch_templates else None,_row_index(data,w) if row_index else None))
        return tuple(rows)
    parts=comm.allgather(_collective(comm,local))
    def assemble():
        if len(parts)!=P or any(len(x)!=len(range(i,J,P)) for i,x in enumerate(parts)):
            raise ValueError('invalid occurrence summary partition')
        ordered=tuple(parts[i%P][i//P] for i in range(J))
        if not watch_templates and not row_index:return _BlockFrontier(model,ordered,reserve)
        summaries,templates,postings=zip(*ordered) if ordered else ((),(),())
        if watch_templates and any(len(b)!=4*min(model.rows_per_block,model.count-i*model.rows_per_block) for i,b in enumerate(templates)):
            raise ValueError('invalid watch template partition')
        return _BlockFrontier(model,summaries,reserve,templates if watch_templates else None,postings if row_index else None)
    return _collective(comm,assemble)


def _frontier_rows(base,frontier,state):
    model=base.model
    if frontier.model is not model or model._closed:raise ValueError('invalid occurrence summary lifetime')
    w=model.width;rp=model.rows_per_block
    for i,(positive,negative,small) in enumerate(frontier.summaries):
        t,f=state()
        # No non-tautological clause with >=2 literals can become unit or
        # conflicting without a false literal. Read live state at each block.
        if not small and not (positive&f or negative&t):
            for _ in range(min(rp,model.count-i*rp)):yield None
        elif frontier.row_postings is not None:
            from .stage71_row_frontier_dev import _indexed_block_rows
            yield from _indexed_block_rows(model,i,frontier.row_postings[i],state)
        else:
            data=model._block(i)
            for j in range(0,len(data),2*w):
                yield int.from_bytes(data[j:j+w],'little'),int.from_bytes(data[j+w:j+2*w],'little')
    for j in range(base.depth):yield base._unit(j)
