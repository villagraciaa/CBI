"""Sparse GNN partition certificates retaining ancestor bounds and witnesses."""
from dataclasses import dataclass
from fractions import Fraction as F
from .combinatorial_dev import _CAP, _nat
from .stage72_relu_dev import _q
from .stage72_gnn_proof_dev import (_model, _leaf, _samples, _reserve_partition,
    GNNAffineProofDEVResult, _ERRORS)
from .stage72_parameter_partition_dev import _children, _intersect, _summary

@dataclass(frozen=True, slots=True)
class MonotoneGNNPartitionDEVResult:
    splits: tuple
    proofs: tuple
    bounds: tuple
    attained: tuple
    tolerance: F
    status: str


def _collect(e,b,o,budget,p,proofs,leaves,samples,parent=None,proof=None):
    c=_leaf(e,b,o,budget,proof);proofs[p]=c
    leaves[p]=c.bounds if parent is None else _intersect(parent,c.bounds)
    for i,v in enumerate(_samples(e,b,o,budget,c)):samples[p,i]=v


def _result(leaves,samples,o,tol,budget):
    budget.tick((len(leaves)+len(samples))*len(o)*8)
    return _summary(leaves,samples,o,tol)


def certify_monotone_gnn_partition_dev(node_count,edges,layers,box,objectives,*,max_leaves=8,tolerance=0,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    """Preserve all parent dual proofs, clipped bounds and attained samples."""
    cap=_nat(max_leaves,1,512);tol=_q(tolerance)
    if tol<0:raise ValueError('negative tolerance')
    e,b,o,budget=_model(node_count,edges,layers,box,objectives,max_workspace_bytes,max_work,max_proof_terms)
    _reserve_partition(e,b,o,budget,2*cap-1)
    boxes={1:b};proofs={};leaves={};samples={};splits=[]
    _collect(e,b,o,budget,1,proofs,leaves,samples)
    widths=tuple(u-l for l,u in b)
    while True:
        bounds,attained,status=_result(leaves,samples,o,tol,budget)
        if status=='TOLERANCE' or len(leaves)>=cap:break
        candidates=[]
        for p,bb in boxes.items():
            budget.tick(len(bb)+len(o))
            if p.bit_length()>32:continue
            axes=[((u-l)/widths[j],-j) for j,(l,u) in enumerate(bb) if u>l]
            gap=max(max(a-l,u-c) for (l,u),(a,c) in zip(leaves[p],attained))
            if axes and gap>tol:candidates.append((gap,-p,max(axes)[1]))
        if not candidates:break
        _,p,j=max(candidates);p=-p;j=-j
        bb=boxes.pop(p);parent=leaves.pop(p);splits.append((p,j))
        for child,cb in zip((2*p,2*p+1),_children(bb,j)):
            boxes[child]=cb;_collect(e,cb,o,budget,child,proofs,leaves,samples,parent)
    return MonotoneGNNPartitionDEVResult(tuple(splits),tuple(sorted(proofs.items())),bounds,attained,tol,status)


def verify_monotone_gnn_partition_dev(node_count,edges,layers,box,objectives,result,*,max_leaves=8,tolerance=0,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    """Check all supplied ancestors and coverage without invoking search."""
    if type(result) is not MonotoneGNNPartitionDEVResult:return False
    try:
        cap=_nat(max_leaves,1,512);tol=_q(tolerance)
        if tol<0 or type(result.splits) is not tuple or len(result.splits)>=cap:return False
        if type(result.proofs) is not tuple or len(result.proofs)!=2*len(result.splits)+1:return False
        given=dict(result.proofs)
        if len(given)!=len(result.proofs) or any(type(k) is not int or type(v) is not GNNAffineProofDEVResult for k,v in given.items()):return False
        e,b,o,budget=_model(node_count,edges,layers,box,objectives,max_workspace_bytes,max_work,max_proof_terms)
        _reserve_partition(e,b,o,budget,2*cap-1)
        boxes={1:b};proofs={};leaves={};samples={}
        _collect(e,b,o,budget,1,proofs,leaves,samples,proof=given[1])
        for p,j in result.splits:
            budget.tick(len(b)+len(o))
            if type(p) is not int or p not in boxes or p.bit_length()>32:return False
            bb=boxes.pop(p);parent=leaves.pop(p)
            for child,cb in zip((2*p,2*p+1),_children(bb,j)):
                boxes[child]=cb;_collect(e,cb,o,budget,child,proofs,leaves,samples,parent,given[child])
        if set(given)!=set(proofs):return False
        bounds,attained,status=_result(leaves,samples,o,tol,budget)
        return result==MonotoneGNNPartitionDEVResult(result.splits,tuple(sorted(proofs.items())),bounds,attained,tol,status)
    except (*_ERRORS,KeyError,AttributeError):return False
