"""Bounded adaptive rational box subdivision with explicit partition replay.
Leaf bounds reuse DEV131. Witnesses are exact attainable objective values.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from .combinatorial_dev import _CAP, _nat, _guard
from .stage72_relu_dev import _prepare, _q, _checked, _sum, certify_relu_network_dev

@dataclass(frozen=True, slots=True)
class ReLUSubdivisionDEVResult:
    bounds: tuple
    attained_bounds: tuple
    root_bounds: tuple
    splits: tuple
    leaf_count: int
    status: str
    tolerance: F


def _setup(layers, box, objectives, max_leaves, max_depth, tolerance, cap, work):
    k=_nat(max_leaves,1,512); depth=_nat(max_depth,0,32); tol=_q(tolerance)
    if tol<0: raise ValueError('negative tolerance')
    n=_nat(len(box),1,256); d=_nat(len(layers),1,32)
    sizes=[n]
    for W,b in layers:sizes.append(_nat(len(W),1,256))
    m=sizes[-1]; no=m if objectives is None else _nat(len(objectives),1,256)
    weights=sum(a*b for a,b in zip(sizes,sizes[1:]))
    # All prospective tree nodes, three point evaluations each, scans and split storage.
    per=(8+4*no+2*n)*weights+16*no*sum(sizes)
    sample=6*(weights+sum(sizes)+no*m)
    total=(2*k-1)*(per+sample+16*(n+no))+8*k*k*(n+no)
    if total>_nat(work,1):raise ValueError('subdivision work admission exceeded')
    reserve=65536+4096*(k*(4*n+8*no+16)+4*no)
    _guard(cap,reserve+1)
    inner=cap-reserve
    layers,box,obj=_prepare(layers,box,objectives,inner,per)
    return layers,box,obj,k,depth,tol,inner,per


def _point(layers,obj,x):
    for i,(W,b) in enumerate(layers):
        x=tuple(_sum((w*v for w,v in zip(row,x) if w),t) for row,t in zip(W,b))
        if i+1<len(layers):x=tuple(max(F(0),v) for v in x)
    return tuple(_sum(w*v for w,v in zip(c,x) if w) for c in obj)


def _node(layers,obj,box,parent,inner,per):
    b=certify_relu_network_dev(layers,box,obj,max_workspace_bytes=inner,max_work=per).bounds
    if parent is not None:b=tuple((max(l,a),min(u,c)) for (l,u),(a,c) in zip(b,parent))
    if any(l>u for l,u in b):raise ArithmeticError('inconsistent child enclosure')
    points=(tuple(l for l,u in box),tuple(u for l,u in box),tuple(_checked((l+u)/2) for l,u in box))
    values=tuple(_point(layers,obj,x) for x in points)
    if any(not l<=v<=u for y in values for v,(l,u) in zip(y,b)):raise ArithmeticError('witness outside enclosure')
    return b,tuple((min(y[j] for y in values),max(y[j] for y in values)) for j in range(len(obj)))


def _merge(a,b):return tuple((min(l,x),max(u,y)) for (l,u),(x,y) in zip(a,b))

def _outer(leaves):
    return tuple((min(b[j][0] for _,b in leaves.values()),max(b[j][1] for _,b in leaves.values())) for j in range(len(next(iter(leaves.values()))[1])))

def _gap(b,w):return max(max(a-l,u-c) for (l,u),(a,c) in zip(b,w))

def _split(box,axis):
    l,u=box[axis]
    if l==u:raise ValueError('degenerate split')
    mid=_checked((l+u)/2)
    return box[:axis]+((l,mid),)+box[axis+1:],box[:axis]+((mid,u),)+box[axis+1:]


def _expand(layers,obj,leaves,witness,p,axis,inner,per):
    box,b=leaves.pop(p)
    for j,child in enumerate(_split(box,axis)):
        cb,cw=_node(layers,obj,child,b,inner,per)
        leaves[2*p+j]=(child,cb);witness=_merge(witness,cw)
    return witness


def _finish(leaves,witness,root,splits,tol):
    b=_outer(leaves)
    if any(not l<=a<=c<=u for (l,u),(a,c) in zip(b,witness)):raise ArithmeticError('global witness outside enclosure')
    return ReLUSubdivisionDEVResult(b,witness,root,tuple(splits),len(leaves),'TOLERANCE' if _gap(b,witness)<=tol else 'LIMIT',tol)


def certify_relu_subdivision_dev(layers,box,objectives=None,*,max_leaves=32,max_depth=16,tolerance=0,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Exact enclosure and attained extrema brackets; LIMIT is still a valid enclosure.
    At each step split the eligible leaf with greatest unresolved extremum gap.
    Choose the widest relative coordinate, ties by smallest index. Budgets are
    conservative logical admission bounds, not runtime or RSS measurements.
    """
    layers,box,obj,k,depth,tol,inner,per=_setup(layers,box,objectives,max_leaves,max_depth,tolerance,max_workspace_bytes,max_work)
    root,witness=_node(layers,obj,box,None,inner,per);leaves={1:(box,root)};splits=[]
    widths=tuple(u-l for l,u in box)
    while len(leaves)<k:
        p=None;priority=tol
        for i,(b,iv) in leaves.items():
            if i.bit_length()-1>=depth or not any(l<u for l,u in b):continue
            g=_gap(iv,witness)
            if g>priority or (g==priority and p is not None and i<p):p=i;priority=g
        if p is None:break
        b=leaves[p][0]
        axis=max((j for j,(l,u) in enumerate(b) if l<u),key=lambda j:((b[j][1]-b[j][0])/widths[j],-j))
        witness=_expand(layers,obj,leaves,witness,p,axis,inner,per);splits.append((p,axis))
    return _finish(leaves,witness,root,splits,tol)


def verify_relu_subdivision_dev(layers,box,result,objectives=None,*,max_leaves=32,max_depth=16,tolerance=0,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Replay supplied partition, independently of adaptive split selection.
    Leaf arithmetic reuses DEV131; not an independent affine-proof checker.
    """
    if type(result) is not ReLUSubdivisionDEVResult or type(result.splits) is not tuple:return False
    try:
        layers,box,obj,k,depth,tol,inner,per=_setup(layers,box,objectives,max_leaves,max_depth,tolerance,max_workspace_bytes,max_work)
        if len(result.splits)>=k:return False
        root,witness=_node(layers,obj,box,None,inner,per);leaves={1:(box,root)}
        for p,axis in result.splits:
            p=_nat(p,1);axis=_nat(axis,0,len(box)-1)
            if p not in leaves or p.bit_length()-1>=depth:return False
            witness=_expand(layers,obj,leaves,witness,p,axis,inner,per)
        return result==_finish(leaves,witness,root,result.splits,tol)
    except (TypeError,ValueError,MemoryError,ArithmeticError,OverflowError,IndexError,KeyError):return False
