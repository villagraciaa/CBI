"""Monotone rational joint input/parameter box subdivision (CPU DEV).
Every retained node has a DEV135 proof. Independent coverage reconstruction
and nominal dual checking, with deterministic signed-perturbation replay.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from .combinatorial_dev import _CAP, _guard, _nat
from .stage72_relu_dev import _q, _checked, _sum
from .stage72_uncertain_dev import (_setup, _mid, UncertainReLUDEVResult,
    certify_uncertain_relu_dev, verify_uncertain_relu_dev)

@dataclass(frozen=True, slots=True)
class ParameterPartitionDEVResult:
    splits: tuple
    proofs: tuple
    bounds: tuple
    attained: tuple
    tolerance: F
    status: str


def _domain(layers, box, objectives, max_leaves, cap, work, terms):
    count=2*_nat(max_leaves,1,512)-1
    _nat(terms,1)
    p,_,b,o,_,_=_setup(layers,box,objectives,cap,work)
    shape=tuple((len(W),len(W[0])) for W,_ in p)
    root=b+tuple(t for W,bs in p for t in (*tuple(v for row in W for v in row),*bs))
    # Reserve for all retained box/proof records and rational summaries; each
    # proof also receives a separate equal share of logical memory/work.
    reserve=65536+count*4096*(len(root)*3+len(o)*8+16)
    _guard(cap,reserve+count)
    work_reserve=count*(128+32*len(root)+32*len(o)+16*len(o)*shape[-1][0])+32*count*count*(len(root)+len(o))
    if work<=work_reserve:raise ValueError('partition work admission')
    opts=dict(max_workspace_bytes=(cap-reserve)//count,
              max_work=(work-work_reserve)//count,max_proof_terms=terms)
    return root,shape,len(b),o,opts


def _unpack(b,shape,n):
    i=n; layers=[]
    for m,k in shape:
        W=tuple(tuple(b[i+j*k:i+(j+1)*k]) for j in range(m));i+=m*k
        layers.append((W,b[i:i+m]));i+=m
    return tuple(layers),b[:n]


def _sample(b,shape,n,o):
    layers,x=_unpack(b,shape,n)
    x=tuple(map(_mid,x))
    for i,(W,bs) in enumerate(layers):
        x=tuple(_sum((_mid(v)*t for v,t in zip(row,x)),_mid(a)) for row,a in zip(W,bs))
        if i<len(layers)-1:x=tuple(max(F(0),v) for v in x)
    return tuple(_sum(a*v for a,v in zip(c,x)) for c in o)


def _children(b,axis):
    _nat(axis,0,len(b)-1);l,u=b[axis]
    if l==u:raise ValueError('cannot split point coordinate')
    m=_mid((l,u))
    return tuple(b[:axis]+(v,)+b[axis+1:] for v in ((l,m),(m,u)))


def _intersect(a,b):
    r=tuple((max(l,c),min(u,d)) for (l,u),(c,d) in zip(a,b))
    if any(l>u for l,u in r):raise ArithmeticError('inconsistent node bounds')
    return r


def _summary(leaves, samples, o, tol):
    bounds=tuple((min(v[j][0] for v in leaves.values()),max(v[j][1] for v in leaves.values())) for j in range(len(o)))
    attained=tuple((min(v[j] for v in samples.values()),max(v[j] for v in samples.values())) for j in range(len(o)))
    if any(not l<=a<=c<=u for (l,u),(a,c) in zip(bounds,attained)):raise ArithmeticError('inconsistent witness')
    status='TOLERANCE' if max(max(a-l,u-c) for (l,u),(a,c) in zip(bounds,attained))<=tol else 'LIMIT'
    return bounds,attained,status


def certify_parameter_partition_dev(layers,box,objectives=None,*,max_leaves=8,tolerance=0,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    """Joint input/independent parameter splitting. LIMIT is a valid enclosure.
    Resource or precision exhaustion raises; no incomplete proof is returned.
    Coordinate order: input, then per layer row-major weights followed by biases.
    """
    tol=_q(tolerance)
    if tol<0:raise ValueError('negative tolerance')
    root,shape,n,o,opts=_domain(layers,box,objectives,max_leaves,max_workspace_bytes,max_work,max_proof_terms)
    proofs={};samples={};leaves={};boxes={1:root};splits=[]
    def add(p,b,parent=None):
        L,X=_unpack(b,shape,n);proof=certify_uncertain_relu_dev(L,X,o,**opts)
        proofs[p]=proof;samples[p]=_sample(b,shape,n,o)
        leaves[p]=proof.bounds if parent is None else _intersect(parent,proof.bounds)
    add(1,root);widths=tuple(u-l for l,u in root)
    while True:
        bounds,attained,status=_summary(leaves,samples,o,tol)
        if status=='TOLERANCE' or len(leaves)>=max_leaves:break
        candidates=[]
        for p,b in boxes.items():
            if p.bit_length()>32:continue
            axes=[((u-l)/widths[j],-j) for j,(l,u) in enumerate(b) if u>l]
            gap=max(max(a-l,u-c) for (l,u),(a,c) in zip(leaves[p],attained))
            if axes and gap>tol:candidates.append((gap,-p,max(axes)[1]))
        if not candidates:break
        _,p,j=max(candidates);p=-p;j=-j
        b=boxes.pop(p);parent=leaves.pop(p);splits.append((p,j))
        for child,cb in zip((2*p,2*p+1),_children(b,j)):
            boxes[child]=cb;add(child,cb,parent)
    return ParameterPartitionDEVResult(tuple(splits),tuple(sorted(proofs.items())),bounds,attained,tol,status)


def verify_parameter_partition_dev(layers,box,result,objectives=None,*,max_leaves=8,tolerance=0,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    """Reconstruct coverage and check each ancestor proof without search."""
    if type(result) is not ParameterPartitionDEVResult:return False
    try:
        tol=_q(tolerance)
        if tol<0 or type(result.splits) is not tuple or len(result.splits)>=max_leaves:return False
        root,shape,n,o,opts=_domain(layers,box,objectives,max_leaves,max_workspace_bytes,max_work,max_proof_terms)
        if type(result.proofs) is not tuple or len(result.proofs)!=2*len(result.splits)+1:return False
        proofs=dict(result.proofs)
        if len(proofs)!=len(result.proofs) or any(type(k) is not int for k in proofs):return False
        samples={};leaves={};boxes={1:root}
        def check(p,b,parent=None):
            proof=proofs[p];L,X=_unpack(b,shape,n)
            if type(proof) is not UncertainReLUDEVResult or not verify_uncertain_relu_dev(L,X,proof,o,**opts):raise ValueError('invalid node proof')
            leaves[p]=proof.bounds if parent is None else _intersect(parent,proof.bounds)
            samples[p]=_sample(b,shape,n,o)
        check(1,root)
        for p,j in result.splits:
            if type(p) is not int or p not in boxes or p.bit_length()>32:return False
            b=boxes.pop(p);parent=leaves.pop(p)
            for child,cb in zip((2*p,2*p+1),_children(b,j)):
                boxes[child]=cb;check(child,cb,parent)
        if set(samples)!=set(proofs):return False
        bounds,attained,status=_summary(leaves,samples,o,tol)
        return result==ParameterPartitionDEVResult(result.splits,tuple(sorted(proofs.items())),bounds,attained,tol,status)
    except (TypeError,ValueError,MemoryError,ArithmeticError,OverflowError,IndexError,KeyError,AttributeError):return False
