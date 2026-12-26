"""Exact rational box bounds for affine/ReLU feedforward inference (CPU DEV).
All hidden layers use ReLU; the final layer is affine. Objectives are linear
forms in final logits. No claim about IEEE floating-point execution is made.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from .combinatorial_dev import _CAP, _guard, _nat

@dataclass(frozen=True, slots=True)
class ReLUNetworkDEVResult:
    interval_bounds: tuple
    affine_bounds: tuple
    bounds: tuple
    # Positive lower bound for e_i-e_j certifies strict ranking i above j.
    objectives: tuple


def _q(x):
    if isinstance(x,bool) or not isinstance(x,(int,F)):
        raise TypeError('exact rational network data required')
    x=F(x)
    if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>256:
        raise ValueError('input precision cap')
    return x


def _checked(x):
    if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>4096:
        raise ValueError('intermediate precision cap')
    return x


def _sum(terms, start=F(0)):
    for t in terms:
        start=_checked(start+_checked(t))
    return start


def _prepare(layers,box,objectives,cap,work):
    n=_nat(len(box),1,256);depth=_nat(len(layers),1,32)
    sizes=[n];weights=0
    for W,b in layers:
        m=_nat(len(W),1,256)
        if len(b)!=m or any(len(row)!=sizes[-1] for row in W):
            raise ValueError('incompatible affine layer dimensions')
        weights+=m*sizes[-1];sizes.append(m)
    m=sizes[-1];no=m if objectives is None else _nat(len(objectives),1,256)
    if objectives is not None and any(len(c)!=m for c in objectives):
        raise ValueError('incompatible objective dimensions')
    # Conservative logical counts: scalar slots and elementary rational operations.
    _guard(cap,65536+4096*(weights+8*sum(sizes)+4*no*m+4*n*max(sizes)))
    if (8+4*no+2*n)*weights+16*no*sum(sizes)>_nat(work,1):
        raise ValueError('network work admission exceeded')
    box=tuple((_q(l),_q(u)) for l,u in box)
    if len(box)!=n or any(l>u for l,u in box):raise ValueError('invalid input box')
    layers=tuple((tuple(tuple(_q(x) for x in row) for row in W),tuple(map(_q,b))) for W,b in layers)
    obj=(tuple(tuple(F(i==j) for j in range(m)) for i in range(m)) if objectives is None
         else tuple(tuple(map(_q,c)) for c in objectives))
    return layers,box,obj


def _linear_bounds(row,b,box):
    lo=hi=b
    for w,(l,u) in zip(row,box):
        if not w:continue
        if w<0:l,u=u,l
        lo=_checked(lo+_checked(w*l));hi=_checked(hi+_checked(w*u))
    return lo,hi


def _upper(layers,box,pre,c):
    """Backward upper affine bound, using the sign of each current coefficient."""
    k=F(0);c=tuple(c)
    for i in range(len(layers)-1,-1,-1):
        W,b=layers[i]
        if i!=len(layers)-1:
            a=[]
            for v,(l,u) in zip(c,pre[i]):
                if u<=0 or not v:a.append(F(0))
                elif l>=0:a.append(v)
                elif v>0:
                    # upper secant: ReLU(z) <= u/(u-l)*(z-l)
                    v=_checked(v*_checked(u/(u-l)));k=_checked(k-_checked(v*l));a.append(v)
                else:
                    # valid lower line 0 or z. Choose z for dominant positive side.
                    a.append(v if u>=-l else F(0))
            c=tuple(a)
        k=_sum((v*t for v,t in zip(c,b) if v),k)
        out=[F(0)]*len(W[0])
        for v,row in zip(c,W):
            if v:
                for j,w in enumerate(row):
                    if w:out[j]=_checked(out[j]+_checked(v*w))
        c=tuple(out)
    return _linear_bounds(c,k,box)[1]


def certify_relu_network_dev(layers,box,objectives=None,*,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Exact enclosures for each supplied linear output objective (default logits).
    Finite rational parameters/box only. Intersection of IBP and backward affine
    relaxation. Strictly positive margin lower bound proves argmax dominance.
    Logical memory/work limits are not measured RSS/time; fail closed on cap.
    """
    layers,box,obj=_prepare(layers,box,objectives,max_workspace_bytes,max_work)
    # Keep a pure IBP baseline separately; tightened preactivation ranges are
    # obtained by propagating exact affine expressions along stable paths.
    baseline=box
    for i,(W,b) in enumerate(layers):
        p=tuple(_linear_bounds(row,t,baseline) for row,t in zip(W,b))
        baseline=tuple((max(F(0),l),max(F(0),u)) for l,u in p) if i+1<len(layers) else p
    ibp=tuple(_linear_bounds(c,F(0),baseline) for c in obj)
    n=len(box);zero=(F(0),)*n
    forms=tuple((tuple(F(j==k) for j in range(n)),F(0)) for k in range(n))
    pre=[];current=box
    for i,(W,b) in enumerate(layers):
        p=[];next_forms=[];hidden=i+1<len(layers)
        for row,t in zip(W,b):
            l,u=_linear_bounds(row,t,current)
            deps=[(w,f) for w,f in zip(row,forms) if w]
            f=None
            if all(f is not None for w,f in deps):
                a=tuple(_sum(w*f[0][j] for w,f in deps if f[0][j]) for j in range(n))
                k=_sum((w*f[1] for w,f in deps if f[1]),t)
                f=(a,k);l,u=_linear_bounds(a,k,box)
            p.append((l,u))
            if hidden:
                if u<=0:f=(zero,F(0))
                elif l<0:f=None
            next_forms.append(f)
        pre.append(tuple(p));forms=tuple(next_forms)
        current=tuple((max(F(0),l),max(F(0),u)) for l,u in p) if hidden else tuple(p)
    affine=tuple((-_upper(layers,box,pre,tuple(-v for v in c)),_upper(layers,box,pre,c)) for c in obj)
    bounds=tuple((max(l,a),min(u,b)) for (l,u),(a,b) in zip(ibp,affine))
    if any(l>u for l,u in bounds):raise ArithmeticError('inconsistent relaxation')
    return ReLUNetworkDEVResult(ibp,affine,bounds,obj)


def verify_relu_network_dev(layers,box,result,objectives=None,**limits):
    """Deterministic exact replay; not an independent implementation."""
    if type(result) is not ReLUNetworkDEVResult:return False
    try:return result==certify_relu_network_dev(layers,box,objectives,**limits)
    except (TypeError,ValueError,MemoryError,ArithmeticError,OverflowError):return False
