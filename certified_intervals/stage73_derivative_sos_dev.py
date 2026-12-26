"""Exact monotone face reduction and supplied weighted-square identities.
CPU DEV. No numerical SOS search. Bounds on nonempty closed rational boxes.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from .combinatorial_dev import _nat, _guard, _CAP
from .stage73_polynomial_box_dev import (_r, _checked, _input, _controls,
    _split, _boxes, _eval, _axis, _range)


def _derivative(rows, j):
    return {e[:j]+(e[j]-1,)+e[j+1:]:_checked(c*e[j])
            for e,c in rows.items() if e[j]}


def _face(rows, box, deg, shape, sense, controls=None):
    """Generator uses adjacent controls; checker uses direct derivative transform.
    Both choose the first provably monotone free coordinate. A zero derivative
    permits either face. Fixed coordinates keep their tensor degree.
    """
    direct = controls is None
    a = _controls(rows,box,deg,shape) if direct else controls
    count=0
    while True:
        selected=None
        for j,n in enumerate(deg):
            if box[j][0]==box[j][1]:continue
            if n==0:lo=hi=0
            elif direct:
                dd=deg[:j]+(n-1,)+deg[j+1:]
                ds=shape[:j]+(n,)+shape[j+1:]
                lo,hi=_range(_controls(_derivative(rows,j),box,dd,ds))
            else:
                lo,hi=_range({ix:_checked(a[ix[:j]+(ix[j]+1,)+ix[j+1:]]-v)
                        for ix,v in a.items() if ix[j]<n})
            if lo>=0:side=sense # sense=0 min, 1 max
            elif hi<=0:side=1-sense
            else:continue
            selected=(j,side);break
        if selected is None:return box,a,count
        j,side=selected;value=box[j][side]
        box=box[:j]+((value,value),)+box[j+1:]
        if direct:a=_controls(rows,box,deg,shape)
        else:a={ix:a[ix[:j]+(deg[j] if side else 0,)+ix[j+1:]] for ix in a}
        count+=1


def _poly(terms,d,degree=8):
    _nat(len(terms),0,4096);out={}
    for ex,c in terms:
        ex=tuple(_nat(e,0,degree) for e in ex)
        if len(ex)!=d:raise ValueError('polynomial dimension')
        out[ex]=_checked(out.get(ex,F(0))+_r(c))
    return {e:c for e,c in out.items() if c}


def _acc(out,ex,c):
    out[ex]=_checked(out.get(ex,F(0))+_checked(c))
    if not out[ex]:del out[ex]
    if len(out)>65536:raise ValueError('identity term limit')


def _mul(a,b,budget):
    budget[0]-=len(a)*len(b)
    if budget[0]<0:raise ValueError('SOS work limit')
    out={}
    for e,c in a.items():
        for f,v in b.items():_acc(out,tuple(x+y for x,y in zip(e,f)),c*v)
    return out


def verify_polynomial_sos_bound_dev(terms, dimension, bound, factors, *,
        sense='lower', constraints=(), max_work=1_000_000,max_workspace_bytes=_CAP):
    """Verify p-bound (lower) or bound-p (upper) = sum w*q^2*g.
    Factor (nonnegative rational w, polynomial q, None or constraint index).
    None means g=1. Other g must be nonnegative on the feasible set.
    This checks a supplied identity; it does not discover SOS decompositions.
    """
    try:
        d=_nat(dimension,1,6);_nat(len(factors),0,256);_nat(len(constraints),0,16)
        if sense not in ('lower','upper'):return False
        budget=[_nat(max_work,1)]
        # Conservative logical accounting, including intermediate expansion.
        counts=[]
        for _,q,j in factors:
            n=_nat(len(q),0,4096)
            m=1 if j is None else _nat(len(constraints[_nat(j,0,len(constraints)-1)]),0,4096)
            counts.append((min(65536,n*n),min(65536,n*n*m)))
        slots=len(terms)+sum(len(t) for t in constraints)+sum(len(q) for _,q,_ in factors)
        slots+=min(65536,sum(v for _,v in counts))+max((u+v for u,v in counts),default=0)+2
        _guard(max_workspace_bytes,65536+4096*slots)
        p=_poly(terms,d);g=tuple(_poly(t,d) for t in constraints);b=_r(bound)
        target={e:(c if sense=='lower' else -c) for e,c in p.items()}
        _acc(target,(0,)*d,-b if sense=='lower' else b)
        out={}
        for w,q,j in factors:
            w=_r(w)
            if w<0:return False
            if j is not None:j=_nat(j,0,len(g)-1)
            q=_poly(q,d)
            if not w:continue
            sq=_mul(q,q,budget)
            if j is not None:sq=_mul(sq,g[j],budget)
            budget[0]-=len(sq)
            if budget[0]<0:return False
            for e,c in sq.items():_acc(out,e,w*c)
        return target==out
    except (TypeError,ValueError,IndexError,KeyError,ArithmeticError,MemoryError):return False


def _prepare(terms,box,k,tol,work,cap,lower_sos,upper_sos):
    d=_nat(len(box),1,6)
    # Both sides, and direct derivative re-transforms on up to d faces.
    reserve=2*(d+1)*(d+2)+2
    work=_nat(work,1)
    rows,box,deg,shape,k,tol=_input(terms,box,k,tol,work//reserve,cap//2)
    bounds=[]
    for sense,proof in (('lower',lower_sos),('upper',upper_sos)):
        if proof is None:bounds.append(None);continue
        b,factors=proof
        if not verify_polynomial_sos_bound_dev(terms,d,b,factors,sense=sense,
                 max_work=min(work//reserve,1_000_000),max_workspace_bytes=cap):
            raise ValueError('invalid SOS bound identity')
        bounds.append(_r(b))
    return rows,box,deg,shape,k,tol,tuple(bounds)


def _bound(a,sense,parent,sos):
    v=(min if sense==0 else max)(a.values())
    clamp=max if sense==0 else min
    for b in (parent,sos):
        if b is not None:v=clamp(v,b)
    return v


def _points(box):
    yield from product(*(tuple(dict.fromkeys(p)) for p in box))
    yield tuple(_checked((l+u)/2) for l,u in box)


def _point(x,box):
    x=tuple(_r(t,4096) for t in x)
    if len(x)!=len(box) or any(not l<=t<=u for t,(l,u) in zip(x,box)):
        raise ValueError('point outside box')
    return x


@dataclass(frozen=True,slots=True)
class DerivativePolynomialBoxDEVResult:
    bounds: tuple
    attained: tuple
    witnesses: tuple
    splits: tuple
    face_reductions: tuple
    status: str
    tolerance: F


def certify_derivative_polynomial_box_dev(terms,box,*,max_leaves=32,tolerance=F(1,10**6),
        feasible_points=(),lower_sos=None,upper_sos=None,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Separate extremum trees; max_leaves applies per tree. SOS inputs optional."""
    _nat(len(feasible_points),0,256)
    extra=len(feasible_points)*(2*len(box)*len(terms)+256)
    rows,box,deg,shape,k,tol,sos=_prepare(terms,box,max_leaves,tolerance,max_work-extra,max_workspace_bytes,lower_sos,upper_sos)
    supplied=tuple(_point(x,box) for x in feasible_points)
    seed=tuple((_eval(rows,x),x) for x in (*tuple(_points(box)),*supplied))
    root=_controls(rows,box,deg,shape)
    bounds=[];attained=[];witnesses=[];all_splits=[];faces=[]
    for sense in (0,1):
        extreme=min if sense==0 else max
        sign=1 if sense==0 else -1
        best=extreme(seed);active={};splits=[];count=0
        def add(node,b,a,depth,parent):
            nonlocal best,count
            b,a,n=_face(rows,b,deg,shape,sense,a);count+=n
            v=_bound(a,sense,parent,sos[sense])
            best=extreme(best,*((_eval(rows,x),x) for x in _points(b)))
            active[node]=(b,a,depth,v,_axis(a,b,shape))
        add(0,box,root,0,None)
        while True:
            outer=extreme(v for _,_,_,v,_ in active.values())
            gap=sign*(best[0]-outer)
            if gap<0:raise ArithmeticError('inconsistent extremum witness')
            if gap<=tol or len(active)>=k:break
            choices=[(sign*(best[0]-v),-node,j) for node,(_,_,depth,v,j) in active.items()
                     if depth<32 and j is not None and sign*(best[0]-v)>tol]
            if not choices:break
            _,neg,j=max(choices);node=-neg;b,a,depth,v,_=active.pop(node)
            bs=_boxes(b,j);cs=_split(a,shape,j);first=2*len(splits)+1;splits.append((node,j))
            for i in (0,1):add(first+i,bs[i],cs[i],depth+1,v)
        bounds.append(outer);attained.append(best[0]);witnesses.append(best[1]);all_splits.append(tuple(splits));faces.append(count)
    L,U=bounds;lo,hi=attained
    if not L<=lo<=hi<=U:raise ArithmeticError('inconsistent extrema')
    return DerivativePolynomialBoxDEVResult(tuple(bounds),tuple(attained),tuple(witnesses),tuple(all_splits),tuple(faces),'TOLERANCE' if max(lo-L,U-hi)<=tol else 'LIMIT',tol)


def verify_derivative_polynomial_box_dev(terms,box,result,*,lower_sos=None,upper_sos=None,
                  max_work=100_000_000,max_workspace_bytes=_CAP):
    """Direct derivative and face transforms; no search/split control replay."""
    if type(result) is not DerivativePolynomialBoxDEVResult:return False
    try:
        if type(result.splits) is not tuple or len(result.splits)!=2 or any(type(s) is not tuple or len(s)>511 for s in result.splits):return False
        rows,box,deg,shape,_,tol,sos=_prepare(terms,box,max(map(len,result.splits))+1,result.tolerance,max_work,max_workspace_bytes,lower_sos,upper_sos)
        bounds=[];faces=[]
        for sense,splits in enumerate(result.splits):
            active={};count=0
            def add(node,b,depth,parent):
                nonlocal count
                b,a,n=_face(rows,b,deg,shape,sense);count+=n
                active[node]=(b,depth,_bound(a,sense,parent,sos[sense]))
            add(0,box,0,None)
            for i,(node,j) in enumerate(splits):
                node=_nat(node,0,2*i);j=_nat(j,0,len(box)-1);b,depth,v=active.pop(node)
                if depth>=32 or b[j][0]==b[j][1] or not deg[j]:return False
                for t,bb in enumerate(_boxes(b,j)):add(2*i+1+t,bb,depth+1,v)
            bounds.append((min if sense==0 else max)(v for _,_,v in active.values()));faces.append(count)
        L,U=bounds;lo,hi=tuple(_r(v,4096) for v in result.attained);x,y=result.witnesses
        if any(_eval(rows,_point(w,box))!=v for w,v in ((x,lo),(y,hi))):return False
        if tuple(_r(v,4096) for v in result.bounds)!=(L,U) or not L<=lo<=hi<=U:return False
        if tuple(_nat(v,0) for v in result.face_reductions)!=tuple(faces):return False
        return result.status==('TOLERANCE' if max(lo-L,U-hi)<=tol else 'LIMIT')
    except (TypeError,ValueError,IndexError,KeyError,ArithmeticError,MemoryError):return False
