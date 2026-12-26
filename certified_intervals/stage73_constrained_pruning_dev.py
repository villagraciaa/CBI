"""Constrained face transport and sufficient convex-Lagrangian KKT checks.
Exact CPU DEV; no assumption that KKT stationarity alone implies optimality.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import prod
from .combinatorial_dev import _nat, _guard, _CAP
from .stage73_polynomial_box_dev import (_r, _checked, _input, _controls,
    _split, _boxes, _eval, _range, _sum)
from .stage73_constrained_box_dev import (_prepare as _base_prepare, _classify,
    _feasible, _point, _select_axis)
from .stage73_derivative_sos_dev import _derivative, _points
from .stage73_trust_region_dev import _ldl


@dataclass(frozen=True, slots=True)
class ConstrainedFaceDEVResult:
    bounds: tuple | None
    attained: tuple | None
    witnesses: tuple
    events: tuple
    excluded: tuple
    status: str
    tolerance: F


def _prepare(terms, constraints, box, k, tol, work, cap, points=0):
    d = _nat(len(box), 1, 6)
    _guard(cap, 131072*(_nat(len(constraints),0,16)+1))
    # Direct checking can transform every derivative after each face reduction.
    # Both trees are included in logical admission; not an RSS/time guarantee.
    work = _nat(work, 1) - points*(2*d*sum(map(len,(terms,*constraints)))+256)
    return _base_prepare(terms, constraints, box, k, tol,
                         work//(2*(d+1)*(d+2)), cap//2)


def _sign(model,b,j,side,a=None):
    """Is the polynomial nondecreasing along motion to the selected face?"""
    rows,deg,shape=model
    n=deg[j]
    if not n:return True
    if a is None: # checker: derivative in physical coordinates, not differences
        dd=deg[:j]+(n-1,)+deg[j+1:]
        ds=shape[:j]+(n,)+shape[j+1:]
        lo,hi=_range(_controls(_derivative(rows,j),b,dd,ds))
    else:
        lo,hi=_range({ix:_checked(a[ix[:j]+(ix[j]+1,)+ix[j+1:]]-v)
                     for ix,v in a.items() if ix[j]<n})
    return lo>=0 if side else hi<=0


def _safe(models,b,j,side,sense,ranges,cs=None):
    # Maximize sign*p; for minimization p must be nonincreasing, hence
    # reverse the direction of the objective sign test (same derivative).
    a=lambda i: None if cs is None else cs[i]
    if not _sign(models[0],b,j,side if sense else 1-side,a(0)):return False
    return all(lo>=0 or _sign(model,b,j,side,a(i))
               for i,(model,(lo,_)) in enumerate(zip(models,ranges)) if i)


def _face(b,j,side):
    v=b[j][side];return b[:j]+((v,v),)+b[j+1:]


def _restrict(a,deg,j,side):
    return {ix:a[ix[:j]+(deg[j] if side else 0,)+ix[j+1:]] for ix in a}


def _result(outers,best,events,excluded,tol):
    if any(v is None for v in outers):
        if best is not None:raise ArithmeticError('witness contradicts exclusion')
        return ConstrainedFaceDEVResult(None,None,(),tuple(events),tuple(excluded),'INFEASIBLE',tol)
    L,U=outers
    if L>U:raise ArithmeticError('inconsistent bounds')
    if best is None:return ConstrainedFaceDEVResult((L,U),None,(),tuple(events),tuple(excluded),'UNKNOWN_FEASIBILITY',tol)
    (lo,x),(hi,y)=best
    if not L<=lo<=hi<=U:raise ArithmeticError('witness outside bounds')
    return ConstrainedFaceDEVResult((L,U),(lo,hi),(x,y),tuple(events),tuple(excluded),
                                    'TOLERANCE' if max(lo-L,U-hi)<=tol else 'LIMIT',tol)


def certify_constrained_face_dev(terms,constraints,box,*,max_leaves=32,tolerance=F(1,10**6),
                                feasible_points=(),max_work=1_000_000_000,max_workspace_bytes=_CAP):
    """Two separate extremum trees. Face transport preserves feasibility and
    improves the objective along the entire coordinate segment. 0/1=face,
    2=midpoint split. Excluded leaves count toward each tree's split budget.
    """
    models,box,k,tol=_prepare(terms,constraints,box,max_leaves,tolerance,max_work,max_workspace_bytes,
                              _nat(len(feasible_points),0,256))
    best=None
    def sample(x):
        nonlocal best
        if _feasible(models,x):
            pair=(_eval(models[0][0],x),x)
            best=(pair,pair) if best is None else (min(best[0],pair),max(best[1],pair))
    for x in feasible_points:
        x=_point(x,box)
        if not _feasible(models,x):raise ValueError('infeasible supplied point')
        sample(x)
    for x in _points(box):sample(x)
    root=tuple(_controls(r,box,d,s) for r,d,s in models)
    outers=[];all_events=[];all_excluded=[]
    for sense in (0,1):
        extreme=max if sense else min
        active={};excluded={};events=[];next_id=1;splits=0
        def add(node,b,cs,depth):
            # Every face retains the node identity; splits allocate fresh children.
            while True:
                ranges,bad=_classify(cs)
                if bad is not None:excluded[node]=bad;return
                selected=next(((j,side) for j,p in enumerate(b) if p[0]<p[1]
                               for side in (0,1) if _safe(models,b,j,side,sense,ranges,cs)),None)
                if selected is None:break
                j,side=selected;events.append((node,j,side));b=_face(b,j,side)
                cs=tuple(_restrict(a,d,j,side) for a,(_,d,_) in zip(cs,models))
            for x in _points(b):sample(x)
            active[node]=(b,cs,depth,ranges)
        add(0,box,root,0)
        while active and splits+1<k:
            choices=[]
            for node,(b,cs,depth,ranges) in active.items():
                if depth>=32:continue
                j=_select_axis(cs,models,b,ranges)
                if j is None:continue
                v=ranges[0][sense]
                gap=(v-best[1][0] if sense else best[0][0]-v) if best else ranges[0][1]-ranges[0][0]
                if best is not None and gap<=tol:continue
                key=(-depth,gap,-node) if best is None else (gap,-depth,-node)
                choices.append((key,node,j))
            if not choices:break
            _,node,j=max(choices);b,cs,depth,_=active.pop(node)
            bs=_boxes(b,j);children=tuple(_split(a,s,j) for a,(_,_,s) in zip(cs,models))
            events.append((node,j,2));splits+=1
            first=next_id;next_id+=2
            for i in (0,1):add(first+i,bs[i],tuple(c[i] for c in children),depth+1)
        outers.append(extreme(r[0][sense] for _,_,_,r in active.values()) if active else None)
        all_events.append(tuple(events));all_excluded.append(tuple(sorted(excluded.items())))
    return _result(outers,best,all_events,all_excluded,tol)


def verify_constrained_face_dev(terms,constraints,box,result,*,max_work=1_000_000_000,max_workspace_bytes=_CAP):
    """Check explicit face/split events via direct polynomial/derivative transforms.
    No axis-selection, face-search or subdivision control replay.
    """
    if type(result) is not ConstrainedFaceDEVResult:return False
    try:
        if type(result.events) is not tuple or len(result.events)!=2:return False
        if any(type(es) is not tuple or len(es)>1023*6+511 for es in result.events):return False
        k=max(sum(e[2]==2 for e in es) for es in result.events)+1
        models,box,_,tol=_prepare(terms,constraints,box,k,result.tolerance,max_work,max_workspace_bytes)
        outers=[];all_excluded=[]
        for sense,events in enumerate(result.events):
            active={};excluded={};next_id=1
            def add(node,b,depth):
                ranges,bad=_classify(tuple(_controls(r,b,d,s) for r,d,s in models))
                if bad is not None:excluded[node]=bad
                else:active[node]=(b,depth,ranges)
            add(0,box,0)
            for node,j,kind in events:
                node=_nat(node,0,next_id-1);j=_nat(j,0,len(box)-1);kind=_nat(kind,0,2)
                b,depth,ranges=active.pop(node)
                if b[j][0]==b[j][1]:return False
                if kind<2:
                    if not _safe(models,b,j,kind,sense,ranges):return False
                    add(node,_face(b,j,kind),depth)
                else:
                    if depth>=32 or not any(d[j] for _,d,_ in models):return False
                    for i,bb in enumerate(_boxes(b,j)):add(next_id+i,bb,depth+1)
                    next_id+=2
            extreme=max if sense else min
            outers.append(extreme(r[0][sense] for _,_,r in active.values()) if active else None)
            all_excluded.append(tuple(sorted(excluded.items())))
        best=None
        if result.attained is None:
            if result.witnesses!=():return False
        else:
            lo,hi=tuple(_r(v,4096) for v in result.attained);x,y=(_point(w,box) for w in result.witnesses)
            if not all(_feasible(models,w) and _eval(models[0][0],w)==v for w,v in ((x,lo),(y,hi))):return False
            best=((lo,x),(hi,y))
        if result.bounds is not None:tuple(_r(v,4096) for v in result.bounds)
        for es in result.excluded:
            for node,j in es:_nat(node,0,1022);_nat(j,0,len(models)-2)
        return result==_result(outers,best,result.events,all_excluded,tol)
    except (TypeError,ValueError,KeyError,IndexError,ArithmeticError,MemoryError):return False


def verify_constrained_convex_kkt_dev(terms,constraints,box,point,multipliers,*,sense='lower',
                                     max_work=100_000_000,max_workspace_bytes=_CAP):
    """Sufficient global extremum certificate. Prove convexity of the signed
    Lagrangian on the box using a common Bernstein tensor of Hessian matrices,
    each PSD by exact LDL. Check feasible point, complementarity and box signs.
    False is inconclusive, not a proof of nonoptimality. No multiplier search.
    """
    try:
        if sense not in ('lower','upper'):return False
        d=_nat(len(box),1,6);m=_nat(len(constraints),0,16)
        if len(multipliers)!=m:return False
        lam=tuple(_r(v) for v in multipliers)
        if any(v<0 for v in lam):return False
        models,box,_,_=_base_prepare(terms,constraints,box,1,0,max_work//2,max_workspace_bytes//2)
        x=_point(point,box)
        gv=tuple(_eval(r,x) for r,_,_ in models[1:])
        if any(v<0 or v*a!=0 for v,a in zip(gv,lam)):return False
        # L = sign*p - sum lambda*g, convexity only on free coordinates.
        rows={e:_checked(c if sense=='lower' else -c) for e,c in models[0][0].items()}
        for a,(r,_,_) in zip(lam,models[1:]):
            for e,c in r.items():rows[e]=_checked(rows.get(e,F(0))-_checked(a*c))
        rows={e:c for e,c in rows.items() if c}
        free=tuple(i for i,(l,u) in enumerate(box) if l<u)
        for j in free:
            v=_eval(_derivative(rows,j),x);l,u=box[j]
            if (x[j]>l and v>0) or (x[j]<u and v<0):return False
        if not free:return True
        # Degree-elevate all Hessian entries to a common tensor. Keeping the
        # original degrees is conservative but avoids mixed-index errors.
        deg=tuple(max((e[j] for e in rows),default=0) for j in range(d));shape=tuple(v+1 for v in deg)
        n=prod(shape);f=len(free)
        if n>4096:return False
        work=_nat(max_work,1)
        cost=f*f*(n*(sum(shape)+sum(v*v+v for v in shape)+d+4)+len(rows)*d*2)+n*16*f**3
        if cost>work//2:return False
        _guard(max_workspace_bytes//2,65536+4096*(f*f*n+len(rows)*(f+2)+8*n+4*f*f))
        hs={(i,j):_controls(_derivative(_derivative(rows,i),j),box,deg,shape)
            for i in free for j in free if i<=j}
        for ix in next(iter(hs.values())):
            mat=tuple(tuple(hs[min(i,j),max(i,j)][ix] for j in free) for i in free)
            if _ldl(mat) is None:return False
        return True
    except (TypeError,ValueError,IndexError,KeyError,ArithmeticError,MemoryError):return False
