"""Exact polynomial extrema on compact semialgebraic boxes, g_i >= 0.
Infeasibility requires strict Bernstein exclusion of every leaf. No feasible
sample is not an infeasibility proof. Independent direct-transform checker.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from .combinatorial_dev import _nat, _guard, _CAP
from .stage73_polynomial_box_dev import (_r, _checked, _input, _controls,
    _split, _boxes, _eval, _range, _axis)

@dataclass(frozen=True, slots=True)
class ConstrainedPolynomialBoxDEVResult:
    bounds: tuple | None
    attained: tuple | None
    witnesses: tuple
    splits: tuple
    excluded: tuple
    status: str
    tolerance: F


def _prepare(terms, constraints, box, k, tol, work, cap):
    m = _nat(len(constraints), 0, 16)
    k = _nat(k, 1, 512)
    work = _nat(work, 1)
    _guard(cap, 65536 * (m+1))
    # Per-polynomial disjoint logical reservations, including partition overhead.
    models = tuple(_input(t, box, k, tol, work//(m+1), cap//(m+1))
                   for t in (terms, *constraints))
    return tuple((r,d,s) for r,_,d,s,_,_ in models), models[0][1], k, models[0][-1]


def _classify(controls):
    ranges = tuple(_range(a) for a in controls)
    bad = next((i for i,(_,u) in enumerate(ranges[1:]) if u < 0), None)
    return ranges, bad


def _feasible(models, x):
    return all(_eval(r,x) >= 0 for r,_,_ in models[1:])


def _point(x,box):
    x=tuple(_r(v,4096) for v in x)
    if len(x)!=len(box) or any(not l<=v<=u for v,(l,u) in zip(x,box)):
        raise ValueError('witness outside box')
    return x


def _select_axis(controls, models, box, ranges):
    # Prioritize unresolved constraint geometry when no objective variation exists;
    # compare normalized coefficient differences across all unresolved polynomials.
    candidates=[]
    for i,(a,(_,_,shape),(l,u)) in enumerate(zip(controls,models,ranges)):
        if i and l>=0:continue
        j=_axis(a,box,shape)
        if j is not None:
            score=max((abs(a[ix]-a[ix[:j]+(ix[j]+1,)+ix[j+1:]]) for ix in a if ix[j]+1<shape[j]),default=F(0))*(shape[j]-1)
            candidates.append((score/max(F(1),u-l),-i,-j))
    # Constant-degree coordinates do not require subdivision.
    return -max(candidates)[2] if candidates else None


def _result(active, excluded, splits, best, tol):
    if not active:
        if best is not None:raise ArithmeticError('feasible witness in excluded partition')
        return ConstrainedPolynomialBoxDEVResult(None,None,(),tuple(splits),tuple(sorted(excluded.items())),'INFEASIBLE',tol)
    L=min(r[0][0] for _,_,_,r in active.values()); U=max(r[0][1] for _,_,_,r in active.values())
    if best is None:
        return ConstrainedPolynomialBoxDEVResult((L,U),None,(),tuple(splits),tuple(sorted(excluded.items())),'UNKNOWN_FEASIBILITY',tol)
    lo,hi=best
    if not L<=lo[0]<=hi[0]<=U:raise ArithmeticError('witness outside certified bounds')
    status='TOLERANCE' if max(lo[0]-L,U-hi[0])<=tol else 'LIMIT'
    return ConstrainedPolynomialBoxDEVResult((L,U),(lo[0],hi[0]),(lo[1],hi[1]),tuple(splits),tuple(sorted(excluded.items())),status,tol)


def certify_constrained_polynomial_box_dev(terms,constraints,box,*,max_leaves=32,tolerance=F(1,10**6),feasible_points=(),max_work=100_000_000,max_workspace_bytes=_CAP):
    """All constraints are nonnegative. Encode equality with g and -g.
    Optional feasible points are checked exactly, never trusted. The leaf cap
    counts excluded leaves too; limits retain sound bounds on any feasible set.
    """
    np=_nat(len(feasible_points),0,256)
    extra=np*(2*len(box)*sum(len(t) for t in (terms,*constraints))+256)
    models,box,k,tol=_prepare(terms,constraints,box,max_leaves,tolerance,max_work-extra,max_workspace_bytes)
    active={};excluded={};splits=[];best=None
    def sample(x):
        nonlocal best
        if _feasible(models,x):
            pair=(_eval(models[0][0],x),x)
            best=(pair,pair) if best is None else (min(best[0],pair),max(best[1],pair))
    for x in feasible_points:
        x=_point(x,box)
        if not _feasible(models,x):raise ValueError('supplied point is infeasible')
        sample(x)
    def add(node,b,cs,depth):
        r,bad=_classify(cs)
        if bad is not None:excluded[node]=bad;return
        active[node]=(b,cs,depth,r)
        for bits in product((0,1),repeat=len(b)):
            sample(tuple(p[i] for p,i in zip(b,bits)))
        sample(tuple(_checked((l+u)/2) for l,u in b))
    add(0,box,tuple(_controls(r,box,d,s) for r,d,s in models),0)
    while True:
        result=_result(active,excluded,splits,best,tol)
        if result.status in ('INFEASIBLE','TOLERANCE') or len(splits)+1>=k:return result
        eligible=[]
        for node,(b,cs,depth,r) in active.items():
            if depth>=32:continue
            j=_select_axis(cs,models,b,r)
            if j is None:continue
            gap=max(best[0][0]-r[0][0],r[0][1]-best[1][0]) if best else r[0][1]-r[0][0]
            if best is not None and gap<=tol:continue
            # Breadth priority when feasibility is unknown avoids starvation.
            eligible.append(((-depth,gap,-node) if best is None else (gap,-depth,-node),node,j))
        if not eligible:return result
        _,node,j=max(eligible);b,cs,depth,_=active.pop(node)
        bs=_boxes(b,j);children=tuple(_split(a,s,j) for a,(_,_,s) in zip(cs,models))
        first=2*len(splits)+1;splits.append((node,j))
        for i in (0,1):add(first+i,bs[i],tuple(c[i] for c in children),depth+1)


def verify_constrained_polynomial_box_dev(terms,constraints,box,result,*,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Independent leaf transforms and exact feasible witness evaluation."""
    if type(result) is not ConstrainedPolynomialBoxDEVResult:return False
    try:
        if type(result.splits) is not tuple or len(result.splits)>511:return False
        models,box,_,tol=_prepare(terms,constraints,box,len(result.splits)+1,result.tolerance,max_work,max_workspace_bytes)
        leaves={0:(box,0)}
        for i,(node,j) in enumerate(result.splits):
            node=_nat(node,0,2*i);j=_nat(j,0,len(box)-1);b,depth=leaves.pop(node)
            if depth>=32 or b[j][0]==b[j][1] or not any(d[j] for _,d,_ in models):return False
            l,u=_boxes(b,j);leaves[2*i+1]=(l,depth+1);leaves[2*i+2]=(u,depth+1)
        active={};excluded={}
        for node,(b,depth) in leaves.items():
            ranges,bad=_classify(tuple(_controls(r,b,d,s) for r,d,s in models))
            if bad is None:active[node]=(b,None,depth,ranges)
            else:excluded[node]=bad
        best=None
        if result.attained is None:
            if result.witnesses!=():return False
        else:
            lo,hi=tuple(_r(v,4096) for v in result.attained);x,y=result.witnesses
            x=_point(x,box);y=_point(y,box)
            if not all(_feasible(models,w) and _eval(models[0][0],w)==v for w,v in ((x,lo),(y,hi))):return False
            best=((lo,x),(hi,y))
        # Reject noncanonical booleans/floats in claimed numeric results.
        if result.bounds is not None:tuple(_r(v,4096) for v in result.bounds)
        if type(result.excluded) is not tuple:return False
        for node,j in result.excluded:_nat(node,0,2*len(result.splits));_nat(j,0,len(models)-2)
        expected=_result(active,excluded,result.splits,best,tol)
        return result==expected
    except (TypeError,ValueError,KeyError,IndexError,ArithmeticError,MemoryError):return False
