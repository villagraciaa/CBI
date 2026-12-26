"""Exact weighted polynomial least squares on compact boxes (CPU DEV).
Residual vector Bernstein hull bounds, optional rational Gauss-Newton proposals,
and independent direct-transform partition checking. No floating proof decisions.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import prod
from .combinatorial_dev import _nat, _guard, _CAP
from .stage73_polynomial_box_dev import (_r, _checked, _sum, _controls,
    _split, _boxes, _eval, _indices)
from .stage73_derivative_sos_dev import _poly, _derivative


@dataclass(frozen=True, slots=True)
class LeastSquaresBoxDEVResult:
    bounds: tuple  # lower and attained upper for minimum, not full range
    witness: tuple
    anchor: tuple  # fixed feasible point used for supporting hyperplanes
    splits: tuple
    status: str
    tolerance: F


def _prepare(residuals,box,weights,max_leaves,tolerance,work,cap):
    d=_nat(len(box),1,6); m=_nat(len(residuals),1,32)
    box=tuple(tuple(_r(x) for x in b) for b in box)
    if any(len(b)!=2 or b[0]>b[1] for b in box):raise ValueError('ordered closed box required')
    k=_nat(max_leaves,1,512);tol=_r(tolerance)
    if tol<0:raise ValueError('negative tolerance')
    counts=tuple(_nat(len(r),0,4096) for r in residuals)
    if len(counts)!=m:raise ValueError('residual count')
    _guard(cap,65536+4096*sum(counts))
    w=(F(1),)*m if weights is None else tuple(_r(v) for v in weights)
    if len(w)!=m or any(v<0 for v in w):raise ValueError('nonnegative residual weights required')
    rows=tuple(_poly(r,d) for r in residuals)
    deg=tuple(max((e[j] for r in rows for e in r),default=0) for j in range(d));shape=tuple(n+1 for n in deg);n=prod(shape)
    if n>4096:raise ValueError('residual tensor limit')
    nodes=2*k-1
    # Shared-degree transforms, two support evaluations, corner/midpoint samples,
    # fixed-size Gauss-Newton proposal and O(k^2) leaf selection; logical only.
    cost=nodes*(m*n*(sum(v*v+v for v in shape)+sum(shape)+8*d+16)+sum(counts)*d*(2**d+4)+256*d)+32*k*k*d+128*(d*d*sum(counts)+m*d*d+d**3+256)
    if cost>_nat(work,1):raise ValueError('logical work admission exceeded')
    _guard(cap,65536+4096*(sum(counts)*(d+2)+m*n*(k+10)+nodes*(d+8)+m*d+d*d))
    return rows,box,w,deg,shape,k,tol


def _values(rows,x):return tuple(_eval(r,x) for r in rows)
def _energy(v,w):return _sum(a*b*b for a,b in zip(w,v))
def _point(x,box):
    x=tuple(_r(t,256) for t in x)
    if len(x)!=len(box) or any(not l<=t<=u for t,(l,u) in zip(x,box)):raise ValueError('point outside box')
    return x

def _mid(box):return tuple(_checked((l+u)/2) for l,u in box)

def _lower(cs,w,anchor,local):
    # Each residual independently ranges between its Bernstein endpoints.
    # Convex hull of common-degree residual vectors also satisfies every
    # tangent inequality ||r||_w^2 >= 2<t,r>_w-||t||_w^2.
    distances=[]
    for c in cs:
        l,u=min(c.values()),max(c.values());distances.append(max(F(0),l,-u))
    bound=_energy(distances,w)
    for t in (anchor,local):
        coeff=tuple(_checked(2*a*b) for a,b in zip(w,t));e=_energy(t,w)
        support=min(_sum(v*c[ix] for v,c in zip(coeff,cs)) for ix in cs[0])
        bound=max(bound,_checked(support-e))
    return bound


def _linear_solve(a,b):
    """Small exact Gaussian elimination. Singular normal equations: no proposal."""
    n=len(b);a=[list(r)+[v] for r,v in zip(a,b)]
    for j in range(n):
        pivot=next((i for i in range(j,n) if a[i][j]),None)
        if pivot is None:return None
        a[j],a[pivot]=a[pivot],a[j];p=a[j][j]
        a[j]=[_checked(v/p) for v in a[j]]
        for i in range(n):
            if i==j or not a[i][j]:continue
            p=a[i][j];a[i]=[_checked(v-p*u) for v,u in zip(a[i],a[j])]
    return tuple(r[-1] for r in a)


def _proposal(rows,box,w,x,steps):
    """Only proposes feasible rational points, never establishes a lower bound.
    Clip to box, accept strict decrease. Stop on singularity or precision limit.
    """
    free=tuple(j for j,(l,u) in enumerate(box) if l<u)
    if not free:return x
    jac=tuple(tuple(_derivative(r,j) for j in free) for r in rows)
    for _ in range(steps):
        try:
            r=_values(rows,x);e=_energy(r,w);J=tuple(_values(row,x) for row in jac)
            a=tuple(tuple(_sum(wi*ji[k]*ji[l] for wi,ji in zip(w,J)) for l in range(len(free))) for k in range(len(free)))
            b=tuple(-_sum(wi*ri*ji[k] for wi,ri,ji in zip(w,r,J)) for k in range(len(free)))
            step=_linear_solve(a,b)
            if step is None or not any(step):break
            accepted=False
            for shift in range(8):
                y=list(x)
                for j,v in zip(free,step):
                    l,u=box[j];y[j]=min(u,max(l,x[j]+v/(1<<shift)))
                try:y=_point(y,box);ey=_energy(_values(rows,y),w)
                except (ValueError,OverflowError):continue
                if ey<e:x=y;accepted=True;break
            if not accepted:break
        except (ValueError,OverflowError):break
    return x


def _sample(rows,box,w,cs,deg):
    best=None
    for bits in product((0,1),repeat=len(box)):
        ix=tuple(n if b else 0 for n,b in zip(deg,bits));x=tuple(p[b] for p,b in zip(box,bits));v=tuple(c[ix] for c in cs)
        q=(_energy(v,w),x);best=q if best is None else min(best,q)
    x=_mid(box);local=_values(rows,x);return min(best,(_energy(local,w),x)),local


def _axis(cs,box,shape,w):
    # Weight-scaled residual variation, exact, no squared-polynomial expansion.
    scores=[]
    for j,n in enumerate(shape):
        if n==1 or box[j][0]==box[j][1]:continue
        s=_sum(a*max((abs(c[ix]-c[ix[:j]+(ix[j]+1,)+ix[j+1:]]) for ix in c if ix[j]+1<n),default=F(0)) for a,c in zip(w,cs))
        scores.append((s*(n-1),-j,j))
    return max(scores)[2] if scores and max(scores)[0]>0 else None


def certify_least_squares_box_dev(residuals,box,*,weights=None,feasible_points=(),
        proposal_steps=4,max_leaves=32,tolerance=F(1,10**6),max_work=100_000_000,max_workspace_bytes=_CAP):
    """Certify the global minimum of sum_i weights[i]*residual_i(x)^2.
    Exact rational polynomial residuals. LIMIT is a valid enclosure, not convergence.
    The fixed anchor is checked by verifier; proposed points carry no proof authority.
    """
    rows,box,w,deg,shape,k,tol=_prepare(residuals,box,weights,max_leaves,tolerance,max_work,max_workspace_bytes)
    _nat(len(feasible_points),0,128);steps=_nat(proposal_steps,0,8)
    # Separate point evaluations (bounded, including rejected proposal candidates).
    extra=(len(feasible_points)+1)*(len(box)*sum(map(len,rows))+len(rows)+1)
    if extra>max_work//4:raise ValueError('point work admission exceeded')
    cs=tuple(_controls(r,box,deg,shape) for r in rows)
    best,local=_sample(rows,box,w,cs,deg)
    for x in feasible_points:
        x=_point(x,box);best=min(best,(_energy(_values(rows,x),w),x))
    x=_proposal(rows,box,w,_mid(box),steps);best=min(best,(_energy(_values(rows,x),w),x))
    anchor=best[1];t=_values(rows,anchor)
    root=_lower(cs,w,t,local);leaves={0:(box,cs,0,root,_axis(cs,box,shape,w))};splits=[]
    while True:
        L=min(v[3] for v in leaves.values());done=best[0]-L<=tol
        if done or len(leaves)>=k:break
        candidates=[(v[3],node) for node,v in leaves.items() if v[2]<32 and v[4] is not None and best[0]-v[3]>tol]
        if not candidates:break
        _,node=min(candidates);b,cs,depth,low,j=leaves.pop(node)
        bb=_boxes(b,j);pair=tuple(_split(c,shape,j) for c in cs);first=2*len(splits)+1;splits.append((node,j))
        for i in (0,1):
            c=tuple(p[i] for p in pair);point,local=_sample(rows,bb[i],w,c,deg);best=min(best,point)
            child=max(low,_lower(c,w,t,local));leaves[first+i]=(bb[i],c,depth+1,child,_axis(c,bb[i],shape,w))
    return LeastSquaresBoxDEVResult((L,best[0]),best[1],anchor,tuple(splits),'TOLERANCE' if done else 'LIMIT',tol)


def verify_least_squares_box_dev(residuals,box,result,*,weights=None,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Independently reconstruct residual controls on physical boxes; no proposal,
    search, de Casteljau or axis heuristic. Validate exact witness and full coverage.
    """
    if type(result) is not LeastSquaresBoxDEVResult:return False
    try:
        if type(result.splits) is not tuple or len(result.splits)>511:return False
        rows,box,w,deg,shape,_,tol=_prepare(residuals,box,weights,len(result.splits)+1,result.tolerance,max_work,max_workspace_bytes)
        # Subdivision witnesses can acquire more bits than input points.
        def check(x):
            x=tuple(_r(v,4096) for v in x)
            if len(x)!=len(box) or any(not l<=v<=u for v,(l,u) in zip(x,box)):raise ValueError('invalid witness')
            return x
        t=_values(rows,check(result.anchor));upper=_energy(_values(rows,check(result.witness)),w)
        def lower(b,old):
            cs=tuple(_controls(r,b,deg,shape) for r in rows)
            return max(old,_lower(cs,w,t,_values(rows,_mid(b))))
        leaves={0:(box,0,lower(box,F(0)))}
        for i,(node,j) in enumerate(result.splits):
            node=_nat(node,0,2*i);j=_nat(j,0,len(box)-1);b,depth,old=leaves.pop(node)
            if depth>=32 or b[j][0]==b[j][1] or not deg[j]:return False
            for h,bb in enumerate(_boxes(b,j)):leaves[2*i+1+h]=(bb,depth+1,lower(bb,old))
        L=min(v[2] for v in leaves.values())
        if tuple(_r(x,4096) for x in result.bounds)!=(L,upper) or L>upper:return False
        return result.status==('TOLERANCE' if upper-L<=tol else 'LIMIT')
    except (TypeError,ValueError,KeyError,IndexError,OverflowError,MemoryError):return False
