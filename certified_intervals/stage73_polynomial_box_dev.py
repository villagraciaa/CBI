"""Exact box-polynomial extrema via tensor Bernstein subdivision (CPU DEV).
Independent checker reconstructs leaf controls directly from power coefficients.
Logical resource admission, not RSS or wall-clock guarantees.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product, islice
from math import comb, prod
from .combinatorial_dev import _nat, _guard, _CAP


def _r(x, limit=256):
    if not isinstance(x, (int, F)) or isinstance(x, bool):
        raise TypeError('exact int or Fraction required')
    x = F(x)
    if max(x.numerator.bit_length(), x.denominator.bit_length()) > limit:
        raise ValueError('rational precision limit')
    return x


def _checked(x):
    return _r(x, 4096)


def _sum(xs):
    s = F(0)
    for x in xs:
        s = _checked(s + _checked(x))
    return s


def _input(terms, box, max_leaves, tolerance, work, cap):
    d = _nat(len(box), 1, 6)
    box = tuple(tuple(_r(x) for x in p) for p in box)
    if any(len(p) != 2 or p[0] > p[1] for p in box):
        raise ValueError('ordered closed box required')
    k = _nat(max_leaves, 1, 512)
    tol = _r(tolerance)
    if tol < 0: raise ValueError('negative tolerance')
    m = _nat(len(terms), 0, 4096)
    _guard(cap, 65536 + 4096*m)
    rows = {}
    for ex, c in islice(iter(terms), m+1):
        ex = tuple(_nat(e, 0, 8) for e in ex)
        if len(ex) != d: raise ValueError('power dimension')
        rows[ex] = _checked(rows.get(ex, F(0)) + _r(c))
    rows = {ex:c for ex,c in rows.items() if c}
    deg = tuple(max((ex[j] for ex in rows), default=0) for j in range(d))
    shape = tuple(v+1 for v in deg); n = prod(shape)
    if n > 4096: raise ValueError('tensor size limit')
    # Admission covers both direct tensor leaf reconstruction and search.
    nodes = 2*k-1
    cost = nodes*(n*(sum(shape)+sum(v*v+v for v in shape)+d+4)+m*d*(2**d+2)+256*d)+32*k*k*d
    if cost > _nat(work,1): raise ValueError('logical work admission exceeded')
    _guard(cap,65536+4096*m+4096*n*(k+8)+4096*nodes*(d+8))
    return rows,box,deg,shape,k,tol


def _indices(shape): return product(*(range(s) for s in shape))


def _controls(rows, box, deg, shape):
    # Separable exact power-to-Bernstein transform on physical box.
    a = {ix:rows.get(ix,F(0)) for ix in _indices(shape)}
    for j,n in enumerate(deg):
        l,u = box[j]; h = u-l
        mat = tuple(tuple(_sum(F(comb(k,r)*comb(i,r),comb(n,r))*l**(k-r)*h**r
                               for r in range(min(k,i)+1)) for k in range(n+1)) for i in range(n+1))
        a = {ix:_sum(mat[ix[j]][k]*a[ix[:j]+(k,)+ix[j+1:]] for k in range(n+1)) for ix in _indices(shape)}
    return a


def _split(a, shape, axis):
    # Exact de Casteljau at 1/2 along one tensor coordinate.
    n=shape[axis]-1; left={}; right={}
    rest=shape[:axis]+shape[axis+1:]
    for ix in _indices(rest):
        keys=[ix[:axis]+(j,)+ix[axis:] for j in range(n+1)]
        v=[a[key] for key in keys];left[keys[0]]=v[0];right[keys[-1]]=v[-1]
        for step in range(1,n+1):
            v=[_checked((v[i]+v[i+1])/2) for i in range(len(v)-1)]
            left[keys[step]]=v[0];right[keys[n-step]]=v[-1]
    return left,right


def _boxes(box,j):
    l,u=box[j];mid=_checked((l+u)/2)
    return box[:j]+((l,mid),)+box[j+1:],box[:j]+((mid,u),)+box[j+1:]


def _eval(rows,x):
    return _sum(c*prod(t**e for t,e in zip(x,ex)) for ex,c in rows.items())


def _range(a): return min(a.values()),max(a.values())


def _axis(a,box,shape):
    scores=[]
    for j,n in enumerate(shape):
        if n==1 or box[j][0]==box[j][1]:continue
        v=max((abs(a[ix]-a[ix[:j]+(ix[j]+1,)+ix[j+1:]]) for ix in a if ix[j]+1<n),default=F(0))
        scores.append((v*(n-1),-j,j))
    return max(scores)[2] if scores else None


@dataclass(frozen=True,slots=True)
class PolynomialBoxDEVResult:
    bounds: tuple
    attained: tuple
    witnesses: tuple
    splits: tuple
    status: str
    tolerance: F


def certify_polynomial_box_dev(terms,box,*,max_leaves=32,tolerance=F(1,10**6),max_work=100_000_000,max_workspace_bytes=_CAP):
    """Power terms (exponent tuple, exact coefficient); min/max enclosure on box.
    TOLERANCE means both extremum gaps <= tolerance, LIMIT retains sound bounds.
    Admission/precision exhaustion raises instead of returning unverified results.
    """
    rows,box,deg,shape,k,tol=_input(terms,box,max_leaves,tolerance,max_work,max_workspace_bytes)
    root=_controls(rows,box,deg,shape);leaves={0:(box,root,0,_range(root),_axis(root,box,shape))};splits=[];best=None
    def sample(b,a):
        nonlocal best
        # Corners are exact Bernstein endpoints, even on fixed coordinates.
        candidates=[(a[tuple(deg[j] if bit else 0 for j,bit in enumerate(bits))],tuple(b[j][bit] for j,bit in enumerate(bits))) for bits in product((0,1),repeat=len(b))]
        x=tuple(_checked((l+u)/2) for l,u in b);candidates.append((_eval(rows,x),x))
        low=min(candidates);high=max(candidates)
        best=(low,high) if best is None else (min(best[0],low),max(best[1],high))
    sample(box,root)
    while True:
        L=min(r[0] for _,_,_,r,_ in leaves.values()); U=max(r[1] for _,_,_,r,_ in leaves.values())
        lo,hi=best
        done=max(lo[0]-L,U-hi[0])<=tol
        if done or len(leaves)>=k:break
        eligible=[]
        for node,(b,a,depth,(x,y),j) in leaves.items():
            if depth>=32:continue
            gap=max(lo[0]-x,y-hi[0])
            if gap>tol and j is not None:eligible.append((gap,-node,j))
        if not eligible:break
        _,neg,j=max(eligible);node=-neg;b,a,depth,_,_=leaves.pop(node)
        bs=_boxes(b,j);cs=_split(a,shape,j);first=2*len(splits)+1;splits.append((node,j))
        for i,(bb,aa) in enumerate(zip(bs,cs)):
            leaves[first+i]=(bb,aa,depth+1,_range(aa),_axis(aa,bb,shape));sample(bb,aa)
    return PolynomialBoxDEVResult((L,U),(lo[0],hi[0]),(lo[1],hi[1]),tuple(splits),'TOLERANCE' if done else 'LIMIT',tol)


def verify_polynomial_box_dev(terms,box,result,*,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Check supplied coverage and independently transformed leaf ranges, no search."""
    if type(result) is not PolynomialBoxDEVResult:return False
    try:
        if type(result.splits) is not tuple or len(result.splits)>511:return False
        rows,box,deg,shape,_,tol=_input(terms,box,len(result.splits)+1,result.tolerance,max_work,max_workspace_bytes)
        leaves={0:(box,0)}
        for i,pair in enumerate(result.splits):
            node,j=pair;node=_nat(node,0,2*i);j=_nat(j,0,len(box)-1)
            b,depth=leaves.pop(node)
            if depth>=32 or b[j][0]==b[j][1] or deg[j]==0:return False
            a,c=_boxes(b,j);leaves[2*i+1]=(a,depth+1);leaves[2*i+2]=(c,depth+1)
        ranges=[_range(_controls(rows,b,deg,shape)) for b,_ in leaves.values()]
        L=min(x for x,y in ranges);U=max(y for x,y in ranges)
        lo,hi=tuple(_r(x,4096) for x in result.attained);w1,w2=result.witnesses
        for w,v in ((w1,lo),(w2,hi)):
            w=tuple(_r(x,4096) for x in w)
            if len(w)!=len(box) or any(not l<=x<=u for x,(l,u) in zip(w,box)) or _eval(rows,w)!=v:return False
        if tuple(_r(x,4096) for x in result.bounds)!=(L,U) or not L<=lo<=hi<=U:return False
        return result.status==('TOLERANCE' if max(lo-L,U-hi)<=tol else 'LIMIT')
    except (TypeError,ValueError,KeyError,OverflowError,MemoryError):return False
