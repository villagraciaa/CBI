"""Exact rational quadratic trust-region primal/dual certificates (CPU DEV).
Minimize c+g^T x+x^T H x/2 over ||x||_2 <= radius.
Search is optional evidence generation; checker verifies LDL^T and stationarity.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt
from .combinatorial_dev import _nat, _guard, _CAP
from .stage73_polynomial_box_dev import _r, _checked, _sum
from .stage73_least_squares_dev import _linear_solve


@dataclass(frozen=True, slots=True)
class TrustRegionDEVResult:
    bounds: tuple
    witness: tuple
    multiplier: F
    dual_point: tuple
    factor: tuple
    diagonal: tuple
    tolerance: F
    status: str


def _prepare(h,g,radius,constant,tolerance,iterations,work,cap):
    n=_nat(len(g),1,16); k=_nat(iterations,1,128)
    _guard(cap,65536+4096*(12*n*n+24*n))
    if (k+4)*(16*n**3+256*n+1024)>_nat(work,1):raise ValueError('logical work admission exceeded')
    if len(h)!=n or any(len(row)!=n for row in h):raise ValueError('matrix shape')
    h=tuple(tuple(_r(v) for v in row) for row in h);g=tuple(_r(v) for v in g)
    if any(h[i][j]!=h[j][i] for i in range(n) for j in range(i)):raise ValueError('symmetric Hessian required')
    r,c,tol=map(_r,(radius,constant,tolerance))
    if r<0 or tol<0:raise ValueError('negative radius or tolerance')
    return h,g,r,c,tol,k


def _dot(a,b):return _sum(x*y for x,y in zip(a,b))
def _norm2(x):return _dot(x,x)
def _value(h,g,c,x):return _checked(c+_dot(g,x)+_sum(x[i]*_dot(row,x) for i,row in enumerate(h))/2)
def _shift(h,lam):return tuple(tuple(_checked(v+(lam if i==j else 0)) for j,v in enumerate(row)) for i,row in enumerate(h))


def _ldl(a):
    n=len(a); l=[[F(i==j) for j in range(n)] for i in range(n)];d=[]
    for j in range(n):
        p=_checked(a[j][j]-_sum(l[j][k]**2*d[k] for k in range(j)))
        if p<0:return None
        d.append(p)
        for i in range(j+1,n):
            v=_checked(a[i][j]-_sum(l[i][k]*l[j][k]*d[k] for k in range(j)))
            if not p:
                if v:return None
            else:l[i][j]=_checked(v/p)
    return tuple(map(tuple,l)),tuple(d)


def _back(l,y):
    x=list(y);n=len(y)
    for i in range(n-1,-1,-1):x[i]=_checked(x[i]-_sum(l[j][i]*x[j] for j in range(i+1,n)))
    return tuple(x)


def _dual_solve(l,d,g):
    y=[];n=len(g)
    for i in range(n):y.append(_checked(-g[i]-_sum(l[i][j]*y[j] for j in range(i))))
    if any(not a and b for a,b in zip(d,y)):return None,()
    z=_back(l,tuple(_checked(b/a) if a else F(0) for a,b in zip(d,y)))
    null=tuple(_back(l,tuple(F(i==j) for i in range(n))) for j,a in enumerate(d) if not a)
    if null:
        coeff=_linear_solve(tuple(tuple(_dot(a,b) for b in null) for a in null),tuple(_dot(a,z) for a in null))
        if coeff is None:raise ArithmeticError('kernel Gram unexpectedly singular')
        z=tuple(_checked(v-_sum(a*b[i] for a,b in zip(coeff,null))) for i,v in enumerate(z))
    return z,null


def _sqrt_exact(a):
    if a<0:return None
    p,q=isqrt(a.numerator),isqrt(a.denominator)
    return F(p,q) if p*p==a.numerator and q*q==a.denominator else None


def _boundary(z,v,r):
    # z feasible, v nonzero. Exact rational endpoint if possible; otherwise
    # 48 dyadic bisections from a feasible lower parameter to an outer bound.
    a=_norm2(v);b=_dot(z,v);c=_checked(_norm2(z)-r*r)
    disc=_checked(b*b-a*c);root=_sqrt_exact(disc)
    if root is not None:
        t=_checked((-b+root)/a)
    else:
        lo=F(0);hi=_checked(2*r/max(map(abs,v)))
        for _ in range(48):
            mid=_checked((lo+hi)/2)
            if _checked(a*mid*mid+2*b*mid+c)<=0:lo=mid
            else:hi=mid
        t=lo
    x=tuple(_checked(u+t*w) for u,w in zip(z,v))
    if _norm2(x)>r*r:raise ArithmeticError('infeasible boundary proposal')
    return x


def certify_trust_region_dev(h,g,radius,*,constant=0,tolerance=F(1,10**8),max_iterations=48,multiplier=None,max_work=100_000_000,memory_cap=_CAP):
    """Generate a minimum enclosure; LIMIT is valid but not requested accuracy."""
    h,g,r,c,tol,k=_prepare(h,g,radius,constant,tolerance,max_iterations,max_work,memory_cap);n=len(g)
    zero=(F(0),)*n;r2=_checked(r*r)
    lam0=None if multiplier is None else _r(multiplier)
    if lam0 is not None and lam0<0:raise ValueError('negative multiplier')
    if not r:return TrustRegionDEVResult((c,c),zero,F(0),(),(),(),tol,'TOLERANCE')
    bestx=zero;upper=c;best=None
    def point(x):
        nonlocal bestx,upper
        if _norm2(x)<=r2:
            v=_value(h,g,c,x)
            if v<upper:bestx,upper=x,v
    def trial(lam):
        nonlocal best
        f=_ldl(_shift(h,lam))
        if f is None:return False
        l,d=f;z,null=_dual_solve(l,d,g)
        if z is None:return False
        lower=_checked(c+_dot(g,z)/2-lam*r2/2)
        if best is None or lower>best[0]:best=(lower,lam,z,l,d)
        feasible=_norm2(z)<=r2
        if feasible:
            point(z)
            if lam:
                # Exact nullspace direction for hard cases; near-singular
                # LDL direction is only a feasible proposal, not proof.
                j=min(range(n),key=lambda j:d[j])
                v=null[0] if null else _back(l,tuple(F(i==j) for i in range(n)))
                if _norm2(z)<r2:
                    point(_boundary(z,v,r));point(_boundary(z,tuple(-a for a in v),r))
        elif any(z):point(_boundary(zero,z,r))
        return feasible
    if lam0 is not None:trial(lam0)
    trial(F(0))
    if best is None or upper-best[0]>tol:
        # Strict diagonal dominance and lambda shift large enough for a feasible dual point.
        hi=_checked(max(F(0),max(_sum(abs(v) for j,v in enumerate(row) if j!=i)-row[i] for i,row in enumerate(h)))+_sum(abs(v) for v in g)/r+1)
        lo=F(0)
        if not trial(hi):raise ArithmeticError('initial multiplier bracket failed')
        for _ in range(k):
            if upper-best[0]<=tol:break
            mid=_checked((lo+hi)/2)
            if trial(mid):hi=mid
            else:lo=mid
    lower,lam,z,l,d=best
    if lower>upper:raise ArithmeticError('inconsistent primal dual bounds')
    return TrustRegionDEVResult((lower,upper),bestx,lam,z,l,d,tol,'TOLERANCE' if upper-lower<=tol else 'LIMIT')


def verify_trust_region_dev(h,g,radius,result,*,constant=0,max_work=100_000_000,memory_cap=_CAP):
    """Check exact supplied factorization, stationarity and feasible value only."""
    try:
        if type(result) is not TrustRegionDEVResult:return False
        h,g,r,c,tol,_=_prepare(h,g,radius,constant,result.tolerance,1,max_work,memory_cap);n=len(g)
        if type(result.witness) is not tuple or len(result.witness)!=n:return False
        x=tuple(_checked(v) for v in result.witness);r2=_checked(r*r)
        if _norm2(x)>r2:return False
        if not r:return result==TrustRegionDEVResult((c,c),(F(0),)*n,F(0),(),(),(),tol,'TOLERANCE')
        lam=_checked(result.multiplier)
        if lam<0 or len(result.dual_point)!=n or len(result.diagonal)!=n or len(result.factor)!=n:return False
        if any(len(row)!=n for row in result.factor):return False
        z=tuple(_checked(v) for v in result.dual_point);d=tuple(_checked(v) for v in result.diagonal);l=tuple(tuple(_checked(v) for v in row) for row in result.factor)
        if any(v<0 for v in d) or any(l[i][i]!=1 or any(l[i][j] for j in range(i+1,n)) for i in range(n)):return False
        a=_shift(h,lam)
        if any(_sum(l[i][k]*d[k]*l[j][k] for k in range(j+1))!=a[i][j] for i in range(n) for j in range(i+1)):return False
        if any(_dot(row,z)!=-v for row,v in zip(a,g)):return False
        lower=_checked(c+_dot(g,z)/2-lam*r2/2);upper=_value(h,g,c,x)
        return (lower<=upper and type(result.bounds) is tuple and len(result.bounds)==2 and tuple(_checked(v) for v in result.bounds)==(lower,upper) and result.status==('TOLERANCE' if upper-lower<=tol else 'LIMIT'))
    except (ValueError,TypeError,AttributeError,ArithmeticError,MemoryError,IndexError):return False
