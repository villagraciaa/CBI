"""Exact continuum heat residuals on quadratic level-set domains (CPU DEV).
A= a(t,q) Q^{-1}, q=(z-inner_level)/(outer_level-inner_level),
z=(x-center)^T Q (x-center). No assertion of general anisotropic geometry.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from .core import Interval
from .combinatorial_dev import _nat, _guard, _CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_residual_dev import (_row, _grid, _precision, _combine,
    _product, _derivative, _same_trace, _eval)


@dataclass(frozen=True, slots=True)
class QuadraticGeometryHeatDEVResult:
    error_bound: F
    initial_error_bound: F
    integrated_residual_bound: F
    diffusivity_lower_bound: F
    residual_controls: tuple
    final_values: tuple


def _metric(metric, center):
    n = _nat(len(center), 1, 8)
    if len(metric) != n or any(len(row) != n for row in metric):
        raise ValueError('square metric matching center required')
    Q = tuple(tuple(map(_rational, row)) for row in metric)
    c = tuple(map(_rational, center))
    if len(c) != n or len(Q) != n or any(len(row)!=n for row in Q):
        raise ValueError('geometry count mismatch')
    if any(Q[i][j] != Q[j][i] for i in range(n) for j in range(i)):
        raise ValueError('metric must be symmetric')
    # Exact Schur elimination: all positive pivots iff symmetric Q is SPD.
    M = [list(row) for row in Q]
    for k in range(n):
        p = M[k][k]
        if p <= 0:
            raise ValueError('metric must be positive definite')
        for i in range(k+1,n):
            for j in range(k+1,n):
                M[i][j] -= M[i][k]*M[k][j]/p
    return Q,c


def certify_quadratic_geometry_heat_dev(candidate, diffusivity, source, initial,
        positions, duration, metric, center, inner_level, outer_level, *,
        outer_boundary, inner_boundary=None, initial_tail_bound=0, bits=128,
        max_work=10_000_000, max_workspace_bytes=_CAP):
    """Conditional maximum-principle certificate for u_t=div(A grad u)+f.

    All fields are exact rational Bernstein controls in (tau,q), degree <=8.
    A=a(tau,q) Q^-1; inner/outer levels have units length squared. Initial
    data and Dirichlet traces depend only on q/time respectively. At inner=0
    the center is interior, not a boundary. Compatible classical solution on
    the fixed domain assumed; no existence or arbitrary geometry claim.
    """
    N = _nat(len(positions),0,4096); b = _nat(bits,32,256)
    if 1_000_000+2000*N > _nat(max_work,1):
        raise ValueError('quadratic geometry work admission')
    _guard(max_workspace_bytes,32_000_000+8192*N)
    T,z0,z1,eps = map(_rational,(duration,inner_level,outer_level,initial_tail_bound))
    if T<=0 or z0<0 or z1<=z0 or eps<0:
        raise ValueError('invalid duration, levels or tail')
    Q,c = _metric(metric,center); n=len(c); D=z1-z0
    v,a,f=map(_grid,(candidate,diffusivity,source)); u0=_row(initial)
    outer=_row(outer_boundary)
    inner=None if inner_boundary is None else _row(inner_boundary)
    for g in (v,a,f,(u0,),(outer,)) + (() if inner is None else ((inner,),)):
        if len(g)>9 or len(g[0])>9:
            raise ValueError('quadratic geometry degree limit 8')
        _precision(g)
    amin=min(min(row) for row in a)
    if amin<=0:raise ValueError('strictly positive diffusivity controls required')
    if not _same_trace(tuple(row[-1] for row in v),outer):
        raise ValueError('outer Dirichlet mismatch')
    if z0==0:
        if inner is not None:raise ValueError('center is not a boundary')
    elif inner is None or not _same_trace(tuple(row[0] for row in v),inner):
        raise ValueError('inner Dirichlet mismatch')
    E0=max(map(abs,_combine(((1,(v[0],)),(-1,(u0,))))[0]))+eps
    flux=_product(a,_derivative(v,1))
    R=_combine(((1,_derivative(v,0)),
        (-4*T/D**2,_product(((z0,z1),),_derivative(flux,1))),
        (-2*n*T/D,flux),(-T,f)))
    Er=sum((max(map(abs,row)) for row in R),F(0))/len(R)
    E=E0+Er; out=[]
    for x in positions:
        if len(out)>=N or len(x)!=n:raise ValueError('position count/dimension mismatch')
        y=tuple(_rational(t)-ci for t,ci in zip(x,c))
        if len(y)!=n:raise ValueError('position dimension mismatch')
        z=sum((Q[i][j]*y[i]*y[j] for i in range(n) for j in range(n)),F(0))
        if not z0<=z<=z1:raise ValueError('position outside quadratic domain')
        q=(z-z0)/D; val=_eval(v[-1],q)
        e=0 if z==z1 or (z0>0 and z==z0) else E
        out.append(Interval.bounds(val-e,val+e,b))
    if len(out)!=N:raise ValueError('position count mismatch')
    return QuadraticGeometryHeatDEVResult(E,E0,Er,amin,R,tuple(out))


def verify_quadratic_geometry_heat_dev(result,*args,**kwargs):
    """Recompute the exact certificate from original data; reject malformed claims."""
    if type(result) is not QuadraticGeometryHeatDEVResult:return False
    try:return result==certify_quadratic_geometry_heat_dev(*args,**kwargs)
    except (TypeError,ValueError,ArithmeticError,MemoryError):return False
