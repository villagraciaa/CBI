"""Exact Bernstein residual certificate for 1D variable-diffusivity heat.
All polynomials are tensor Bernstein controls on normalized (time,space).
DEV only: independent verification of a supplied candidate, not a PDE solver.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import comb, lcm
from itertools import islice
from .combinatorial_dev import _nat, _guard, _CAP
from .stage71_hybrid_extensions_dev import _rational
from .core import Interval


@dataclass(frozen=True, slots=True)
class ContinuumHeatResidualDEVResult:
    error_bound: Fraction
    initial_error_bound: Fraction
    integrated_residual_bound: Fraction
    diffusivity_lower_bound: Fraction
    residual_controls: tuple
    final_values: tuple


def _row(values):
    if not 1 <= len(values) <= 17:
        raise ValueError('Bernstein degree limit 16')
    a=tuple(map(_rational,islice(iter(values),len(values)+1)))
    if len(a)!=len(values):raise ValueError('control count mismatch')
    return a


def _grid(values):
    if not 1<=len(values)<=17:raise ValueError('Bernstein degree limit 16')
    a=tuple(_row(r) for r in islice(iter(values),len(values)+1))
    if len(a)!=len(values) or any(len(r)!=len(a[0]) for r in a):raise ValueError('rectangular controls required')
    return a


def _precision(a):
    d=1
    for row in a:
        for x in row:
            d=lcm(d,x.denominator)
            if d.bit_length()>2048:raise ValueError("common denominator precision limit")


def _shape(a):return len(a)-1,len(a[0])-1


def _transpose(a):return tuple(zip(*a))


def _elevate_rows(a,n):
    m=len(a)-1
    if m>n:raise ValueError('degree reduction not allowed')
    if m==n:return a
    cols=len(a[0]);den=[comb(n,k) for k in range(n+1)]
    return tuple(tuple(sum((a[i][j]*Fraction(comb(m,i)*comb(n-m,k-i),den[k]) for i in range(max(0,k-n+m),min(k,m)+1)),Fraction(0)) for j in range(cols)) for k in range(n+1))


def _elevate(a,n,m):return _transpose(_elevate_rows(_transpose(_elevate_rows(a,n)),m))


def _derivative(a,axis):
    if axis==1:return _transpose(_derivative(_transpose(a),0))
    n,m=_shape(a)
    if n==0:return (tuple(Fraction(0) for _ in range(m+1)),)
    return tuple(tuple(n*(y-x) for x,y in zip(a[i],a[i+1])) for i in range(n))


def _product(a,b):
    n,m=_shape(a);p,q=_shape(b)
    w0=[[Fraction(comb(n,i)*comb(p,j),comb(n+p,i+j)) for j in range(p+1)] for i in range(n+1)]
    w1=[[Fraction(comb(m,i)*comb(q,j),comb(m+q,i+j)) for j in range(q+1)] for i in range(m+1)]
    out=[[Fraction(0) for _ in range(m+q+1)] for _ in range(n+p+1)]
    for i,row in enumerate(a):
        for j,x in enumerate(row):
            if not x:continue
            for k,other in enumerate(b):
                v=x*w0[i][k]
                for l,y in enumerate(other):
                    if y:out[i+k][j+l]+=v*y*w1[j][l]
    return tuple(map(tuple,out))


def _combine(terms):
    n=max(_shape(a)[0] for _,a in terms);m=max(_shape(a)[1] for _,a in terms)
    out=[[Fraction(0) for _ in range(m+1)] for _ in range(n+1)]
    for c,a in terms:
        for i,row in enumerate(_elevate(a,n,m)):
            for j,x in enumerate(row):out[i][j]+=c*x
    return tuple(map(tuple,out))


def _same_trace(a,b):
    diff=_combine(((1,(a,)),(-1,(b,))))
    return all(x==0 for x in diff[0])


def _eval(a,x):
    # Exact Bernstein evaluation by weighted powers; no repeated de Casteljau.
    n=len(a)-1
    return sum((v*comb(n,j)*x**j*(1-x)**(n-j) for j,v in enumerate(a)),Fraction(0))


def continuum_heat_residual_dev(candidate,diffusivity,source,initial,positions,duration,length,*,boundary='dirichlet',left=None,right=None,initial_tail_bound=0,bits=128,max_work=2_000_000,max_workspace_bytes=_CAP):
    """Certify u_t=(a u_x)_x+f on [0,L] x [0,T].
    Tensor Bernstein inputs have time rows and space columns (degree <=16).
    Exact rational controls for v, a, f; a controls strictly positive. Initial
    spatial Bernstein controls and optional caller-certified uniform tail.
    Dirichlet: exact time Bernstein controls left/right, must match v traces.
    Neumann: zero flux, v_x=0 at both endpoints; left/right must be None.
    Assumes compatible classical data (or a continuous comparison solution).
    Error certificate is global sup norm, includes initial mismatch and
    integral of absolute residual envelope. Values at final time are enclosed.
    Does not infer coefficients of a, f, boundary data, or solve for v.
    """
    if boundary not in ('dirichlet','neumann'):raise ValueError('unknown boundary')
    N=_nat(len(positions),0,100000);b=_nat(bits,32,256)
    # Conservative count of rational coefficient operations; not bit complexity.
    if 200000+1000*N>_nat(max_work,1):raise ValueError('heat residual work admission')
    _guard(max_workspace_bytes,16_000_000+4096*N)
    T,L,eps=map(_rational,(duration,length,initial_tail_bound))
    if T<=0 or L<=0 or eps<0:raise ValueError('invalid duration, length or tail')
    v,a,f=map(_grid,(candidate,diffusivity,source));u0=_row(initial)
    for controls in (v,a,f,(u0,)):_precision(controls)
    amin=min(min(row) for row in a)
    if amin<=0:raise ValueError('strictly positive diffusivity controls required')
    vx=_derivative(v,1)
    if boundary=='dirichlet':
        if left is None or right is None:raise ValueError('required boundary data')
        if not _same_trace(tuple(row[0] for row in v),_row(left)) or not _same_trace(tuple(row[-1] for row in v),_row(right)):
            raise ValueError('candidate boundary mismatch')
    elif left is not None or right is not None or any(row[0]!=0 or row[-1]!=0 for row in vx):
        raise ValueError('candidate insulated flux mismatch')
    initial_diff=_combine(((1,(v[0],)),(-1,(u0,))))[0]
    E0=max(map(abs,initial_diff))+eps
    R=_combine(((1,_derivative(v,0)),(-T/(L*L),_derivative(_product(a,vx),1)),(-T,f)))
    # Bernstein time basis is nonnegative, with integral 1/(degree+1).
    Eres=sum((max(map(abs,row)) for row in R),Fraction(0))/len(R)
    E=E0+Eres
    result=[]
    for x in positions:
        if len(result)>=N:raise ValueError('position count mismatch')
        q=_rational(x)/L
        if not 0<=q<=1:raise ValueError('position outside interval')
        z=_eval(v[-1],q)
        e=0 if boundary=='dirichlet' and q in (0,1) else E
        result.append(Interval.bounds(z-e,z+e,b))
    if len(result)!=N:raise ValueError('position count mismatch')
    return ContinuumHeatResidualDEVResult(E,E0,Eres,amin,R,tuple(result))
