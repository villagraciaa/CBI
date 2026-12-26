"""DEV83 physical Bernstein profiles with exact Taylor and model-error bound."""
from dataclasses import dataclass
from fractions import Fraction as F
from math import comb,ceil
from collections import deque
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_adaptive_physics_dev import _check
from .stage71_hybrid_extensions_dev import _rational
from .stage71_network_dynamics_dev import _bounded
from .core import Interval

@dataclass(frozen=True,slots=True)
class PolynomialStokesDEVResult:
    stokes:tuple
    truncation_bound:F
    coefficient_error_bound:F
    terms:int
    degree:int


def polynomial_stokes_segment_dev(stokes,controls,length,*,degree,bits=128,tolerance=F(1,10**12),coefficient_error=0,max_terms=2048,max_rational_bits=16384,max_workspace_bytes=_CAP):
    """Physical Bernstein control tuples (emissivity,absorption,dichroism,rotation).
    Normalized x in [0,1]; coefficient_error is a caller-certified sup induced
    infinity-norm error of the *length-scaled augmented generator*, not a
    sampled residual. Tolerance includes coefficient and Taylor errors, before
    final outward dyadic rounding. No arbitrary profile inference or ray tracing.
    """
    d=_nat(degree,0,16);b=_nat(bits,8,4096);K=_nat(max_terms,1,100000);rb=_nat(max_rational_bits,256,65536)
    _guard(max_workspace_bytes,65536+(100*(d+1)+128)*(192+2*((rb+7)//8))+64*b)
    ck=lambda x:_check(x,rb)
    s=tuple(_rational(x) for x in _bounded(stokes,4));h=_rational(length);tol=_rational(tolerance);eps=_rational(coefficient_error)
    def cone(z):return z[0]>=0 and z[0]**2>=sum(x*x for x in z[1:])
    if not cone(s) or h<0 or tol<=0 or eps<0:raise ValueError('invalid transfer input')
    def matrix(control):
        j,a,z,w=_bounded(control,4);j=tuple(_rational(x) for x in _bounded(j,4));a=_rational(a);z=tuple(_rational(x) for x in _bounded(z,3));w=tuple(_rational(x) for x in _bounded(w,3))
        if not cone(j) or a<0 or a*a<sum(x*x for x in z):raise ValueError('nonphysical Bernstein control')
        return tuple(tuple(ck(h*x) for x in row) for row in ((-a,-z[0],-z[1],-z[2],j[0]),(-z[0],-a,-w[2],w[1],j[1]),(-z[1],w[2],-a,-w[0],j[2]),(-z[2],-w[1],w[0],-a,j[3]),(0,0,0,0,0)))
    C=[matrix(x) for x in _bounded(controls,d+1)]
    norm=lambda A:max(sum(map(abs,r)) for r in A)
    a=max(map(norm,C));initial=(*s,F(1))
    # Duhamel: error <= eps*exp(a+eps)*||initial||inf; conservative
    # exact dyadic upper bound exp(x)<=2**ceil(2*x) for x>=0.
    model=F(0)
    if eps:
        exponent=ceil(2*(a+eps))
        if exponent>=rb:raise OverflowError('coefficient error bound bit cap')
        model=ck(eps*(1<<exponent)*max(map(abs,initial)))
        if model>=tol:raise ValueError('coefficient error consumes tolerance')
    A=[]
    for j in range(d+1):
        A.append(tuple(tuple(ck(comb(d,j)*x) for x in row) for row in C[0]))
        C=[tuple(tuple(ck(y-x) for x,y in zip(u,v)) for u,v in zip(X,Y)) for X,Y in zip(C,C[1:])]
    norm_sum=ck(sum(map(norm,A)));zero=(F(0),)*5
    hist=deque([initial]+[zero]*d,maxlen=d+1);out=list(initial)
    for k in range(K):
        rho=ck(norm_sum/(k+1));M=max(abs(x) for v in hist for x in v)
        if not M or rho<1:
            err=F(0) if not M else ck((d+1)*M*rho/(1-rho))
            total=ck(model+err)
            if total<=tol:return PolynomialStokesDEVResult(tuple(Interval.bounds(x-total,x+total,b) for x in out[:4]),err,model,k+1,d)
        v=tuple(ck(sum(sum(a*x for a,x in zip(mat[i],old)) for mat,old in zip(A,hist))/(k+1)) for i in range(5))
        hist.appendleft(v);out=[ck(x+y) for x,y in zip(out,v)]
    raise ValueError('polynomial Stokes Taylor tolerance not attained')
