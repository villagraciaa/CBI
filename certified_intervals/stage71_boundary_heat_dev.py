"""Exact finite spectral heat propagation on [0,L] with homogeneous Neumann
or fixed Dirichlet boundary temperatures. DEV; no spatial discretization.
"""
from fractions import Fraction
from itertools import islice
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_continuum_heat_dev import FourierHeatDEVResult
from .core import Interval,pi_interval


def bounded_fourier_heat_dev(modes,positions,time,diffusivity,length,*,boundary='neumann',mean=0,left=0,right=0,initial_tail_bound=0,bits=128,max_work=100000,max_workspace_bytes=_CAP):
    """Solve u_t=alpha*u_xx for alpha>=0, length>0, t>=0.
    Neumann: mean + sum a_k cos(k*pi*x/L), insulated ends.
    Dirichlet: left+(right-left)*x/L + sum a_k sin(k*pi*x/L).
    modes are distinct (positive integer k, exact rational amplitude) pairs.
    mean must be zero in Dirichlet mode, left/right zero in Neumann mode.
    Uniform initial tail is caller supplied; assume compatible continuous data
    with the stated boundary conditions. Returns normalized spatial moments.
    All positions must lie in [0,L]. O(M*N) interval operations, O(M+N) storage.
    """
    if boundary not in ('neumann','dirichlet'):raise ValueError('unknown boundary')
    M=_nat(len(modes),0,100000);N=_nat(len(positions),0,100000);b=_nat(bits,32,256)
    if (M+1)*(N+1)>_nat(max_work,1):raise ValueError('Fourier work admission')
    _guard(max_workspace_bytes,65536+4096*(M+N+1))
    t,alpha,L,a0,A,B,eps=map(_rational,(time,diffusivity,length,mean,left,right,initial_tail_bound))
    if t<0 or alpha<0 or L<=0 or eps<0:raise ValueError('invalid heat parameters')
    D=boundary=='dirichlet'
    if (D and a0!=0) or (not D and (A!=0 or B!=0)):raise ValueError('incompatible boundary parameters')
    I=lambda v:Interval.point(v,b)
    pi=pi_interval(b);f=pi*pi*(alpha*t/(L*L));coef=[];seen=set()
    mu=I((A+B)/2 if D else a0);ms=I((A*A+A*B+B*B)/3 if D else a0*a0)
    amp=max(abs(A),abs(B)) if D else abs(a0)
    for k,a in islice(iter(modes),M+1):
        k=_nat(k,1,2**31-1);a=_rational(a)
        if k in seen or len(coef)>=M:raise ValueError('duplicate mode or count mismatch')
        seen.add(k)
        if alpha*t==0:decay=I(1)
        else:
            rate=f*(k*k);decay=Interval(0,1,b) if rate.lower>=b else (-rate).exp()
        c=decay*a;coef.append((k,c));amp+=c.magnitude
        ms+=decay*decay*(a*a/2)
        if D:
            if k%2:mu+=c*2/(pi*k)
            ms+=c*2*(A-(-1 if k%2 else 1)*B)/(pi*k)
    if len(coef)!=M:raise ValueError('mode count mismatch')
    values=[]
    for x in islice(iter(positions),N+1):
        if len(values)>=N:raise ValueError('position count mismatch')
        q=_rational(x)/L
        if not 0<=q<=1:raise ValueError('position outside interval')
        if D and q in (0,1):values.append(I(A if q==0 else B));continue
        v=I(A+(B-A)*q if D else a0)
        for k,c in coef:
            phase=(k*q/2)%1
            if phase==0:trig=I(0 if D else 1)
            elif phase==Fraction(1,2):trig=I(0 if D else -1)
            elif phase==Fraction(1,4):trig=I(1 if D else 0)
            elif phase==Fraction(3,4):trig=I(-1 if D else 0)
            else:
                angle=2*pi*phase;trig=angle.sin() if D else angle.cos()
            v+=c*trig
        values.append(v.increase(eps))
    if len(values)!=N:raise ValueError('position count mismatch')
    e=2*amp*eps+eps*eps
    return FourierHeatDEVResult(tuple(values),mu.increase(eps),Interval.bounds(max(0,ms.lower-e),ms.upper+e,b),eps)
