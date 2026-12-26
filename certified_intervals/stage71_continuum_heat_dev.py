"""Analytic continuum periodic heat equation for finite real Fourier data.
DEV: exact rational inputs, outward-rounded evaluation; no spatial grid.
"""
from dataclasses import dataclass
from itertools import islice
from fractions import Fraction
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .core import Interval,pi_interval

@dataclass(frozen=True,slots=True)
class FourierHeatDEVResult:
    values:tuple
    mean:Interval
    l2_mean_square:Interval
    initial_tail_bound:Fraction


def periodic_fourier_heat_dev(mean,modes,positions,time,diffusivity,period,*,initial_tail_bound=0,bits=128,max_work=100000,max_workspace_bytes=_CAP):
    """u_t=alpha u_xx on circle of length L; x in length units, t>=0.
    modes=(positive integer k, cosine amplitude, sine amplitude), distinct k.
    Caller-supplied initial sup-norm tail bound propagates by heat contraction;
    mean and mean-square enclosures also include that unknown tail.
    Exact rational data only, alpha>=0, L>0. No inferred Fourier tail.
    O(M*N) interval operations; cached decayed coefficients O(M).
    """
    M=_nat(len(modes),0,100000);N=_nat(len(positions),0,100000)
    b=_nat(bits,32,256)
    if (M+1)*(N+1)>_nat(max_work,1):raise ValueError('Fourier work admission')
    _guard(max_workspace_bytes,65536+4096*(M+N+1))
    a0,t,alpha,L,eps=map(_rational,(mean,time,diffusivity,period,initial_tail_bound))
    if t<0 or alpha<0 or L<=0 or eps<0:raise ValueError('invalid heat parameters')
    I=lambda v:Interval.point(v,b)
    pi=pi_interval(b);f=4*pi*pi*(alpha*t/(L*L));coef=[];seen=set();amp=abs(a0);ms=I(a0*a0)
    for k,a,c in islice(iter(modes),M+1):
        k=_nat(k,1,2**31-1);a,c=map(_rational,(a,c))
        if k in seen or len(coef)>=M:raise ValueError('duplicate mode or count mismatch')
        seen.add(k)
        if alpha*t==0:decay=I(1)
        else:
            rate=f*(k*k)
            # exp(-b)<2^-b because e>2. Avoid huge exponent computation.
            decay=Interval(0,1,b) if rate.lower>=b else (-rate).exp()
        ac=decay*a;cc=decay*c;coef.append((k,ac,cc))
        amp+=ac.magnitude+cc.magnitude
        ms+=decay*decay*((a*a+c*c)/2)
    if len(coef)!=M:raise ValueError('mode count mismatch')
    values=[]
    for x in islice(iter(positions),N+1):
        if len(values)>=N:raise ValueError('position count mismatch')
        q=_rational(x)/L;v=I(a0)
        for k,a,c in coef:
            phase=(k*q)%1
            if phase==0:v+=a
            elif phase==Fraction(1,2):v-=a
            elif phase==Fraction(1,4):v+=c
            elif phase==Fraction(3,4):v-=c
            else:
                angle=2*pi*phase;v+=a*angle.cos()+c*angle.sin()
        values.append(v.increase(eps))
    if len(values)!=N:raise ValueError('position count mismatch')
    e=2*amp*eps+eps*eps
    return FourierHeatDEVResult(tuple(values),I(a0).increase(eps),Interval.bounds(max(0,ms.lower-e),ms.upper+e,b),eps)
