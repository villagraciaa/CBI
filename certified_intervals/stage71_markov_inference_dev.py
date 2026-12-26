"""Finite-sample confidence for an unknown homogeneous finite Markov matrix.
Non-asymptotic, any initial distribution; exact rational and dyadic bounds.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import islice
from math import isqrt
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .core import Interval

@dataclass(frozen=True,slots=True)
class MarkovTransitionConfidenceDEVResult:
    counts:tuple
    estimated_rows:tuple
    row_tv_radii:tuple
    contraction_upper:F
    confidence:F
    stationary_error:F|None
    stationary_entropy:Interval|None


def markov_transition_confidence_dev(path,*,states,transition_count,failure_probability=F(1,20),stationary_counts=None,bits=128,max_workspace_bytes=_CAP,max_work=100_000_000):
    """One fixed-length observed path, unknown transition probabilities.
    Union bound over states, subsets and possible visit counts; no assumption
    that empirical row sample sizes are independent of sampled successors.
    If a stationary candidate is given, bound distance to every true stationary
    law on the same simultaneous-confidence event. No stationarity of input path.
    """
    m=_nat(states,1,128);N=_nat(transition_count,1,10_000_000);b=_nat(bits,8,4096);delta=_rational(failure_probability)
    if not 0<delta<1:raise ValueError('invalid failure probability')
    _guard(max_workspace_bytes,65536+2048*m*m+256*m*b)
    if N+m**3>_nat(max_work,1):raise ValueError('Markov confidence work admission')
    c=[[0]*m for _ in range(m)];it=iter(path)
    try:
        u=_nat(next(it),0,m-1)
        for _ in range(N):v=_nat(next(it),0,m-1);c[u][v]+=1;u=v
    except StopIteration as exc:raise ValueError('short path') from exc
    sentinel=object()
    if next(it,sentinel) is not sentinel:raise ValueError('extra path observations')
    # L=m+ceil(log2(m*N/delta)); ln2<7/10. All 2^m subsets include complements.
    ratio=F(m*N)/delta;L0=max(0,ratio.numerator.bit_length()-ratio.denominator.bit_length())
    if (1<<L0)*ratio.denominator<ratio.numerator:L0+=1
    L=m+L0;S=1<<b;rows=[];radii=[]
    for row in c:
        k=sum(row);rows.append(tuple(F(x,k) if k else F(1,m) for x in row))
        if m==1:radii.append(F(0));continue
        if not k:radii.append(F(1));continue
        z=F(7*L*S*S,20*k);r=isqrt(z.numerator//z.denominator)
        if r*r*z.denominator<z.numerator:r+=1
        radii.append(min(F(1),F(r,S)))
    tv=lambda a,z:sum(abs(x-y) for x,y in zip(a,z))/2
    tau=upper=F(0)
    for i in range(m):
        for j in range(i):
            v=tv(rows[i],rows[j]);tau=max(tau,v);upper=max(upper,min(F(1),v+radii[i]+radii[j]))
    error=entropy=None
    if stationary_counts is not None:
        counts=tuple(_nat(x,0,(1<<256)-1) for x in islice(iter(stationary_counts),m+1))
        if len(counts)!=m or not sum(counts):raise ValueError('invalid stationary candidate')
        mu=tuple(F(x,sum(counts)) for x in counts);res=tv(mu,tuple(sum(mu[i]*rows[i][j] for i in range(m)) for j in range(m)))
        # Two distinct perturbation bounds, take the minimum when denominators >0.
        error=F(1)
        if tau<1:error=min(error,(res+max(radii))/(1-tau))
        if upper<1:error=min(error,(res+sum(x*y for x,y in zip(mu,radii)))/(1-upper))
        from .stage71_consolidated_dev import shannon_entropy_counts_dev
        h=shannon_entropy_counts_dev(counts,bits=b,max_categories=m,max_workspace_bytes=max_workspace_bytes)
        limit=Interval.point(m,b).log2()
        if m==1:entropy=Interval.point(0,b)
        elif error>=1-F(1,m):entropy=Interval(0,limit.hi,b)
        else:
            e=Interval.point(0,b)
            for x in (error,1-error):
                if x:e+=Interval.point(x,b)*Interval.point(1/x,b).log2()
            e+=Interval.point(error,b)*Interval.point(m-1,b).log2()
            entropy=Interval(max(0,h.lo-e.hi),min(limit.hi,h.hi+e.hi),b)
    return MarkovTransitionConfidenceDEVResult(tuple(map(tuple,c)),tuple(rows),tuple(radii),upper,1-delta,error,entropy)
