"""One-phase semi-infinite Stefan melting, exact similarity family, DEV.
Temperature scale has capacity normalized to one. No general free-boundary
stability or existence claim outside the specified similarity family.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from .core import Interval
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational

@dataclass(frozen=True, slots=True)
class StefanSimilarityDEVResult:
    status: str
    similarity_parameter: Interval
    interface_position: Interval
    temperatures: tuple
    bisections: int


def _dawson_positive(x,b):
    # D(x)=exp(x*x)*integral_0^x exp(-r*r) dr,
    # D'=1+2*x*D; coefficients are positive.
    if not 0<=x<=4:raise ValueError('similarity series domain')
    X=Interval.point(x,b);xx=X.square();term=X;total=term
    for k in range(1,257):
        nxt=term*xx*2/(2*k+1)
        ratio=2*x*x/F(2*k+1)
        if ratio<=F(1,2) and nxt.hi<=1<<16:
            return total+Interval.bounds(0,nxt.upper/(1-ratio),b)
        total+=nxt;term=nxt
    raise ArithmeticError('similarity series cap')


def _integral_point(x,b):
    if x==0:return Interval.point(0,b)
    X=Interval.point(x,b)
    return _dawson_positive(x,b)*(-X.square()).exp()


def _direct_integral(x,b):
    # Independent alternating Taylor expansion of exp(-r*r), integrated.
    # Taylor's signed remainder is bounded by first omitted term even when
    # the initial terms increase; stop once the omitted term is small.
    if not 0<=x<=4:raise ValueError('similarity series domain')
    X=Interval.point(x,b);xx=X.square();term=X;total=term
    for k in range(1,257):
        term=term*xx*(2*k-1)/(k*(2*k+1))
        if k>=32 and term.hi<=1<<16:
            tail=Interval.bounds(-term.upper,0,b) if k%2 else Interval.bounds(0,term.upper,b)
            return total+tail
        total=total-term if k%2 else total+term
    raise ArithmeticError('independent similarity series cap')


def _stefan_controls(hot,melt,latent):
    hot,melt,latent=map(_rational,(hot,melt,latent))
    if hot<=melt or latent<=0:raise ValueError('hot > melt and positive latent heat required')
    ste=(hot-melt)/latent
    if not F(1,1<<40)<=ste<=10**6:raise ValueError('Stefan number outside admitted range [2^-40, 10^6]')
    return hot,melt,latent,ste


def verify_one_phase_stefan_bracket_dev(hot,melt,latent,bracket):
    """Independently replay the monotone scalar root bracket, not a general PDE verifier."""
    _,_,_,ste=_stefan_controls(hot,melt,latent)
    if not isinstance(bracket,Interval) or not 32<=bracket.bits<=256:return False
    lo,hi=bracket.lower,bracket.upper
    if not 0<=lo<=hi<=4:return False
    b=bracket.bits+96
    def g(x):
        X=Interval.point(x,b)
        return 2*X*X.square().exp()*_direct_integral(x,b)
    return g(lo).upper<=ste<=g(hi).lower


def solve_one_phase_stefan_dev(hot,melt,latent,diffusivity,time,positions,*,bits=128,max_bisections=512,max_workspace_bytes=_CAP):
    """Certified Neumann similarity root on x>=0, t>0, solid initially at Tm.
    hot,melt,latent in capacity-normalized temperature units, a in length^2/time.
    Root solves G(lambda)=2*lambda*exp(lambda^2)*int_0^lambda exp(-r^2)dr=Ste.
    Liquid x<s=2*lambda*sqrt(a*t); solid T=Tm. No kinetic undercooling,
    source, variable coefficients or finite outer boundary. LIMIT may retain a
    valid bracket if the requested absolute root width cannot be attained.
    Logical workspace guard excludes caller-owned inputs and interpreter overhead.
    """
    hot,melt,latent,ste=_stefan_controls(hot,melt,latent)
    a,t=map(_rational,(diffusivity,time));b=_nat(bits,32,256);lim=_nat(max_bisections,1,512);n=_nat(len(positions),0,4096)
    if a<=0 or t<=0:raise ValueError('positive diffusivity and time required')
    if not F(1,1<<80)<=a*t<=1<<80:raise ValueError('diffusivity-time product outside admitted scale')
    _guard(max_workspace_bytes,65536+4096*n)
    w=b+64;lo=F(0);hi=F(4);steps=0
    def g(x):return 2*Interval.point(x,w)*_dawson_positive(x,w)
    if g(hi).lower<ste:raise ArithmeticError('upper root bracket not established')
    tol=F(1,1<<b)
    while hi-lo>tol and steps<lim:
        mid=(lo+hi)/2;v=g(mid);steps+=1
        if v.upper<=ste:lo=mid
        elif v.lower>=ste:hi=mid
        else:break
    # Round the root bracket before independent replay. For very short
    # iteration budgets the lower bound can still be zero; use [Tm,hot].
    root=Interval.bounds(lo,hi,b)
    if not verify_one_phase_stefan_bracket_dev(hot,melt,latent,root):
        raise ArithmeticError('independent root bracket replay failed')
    length=2*Interval.point(a*t,w).sqrt();front=length*Interval.bounds(lo,hi,w)
    denom=_integral_point(lo,w) if lo else Interval.point(0,w)
    denhi=_integral_point(hi,w)
    out=[]
    for xx in positions:
        if len(out)>=n:raise ValueError('position count mismatch')
        x=_rational(xx)
        if x<0:raise ValueError('positions must be nonnegative')
        if not x:temp=Interval.point(hot,b)
        elif x>=front.upper:temp=Interval.point(melt,b)
        elif denom.lower<=0:temp=Interval.bounds(melt,hot,b)
        else:
            eta=Interval.point(x,w)/length
            # Monotone I; clip to melt if the point may lie in the solid.
            lower=F(0) if eta.upper>=lo else max(F(0),1-(_integral_point(eta.upper,w)/denom).upper)
            upper=F(0) if eta.lower>=hi else min(F(1),1-(_integral_point(max(F(0),eta.lower),w)/denhi).lower)
            temp=Interval.bounds(melt+(hot-melt)*max(F(0),lower),melt+(hot-melt)*max(F(0),upper),b)
        out.append(temp)
    if len(out)!=n:raise ValueError('position count mismatch')
    return StefanSimilarityDEVResult('CERTIFIED' if root.width<=tol else 'LIMIT',root,Interval.bounds(front.lower,front.upper,b),tuple(out),steps)
