"""Certified two-phase Neumann similarity family, not general free-boundary PDE."""
from fractions import Fraction as F
from .core import Interval,pi_interval
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_stefan_similarity_dev import (StefanSimilarityDEVResult,
    _dawson_positive,_integral_point,_direct_integral,_stefan_controls)


def _controls(hot,melt,cold,latent,liquid_diffusivity,solid_diffusivity):
    hot,melt,latent,ste=_stefan_controls(hot,melt,latent)
    cold,a,c=map(_rational,(cold,liquid_diffusivity,solid_diffusivity))
    if cold>melt or a<=0 or c<=0:raise ValueError('cold <= melt and positive diffusivities required')
    sub=(melt-cold)/latent
    if sub>10**6 or not F(1,16)<=c/a<=16:raise ValueError('subcooling or diffusivity ratio outside admitted range')
    return hot,melt,cold,latent,a,c,ste,sub


def _bounds_at(z,fn,b,*,decreasing=False):
    l,h=fn(z.lower,b),fn(z.upper,b)
    return Interval.bounds(h.lower,l.upper,b) if decreasing else Interval.bounds(l.lower,h.upper,b)


def _tail(x,b,integral):
    # Integral from x to infinity; beyond series domain use monotonic tail bound.
    p=pi_interval(b).sqrt()/2
    if x>4:
        return Interval.bounds(0,(p-integral(F(4),b)).upper,b)
    y=p-integral(x,b)
    return Interval.bounds(max(F(0),y.lower),y.upper,b)


def _value(x,b,ratio,sub,independent):
    if x==0:return Interval.point(0,b)
    X=Interval.point(x,b);mu=X/ratio
    if mu.upper>4:raise ValueError('solid similarity coordinate exceeds admitted root domain')
    integral=_direct_integral if independent else _integral_point
    D=X.square().exp()*integral(x,b) if independent else _dawson_positive(x,b)
    v=2*X*D
    if sub:
        tail=_bounds_at(mu,lambda x,b:_tail(x,b,integral),b,decreasing=True)
        if tail.lower<=0:raise ArithmeticError('positive solid tail not enclosed')
        v+=sub*ratio*D*(-mu.square()).exp()/tail
    return v


def verify_two_phase_stefan_bracket_dev(hot,melt,cold,latent,liquid_diffusivity,solid_diffusivity,bracket):
    """Independent alternating-series endpoint replay of monotone similarity equation."""
    *_,a,c,ste,sub=_controls(hot,melt,cold,latent,liquid_diffusivity,solid_diffusivity)
    if not isinstance(bracket,Interval) or not 32<=bracket.bits<=256:return False
    if not 0<=bracket.lower<=bracket.upper<=4:return False
    b=bracket.bits+112;ratio=Interval.point(c/a,b).sqrt()
    try:
        return (_value(bracket.lower,b,ratio,sub,True).upper<=ste<=
                _value(bracket.upper,b,ratio,sub,True).lower)
    except (ValueError,ArithmeticError):return False


def solve_two_phase_stefan_dev(hot,melt,cold,latent,liquid_diffusivity,solid_diffusivity,time,positions,*,bits=128,max_bisections=512,max_workspace_bytes=_CAP):
    """Capacity-normalized constant diffusivity semi-infinite melting; t>0.
    Both phases conduct, initial solid cold <= melt. CERTIFIED refers to
    absolute lambda bracket width 2^-bits, not temperature width. Solid
    similarity argument >4 uses a conservative monotonic Gaussian tail bound.
    """
    hot,melt,cold,latent,a,c,ste,sub=_controls(hot,melt,cold,latent,liquid_diffusivity,solid_diffusivity)
    t=_rational(time);b=_nat(bits,32,256);lim=_nat(max_bisections,1,512);n=_nat(len(positions),0,4096)
    if t<=0 or not all(F(1,1<<80)<=v*t<=1<<80 for v in (a,c)):raise ValueError('diffusivity-time scale')
    _guard(max_workspace_bytes,131072+4096*n)
    w=b+80;ratio=Interval.point(c/a,w).sqrt();lo=F(0)
    # Grid-aligned upper endpoint, with solid argument safely below 4.
    hi=min(F(4),F((F(399,100)*ratio.lower*(1<<b)).__floor__(),1<<b))
    if _value(hi,w,ratio,sub,False).lower<ste:raise ValueError('root outside admitted similarity domain')
    tol=F(1,1<<b);steps=0
    while hi-lo>tol and steps<lim:
        mid=F(((lo+hi)*(1<<b)/2).__floor__(),1<<b)
        if mid==lo:break
        v=_value(mid,w,ratio,sub,False);steps+=1
        if v.upper<=ste:lo=mid
        elif v.lower>=ste:hi=mid
        else:break
    root=Interval.bounds(lo,hi,b)
    if not verify_two_phase_stefan_bracket_dev(hot,melt,cold,latent,a,c,root):raise ArithmeticError('independent bracket replay failed')
    Ll=2*Interval.point(a*t,w).sqrt();Ls=2*Interval.point(c*t,w).sqrt()
    front=Ll*Interval.bounds(lo,hi,w)
    def temperature_at(x,lam):
        if x==0:return Interval.point(hot,w)
        f=Ll*Interval.point(lam,w)
        # Interface uncertainty from arithmetic: union the two phase bounds.
        values=[]
        if x<=f.upper:
            if not lam:values.append(Interval.bounds(melt,hot,w))
            else:
                eta=Interval.point(x,w)/Ll
                I=_bounds_at(Interval.bounds(min(eta.lower,lam),min(eta.upper,lam),w),_integral_point,w)
                den=_integral_point(lam,w)
                if den.lower<=0:values.append(Interval.bounds(melt,hot,w))
                else:
                    v=Interval.point(hot,w)-(hot-melt)*I/den
                    values.append(Interval.bounds(max(melt,v.lower),min(hot,v.upper),w))
        if x>=f.lower:
            if cold==melt:values.append(Interval.point(melt,w))
            else:
                mu=Interval.point(lam,w)/ratio
                eta=Interval.point(x,w)/Ls
                den=_bounds_at(mu,lambda x,b:_tail(x,b,_integral_point),w,decreasing=True)
                num=_bounds_at(eta,lambda x,b:_tail(x,b,_integral_point),w,decreasing=True)
                v=Interval.point(cold,w)+(melt-cold)*num/den
                values.append(Interval.bounds(max(cold,v.lower),min(melt,v.upper),w))
        return Interval.bounds(min(v.lower for v in values),max(v.upper for v in values),w)
    out=[]
    for xx in positions:
        if len(out)>=n:raise ValueError('position count mismatch')
        x=_rational(xx)
        if x<0:raise ValueError('positions must be nonnegative')
        # Temperature is pointwise nondecreasing with lambda in both phases.
        l,h=temperature_at(x,lo),temperature_at(x,hi)
        out.append(Interval.bounds(l.lower,h.upper,b))
    if len(out)!=n:raise ValueError('position count mismatch')
    return StefanSimilarityDEVResult('CERTIFIED' if root.width<=tol else 'LIMIT',root,Interval.bounds(front.lower,front.upper,b),tuple(out),steps)
