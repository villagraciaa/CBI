"""Exact two-phase planar Stefan comparison barriers on a finite interval.
Conditional on a compatible classical solution with phase temperature signs.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from .core import Interval
from .combinatorial_dev import _nat, _guard, _CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_residual_dev import _grid, _precision, _combine, _product, _derivative, _eval
from .stage71_stefan_barriers_dev import _bounded, _col, _restrict, _minimum


@dataclass(frozen=True, slots=True)
class TwoPhaseStefanBarrierDEVResult:
    status: str
    final_front: Interval
    final_temperatures: tuple
    heat_margins: tuple
    flux_margins: tuple
    initial_front_gaps: tuple


def certify_two_phase_stefan_barriers_dev(lower_front, lower_liquid, lower_solid,
        upper_front, upper_liquid, upper_solid, *, length, initial_front,
        initial_liquid, initial_solid, left_boundary, right_boundary,
        liquid_source_constant, liquid_source_linear, solid_source_constant,
        solid_source_linear, liquid_diffusivity, solid_diffusivity,
        latent_heat, duration, positions=(), melting_temperature=0, bits=128,
        max_work=10_000_000, max_workspace_bytes=_CAP):
    """Certify a conditional enclosure of a finite-interval two-phase problem.

    Signed excess temperatures: liquid >=0, solid <=0. Equal normalized
    volumetric heat capacities, positive constant diffusivities a_l,a_s.
    L*s'=-a_l*u_l,x+a_s*u_s,x; each phase has affine spatial source.
    Bernstein time tau=t/T. Spatial q=x/S (liquid), q=(D-x)/(D-S)
    (solid): both q=0 at fixed boundary and q=1 at interface. Initial
    profiles use same orientation. All controls degree <=4, exact rational.
    Strict initial front gaps and strict signed flux residuals preclude first
    contact via the parabolic maximum principle on each overlap domain.
    No existence/uniqueness claim. Work/workspace guards are logical only.
    """
    n=_nat(len(positions),0,4096); b=_nat(bits,32,256)
    if 1_000_000+2000*n>_nat(max_work,1):raise ValueError('two phase barrier work admission')
    _guard(max_workspace_bytes,24_000_000+8192*n)
    D,s0,al,ar,L,T,tm=map(_rational,(length,initial_front,liquid_diffusivity,solid_diffusivity,latent_heat,duration,melting_temperature))
    if not 0<s0<D or min(al,ar,L,T)<=0:raise ValueError('invalid physical controls')
    ul,ur,gl,gr,fl0,fl1,fr0,fr1=map(_bounded,(initial_liquid,initial_solid,left_boundary,right_boundary,liquid_source_constant,liquid_source_linear,solid_source_constant,solid_source_linear))
    if min(ul)<0 or max(ur)>0 or min(gl)<0 or max(gr)>0 or ul[-1]!=0 or ur[-1]!=0 or ul[0]!=gl[0] or ur[0]!=gr[0]:raise ValueError('incompatible phase data')
    fronts=tuple(map(_bounded,(lower_front,upper_front)))
    gaps=(s0-fronts[0][0],fronts[1][0]-s0)
    if min(gaps)<=0 or _minimum(_combine(((1,_col(fronts[1])),(-1,_col(fronts[0])))))<=0:raise ValueError('strict front nesting required')
    heat=[];flux=[];temps=[]
    for sign,S,vl,vr in ((-1,fronts[0],lower_liquid,lower_solid),(1,fronts[1],upper_liquid,upper_solid)):
        if min(S)<=0 or max(S)>=D:raise ValueError('front outside finite domain')
        W=tuple(D-x for x in S); s=_col(S);w=_col(W);ds=_derivative(s,0)
        vs=tuple(map(_grid,(vl,vr)))
        vqs=[];hm=[]
        for phase,(v,B,u0,g,f0,f1,a,B0) in enumerate(zip(vs,(S,W),(ul,ur),(gl,gr),(fl0,fr0),(fl1,fr1),(al,ar),(s0,D-s0))):
            _precision(v)
            if max(len(v),len(v[0]))>5:raise ValueError('barrier degree limit 4')
            if any(r[-1]!=0 for r in v) or (min(min(r) for r in v)<0 if phase==0 else max(max(r) for r in v)>0):raise ValueError('invalid signed phase temperature')
            if _minimum(_combine(((sign,(tuple(r[0] for r in v),)),(-sign,(g,)))))<0:raise ValueError('boundary ordering failed')
            # Restrict the longer initial phase to its overlap with the shorter.
            if B[0]<=B0: cand,actual=v[0],_restrict(u0,B[0]/B0)
            else: cand,actual=_restrict(v[0],B0/B[0]),u0
            if _minimum(_combine(((sign,(cand,)),(-sign,(actual,)))))<0:raise ValueError('initial temperature ordering failed')
            z=_col(B);dz=_derivative(z,0);q=((F(0),F(1)),);vq=_derivative(v,1)
            x=_product(z,q)
            if phase:x=_combine(((D,((F(1),),)),(-1,x)))
            f=_combine(((1,_col(f0)),(1,_product(_col(f1),x))))
            temporal=_combine(((1,_derivative(v,0)),(-T,f)))
            r=_combine(((sign,_product(_product(z,z),temporal)),(-sign,_product(_product(_product(z,dz),q),vq)),(-sign*T*a,_derivative(vq,1))))
            margin=_minimum(r)
            if margin<0:raise ValueError('heat barrier inequality failed')
            hm.append(margin);vqs.append(_col(tuple(row[-1] for row in vq)))
        j=_combine(((sign*L,_product(_product(s,w),ds)),(sign*T*al,_product(w,vqs[0])),(sign*T*ar,_product(s,vqs[1]))))
        fm=_minimum(j)
        if fm<=0:raise ValueError('strict Stefan jump inequality failed')
        heat.append(tuple(hm));flux.append(fm);temps.append(vs)
    out=[]
    for x in positions:
        if len(out)>=n:raise ValueError('position count mismatch')
        x=_rational(x)
        if not 0<=x<=D:raise ValueError('position outside finite domain')
        vals=[]
        for S,(vl,vr) in zip(fronts,temps):
            f=S[-1];vals.append(tm+(_eval(vl[-1],x/f) if x<=f else _eval(vr[-1],(D-x)/(D-f))))
        if vals[0]>vals[1]:raise ValueError('inconsistent final temperature ordering')
        out.append(Interval.bounds(*vals,b))
    if len(out)!=n:raise ValueError('position count mismatch')
    return TwoPhaseStefanBarrierDEVResult('CONDITIONAL_ENCLOSURE',Interval.bounds(fronts[0][-1],fronts[1][-1],b),tuple(out),tuple(heat),tuple(flux),gaps)


def verify_two_phase_stefan_barriers_dev(result,*args,**kwargs):
    """Replay exact coefficient inequalities, without trusting result fields."""
    if type(result) is not TwoPhaseStefanBarrierDEVResult:return False
    try:return result==certify_two_phase_stefan_barriers_dev(*args,**kwargs)
    except (ValueError,TypeError,ArithmeticError,MemoryError):return False
