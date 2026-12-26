"""Restricted two-phase Stefan candidate construction; exact replay decides.
CPU DEV. No existence theorem, completeness or general optimization claim.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import islice
from .combinatorial_dev import _nat, _guard, _CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_residual_dev import _combine, _derivative, _product, _elevate
from .stage71_stefan_barriers_dev import _bounded, _col
from .stage71_two_phase_barriers_dev import (TwoPhaseStefanBarrierDEVResult,
    certify_two_phase_stefan_barriers_dev, verify_two_phase_stefan_barriers_dev)

@dataclass(frozen=True, slots=True)
class TwoPhaseStefanConstructionDEVResult:
    status: str
    trials: int
    barriers: tuple
    certificate: TwoPhaseStefanBarrierDEVResult | None


def _profile(S,g0,g1,h):
    b=_product(_col(S),_col((g0,g0+g1)))
    c=_product(_col(S),_col(S))
    z=_combine(((1,b),(h,c)));mid=_elevate(b,4,0)
    return tuple((r[0],m[0]/2,F(0)) for r,m in zip(z,mid))


def _initial(u,d):
    du=_derivative((u,),1);ddu=_derivative(du,1)
    g=-du[0][-1]/d;h=ddu[0][-1]/(2*d*d)
    expected=((g*d+h*d*d,g*d/2,F(0)),)
    return g,h,not any(_combine(((1,(u,)),(-1,expected)))[0])


def construct_two_phase_stefan_barriers_dev(*,length,initial_front,initial_liquid,
        initial_solid,left_boundary,right_boundary,liquid_source_constant,
        liquid_source_linear,solid_source_constant,solid_source_linear,
        liquid_diffusivity,solid_diffusivity,latent_heat,duration,positions=(),
        melting_temperature=0,bits=128,max_trials=128,refinement_bits=10,
        max_work=128_000_000,max_workspace_bytes=_CAP):
    """Infer quadratic front and phase profiles, test rational offset pairs.

    Bernstein controls as in the two-phase verifier. Both initial profiles
    must be quadratic in signed distance to interface, with nonnegative
    interface gradient magnitudes. Curvatures can have either sign. Trial
    budgets are logical admissions, not bit complexity or peak RSS. No
    certificate on unsupported family, exhausted search, or failed checks.
    """
    n=_nat(len(positions),0,4096);b=_nat(bits,32,256)
    cap=_nat(max_workspace_bytes,1);_guard(cap,26_000_000+12288*n)
    limit=_nat(max_trials,1,256);r=_nat(refinement_bits,3,20)
    cost=1_010_000+2000*n;limit=min(limit,_nat(max_work,1)//cost)
    D,s0,al,ar,L,T,tm=map(_rational,(length,initial_front,liquid_diffusivity,solid_diffusivity,latent_heat,duration,melting_temperature))
    if not 0<s0<D or min(al,ar,L,T)<=0:raise ValueError('invalid physical controls')
    ul,ur,gl,gr,fl0,fl1,fr0,fr1=map(_bounded,(initial_liquid,initial_solid,left_boundary,right_boundary,liquid_source_constant,liquid_source_linear,solid_source_constant,solid_source_linear))
    if min(ul)<0 or max(ur)>0 or min(gl)<0 or max(gr)>0 or ul[-1]!=0 or ur[-1]!=0 or ul[0]!=gl[0] or ur[0]!=gr[0]:raise ValueError('incompatible phase data')
    pts=tuple(map(_rational,islice(iter(positions),n+1)))
    if len(pts)!=n or any(not 0<=x<=D for x in pts):raise ValueError('invalid positions')
    kw=dict(length=D,initial_front=s0,initial_liquid=ul,initial_solid=ur,left_boundary=gl,right_boundary=gr,liquid_source_constant=fl0,liquid_source_linear=fl1,solid_source_constant=fr0,solid_source_linear=fr1,liquid_diffusivity=al,solid_diffusivity=ar,latent_heat=L,duration=T,positions=pts,melting_temperature=tm,bits=b,max_work=cost,max_workspace_bytes=cap-2_000_000-4096*n)
    if not limit:return TwoPhaseStefanConstructionDEVResult('LIMIT',0,(),None)
    g0,h,ok=_initial(ul,s0);j0,k,ok2=_initial(ur,s0-D)
    if not ok or not ok2 or min(g0,j0)<0:return TwoPhaseStefanConstructionDEVResult('UNSUPPORTED',0,(),None)
    v0=T*(al*g0-ar*j0)/L
    # Affine physical source coefficient = -(g_tau+2*h*S_tau)/T.
    slopes=tuple(dict.fromkeys(p for p in ((-T*fl1[0]-2*h*v0,-T*fr1[0]-2*k*v0),(F(0),F(0))) if g0+p[0]>=0 and j0+p[1]>=0))
    length_scale=min(s0,D-s0); speed_scale=max(abs(v0),T*(al*g0+ar*j0)/L,length_scale/16)
    dmin=length_scale/(1<<r);emin=speed_scale/(1<<r)
    seen=set();trials=0;best=None;best_params=None
    def trial(p):
        nonlocal trials,best,best_params
        if trials>=limit or p in seen:return False
        seen.add(p);trials+=1
        (g1,j1),dm,em,dp,ep=p;v1=T*(al*g1-ar*j1)/L
        def side(sign,d,e):
            S=(s0+sign*d,s0+sign*d+(v0+sign*e)/2,s0+v0+v1/2+sign*(d+e))
            if min(S)<=0 or max(S)>=D:raise ValueError('candidate front outside domain')
            return S,_profile(S,g0,g1,h),_profile(tuple(x-D for x in S),j0,j1,k)
        try:
            args=side(-1,dm,em)+side(1,dp,ep)
            cert=certify_two_phase_stefan_barriers_dev(*args,**kw)
        except (ValueError,ArithmeticError):return False
        width=args[3][-1]-args[0][-1]
        if best is None or width<best[0]:
            best=(width,args,cert);best_params=p;return True
        return False
    for slope in slopes:
        if trial((slope,dmin,emin,dmin,emin)):
            return TwoPhaseStefanConstructionDEVResult('CONDITIONAL_ENCLOSURE',trials,best[1],best[2])
    for gap in (length_scale/32,length_scale/16,length_scale/8,length_scale/4,length_scale/2):
        for e in (max(emin,abs(v0)),speed_scale/4,speed_scale/2,speed_scale):
            for slope in slopes:
                trial((slope,gap,e,gap,e))
            if best is not None or trials>=limit:break
        if best is not None or trials>=limit:break
    if best is not None:
        while trials<limit:
            improved=False
            for j,floor in ((1,dmin),(2,emin),(3,dmin),(4,emin)):
                p=list(best_params);p[j]=max(floor,p[j]/2)
                improved=trial(tuple(p)) or improved
            if not improved:break
        return TwoPhaseStefanConstructionDEVResult('CONDITIONAL_ENCLOSURE',trials,best[1],best[2])
    return TwoPhaseStefanConstructionDEVResult('LIMIT' if trials>=limit else 'NO_CERTIFICATE',trials,(),None)


def verify_constructed_two_phase_stefan_barriers_dev(result,**problem):
    """Replay physical certificate, not the heuristic search or trial count."""
    if type(result) is not TwoPhaseStefanConstructionDEVResult or result.status!='CONDITIONAL_ENCLOSURE':return False
    if type(result.trials) is not int or not 1<=result.trials<=256 or type(result.barriers) is not tuple or len(result.barriers)!=6:return False
    try:
        n=_nat(len(problem.get('positions',())),0,4096)
        problem.setdefault('max_work',1_000_000+2000*n)
        return verify_two_phase_stefan_barriers_dev(result.certificate,*result.barriers,**problem)
    except (TypeError,ValueError,ArithmeticError,MemoryError):return False
