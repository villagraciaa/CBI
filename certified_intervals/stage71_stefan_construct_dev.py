"""Bounded exact-rational candidate search for one-phase Stefan barriers.
The candidate family is intentionally restricted; only inherited comparison
certificate acceptance proves a conditional enclosure. CPU DEV.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import islice
from .combinatorial_dev import _nat, _guard, _CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_residual_dev import _combine, _derivative, _product, _elevate
from .stage71_stefan_barriers_dev import (_bounded, _col,
    certify_stefan_barriers_dev, verify_stefan_barriers_dev, StefanBarrierDEVResult)


@dataclass(frozen=True, slots=True)
class StefanConstructionDEVResult:
    status: str
    trials: int
    barriers: tuple
    certificate: StefanBarrierDEVResult | None


def _candidate(s0,v0,v1,g0,g1,h,d,e,sign):
    # S(tau) = s0 + v0*tau + v1*tau**2/2 + sign*(d+e*tau).
    S=(s0+sign*d,s0+sign*d+(v0+sign*e)/2,
       s0+v0+v1/2+sign*(d+e))
    g=_col((g0,g0+g1));s=_col(S)
    b=_product(g,s);c=_product(s,s)
    # V = g*S*(1-q) + h*S**2*(1-q)**2, space degree 2.
    z=_combine(((1,b),(h,c)));mid=_elevate(b,4,0)
    return S,tuple((r[0],m[0]/2,F(0)) for r,m in zip(z,mid))


def construct_stefan_barriers_dev(*, initial_front, initial_temperature,
        boundary_temperature, source_constant, source_linear, diffusivity,
        latent_heat, duration, positions=(), melting_temperature=0, bits=128,
        max_trials=64, refinement_bits=10, max_work=64_000_000,
        max_workspace_bytes=_CAP):
    """Search a restricted quadratic-in-distance family from problem data.

    Exact rational inputs, degree <=4 in Bernstein form. Positive initial
    gradient g0 and nonnegative constant curvature h required; elevated
    quadratic initial profiles are supported. No exact solution is needed.
    Search uses source-linear value at t=0 to infer a linear gradient history,
    plus a constant-gradient fallback. Initial nesting and speed offsets are
    rational. Every accepted pair passes the original global Bernstein test.
    No certificate on unsupported family, exhausted budget or failed search.
    All work charges are logical admissions, not bit complexity or RSS.
    """
    n=_nat(len(positions),0,4096);b=_nat(bits,32,256)
    cap=_nat(max_workspace_bytes,1); _guard(cap,13_000_000+8192*n)
    limit=_nat(max_trials,1,128);r=_nat(refinement_bits,3,20)
    cost=510_000+1000*n;limit=min(limit,_nat(max_work,1)//cost)
    s0,a,L,T,tm=map(_rational,(initial_front,diffusivity,latent_heat,duration,melting_temperature))
    if min(s0,a,L,T)<=0:raise ValueError('positive physical parameters required')
    u0,g,f0,f1=map(_bounded,(initial_temperature,boundary_temperature,source_constant,source_linear))
    if min(u0)<0 or min(g)<0 or u0[-1]!=0 or u0[0]!=g[0]:
        raise ValueError('incompatible initial or boundary controls')
    pts=tuple(map(_rational,islice(iter(positions),n+1)))
    if len(pts)!=n or any(x<0 for x in pts):raise ValueError('invalid positions')
    kw=dict(initial_front=s0,initial_temperature=u0,boundary_temperature=g,
            source_constant=f0,source_linear=f1,diffusivity=a,latent_heat=L,
            duration=T,positions=pts,melting_temperature=tm,bits=b,
            max_work=cost,max_workspace_bytes=cap-1_000_000-4096*n)
    if limit==0:return StefanConstructionDEVResult('LIMIT',0,(),None)
    du=_derivative((u0,),1);ddu=_derivative(du,1)
    g0=-du[0][-1]/s0;h=ddu[0][-1]/(2*s0*s0)
    model=((g0*s0+h*s0*s0,g0*s0/2,F(0)),)
    if g0<=0 or h<0 or any(_combine(((1,(u0,)),(-1,model)))[0]):
        return StefanConstructionDEVResult('UNSUPPORTED',0,(),None)
    v0=a*T*g0/L
    inferred=-T*f1[0]-2*h*v0
    slopes=tuple(dict.fromkeys(x for x in (inferred,F(0)) if g0+x>=0))
    dmin=s0/(1<<r);emin=v0/(1<<r)
    trials=0;seen=set();best=None;best_params=None
    def try_pair(p):
        nonlocal trials,best,best_params
        if p in seen or trials>=limit:return False
        seen.add(p);trials+=1
        g1,dm,em,dp,ep=p;v1=a*T*g1/L
        try:
            sm,vm=_candidate(s0,v0,v1,g0,g1,h,dm,em,-1)
            sp,vp=_candidate(s0,v0,v1,g0,g1,h,dp,ep,1)
            args=(sm,vm,sp,vp)
            cert=certify_stefan_barriers_dev(*args,**kw)
        except (ValueError,ArithmeticError):
            return False
        width=sp[-1]-sm[-1]
        if best is None or width<best[0]:
            best=(width,args,cert);best_params=p;return True
        return False
    # First try minimum offsets; exact manufactured families can close here.
    for slope in slopes:
        if try_pair((slope,dmin,emin,dmin,emin)):
            return StefanConstructionDEVResult('CONDITIONAL_ENCLOSURE',trials,best[1],best[2])
    # Coarse, deterministic asymmetric search. Larger offsets are not assumed
    # monotone-feasible; every proposed pair is checked independently.
    for gap in (s0/8,s0/4,s0/2):
        for em,ep in ((3*v0/4,v0),(v0/2,v0/2),(v0,v0)):
            for slope in slopes:
                try_pair((slope,gap,em,gap,ep))
            if best is not None or trials>=limit:break
        if best is not None or trials>=limit:break
    # Greedy coordinate refinement; no monotonicity or optimality claim.
    if best is not None:
        while trials<limit:
            improved=False
            for j,floor in ((1,dmin),(2,emin),(3,dmin),(4,emin)):
                p=list(best_params);p[j]=max(floor,p[j]/2)
                improved=try_pair(tuple(p)) or improved
            if not improved:break
        return StefanConstructionDEVResult('CONDITIONAL_ENCLOSURE',trials,best[1],best[2])
    return StefanConstructionDEVResult('LIMIT' if trials>=limit else 'NO_CERTIFICATE',trials,(),None)


def verify_constructed_stefan_barriers_dev(result, **problem):
    """Replay successful supplied barriers, not the heuristic search history.
    Trial counts are diagnostics, not part of the mathematical certificate.
    Accepts original physical input keywords, not search-specific controls.
    """
    if type(result) is not StefanConstructionDEVResult or result.status!='CONDITIONAL_ENCLOSURE':return False
    if type(result.trials) is not int or not 1<=result.trials<=128 or type(result.barriers) is not tuple or len(result.barriers)!=4:return False
    # The construction admits up to 4096 positions, beyond the original
    # verifier default. Charge the full original replay budget explicitly.
    try:
        n=_nat(len(problem.get("positions",())),0,4096)
        problem.setdefault("max_work",500_000+1000*n)
        return verify_stefan_barriers_dev(result.certificate,*result.barriers,**problem)
    except (TypeError,ValueError,ArithmeticError,MemoryError):return False
