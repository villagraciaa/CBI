"""Conditional one-phase free-boundary enclosure by exact Bernstein barriers.
No claim of existence or arbitrary-data candidate generation. CPU DEV.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from .core import Interval
from .combinatorial_dev import _nat, _guard, _CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_residual_dev import (_row, _grid, _precision, _combine,
    _product, _derivative, _eval)


@dataclass(frozen=True, slots=True)
class StefanBarrierDEVResult:
    status: str
    final_front: Interval
    final_temperatures: tuple
    heat_margins: tuple
    flux_margins: tuple
    initial_front_gaps: tuple


def _col(row):
    return tuple((x,) for x in row)


def _bounded(row):
    a = _row(row)
    if len(a) > 5:
        raise ValueError('barrier degree limit 4')
    _precision((a,))
    return a


def _restrict(row, end):
    # Left segment of a Bernstein polynomial, reparameterized to [0,1].
    if not 0 <= end <= 1:
        raise ValueError('restriction outside interval')
    out = [row[0]]
    while len(row) > 1:
        row = tuple((1-end)*x+end*y for x,y in zip(row,row[1:]))
        out.append(row[0])
    return tuple(out)


def _minimum(grid):
    return min(min(row) for row in grid)


def certify_stefan_barriers_dev(lower_front, lower_temperature,
        upper_front, upper_temperature, *, initial_front, initial_temperature,
        boundary_temperature, source_constant, source_linear, diffusivity,
        latent_heat, duration, positions=(), melting_temperature=0, bits=128,
        max_work=2_000_000, max_workspace_bytes=_CAP):
    """Enclose any compatible classical one-phase solution with excess u>=0.

    Physical PDE u_t=a*u_xx+f0(t)+x*f1(t), 0<x<s(t), u(0,t)=g(t),
    u(s(t),t)=0, L*s'=-a*u_x(s(t),t). Solid is at melting temperature.
    All temperatures supplied are excess above melt. Front, boundary and
    source controls are Bernstein in tau=t/duration; temperature candidates
    are tensor Bernstein in (tau,q=x/s_barrier(tau)). Initial temperature is
    Bernstein in x/initial_front. Positive initial nesting and strict speed
    inequalities exclude first contact; no monotonic front assumption needed.
    Exact rational degree <=4 inputs. Sufficient coefficient-sign tests only;
    failure to certify does not disprove a physical solution. Final positions
    are physical x>=0, returned temperatures include melting_temperature.
    Logical workspace/work admission, not actual RSS/bit complexity.
    """
    n=_nat(len(positions),0,4096); b=_nat(bits,32,256)
    if 500_000+1000*n>_nat(max_work,1):
        raise ValueError('Stefan barrier work admission')
    _guard(max_workspace_bytes, 12_000_000+4096*n)
    s0,a,L,T,tm=map(_rational,(initial_front,diffusivity,latent_heat,duration,melting_temperature))
    if min(s0,a,L,T)<=0:
        raise ValueError('positive front, diffusivity, latent heat and duration required')
    u0,g,f0,f1=map(_bounded,(initial_temperature,boundary_temperature,source_constant,source_linear))
    if min(u0)<0 or min(g)<0 or u0[-1]!=0 or u0[0]!=g[0]:
        raise ValueError('initial and boundary data must be compatible and nonnegative')
    fronts=tuple(map(_bounded,(lower_front,upper_front)))
    gaps=(s0-fronts[0][0],fronts[1][0]-s0)
    if min(gaps)<=0:
        raise ValueError('strict initial front nesting required')
    if _minimum(_combine(((1,_col(fronts[1])),(-1,_col(fronts[0])))))<=0:
        raise ValueError('strict front separation controls required')
    temps=[];heat=[];flux=[]
    for sign,S,v in zip((-1,1),fronts,(lower_temperature,upper_temperature)):
        if min(S)<=0:raise ValueError('positive front controls required')
        v=_grid(v);_precision(v)
        if max(len(v),len(v[0]))>5:raise ValueError('barrier degree limit 4')
        if _minimum(v)<0 or any(r[-1]!=0 for r in v):
            raise ValueError('nonnegative barrier with zero melting trace required')
        left=_combine(((sign,(tuple(r[0] for r in v),)),(-sign,(g,))))
        if _minimum(left)<0:raise ValueError('boundary barrier inequality failed')
        if sign==-1:
            initial=_combine(((1,(_restrict(u0,S[0]/s0),)),(-1,(v[0],))))
        else:
            initial=_combine(((1,(_restrict(v[0],s0/S[0]),)),(-1,(u0,))))
        if _minimum(initial)<0:raise ValueError('initial temperature inequality failed')
        s=_col(S);ds=_derivative(s,0);q=((F(0),F(1)),);vq=_derivative(v,1)
        f=_combine(((1,_col(f0)),(1,_product(_product(_col(f1),s),q))))
        # Multiply physical residual by T*S^2 (>0).
        temporal=_combine(((1,_derivative(v,0)),(-T,f)))
        r=_combine(((sign,_product(_product(s,s),temporal)),
                    (-sign,_product(_product(_product(s,ds),q),vq)),
                    (-sign*T*a,_derivative(vq,1))))
        hm=_minimum(r)
        # Multiply Stefan residual by T*S (>0).
        j=_combine(((sign*L,_product(s,ds)),(sign*T*a,_col(tuple(row[-1] for row in vq)))))
        fm=_minimum(j)
        if hm<0:raise ValueError('heat barrier inequality failed')
        if fm<=0:raise ValueError('strict Stefan flux inequality failed')
        heat.append(hm);flux.append(fm);temps.append(v)
    out=[]
    for x in positions:
        if len(out)>=n:raise ValueError('position count mismatch')
        x=_rational(x)
        if x<0:raise ValueError('positions must be nonnegative')
        lo,hi=(tm+(_eval(v[-1],x/S[-1]) if x<S[-1] else 0) for S,v in zip(fronts,temps))
        if lo>hi:raise ValueError('inconsistent final temperature enclosure')
        out.append(Interval.bounds(lo,hi,b))
    if len(out)!=n:raise ValueError('position count mismatch')
    return StefanBarrierDEVResult('CONDITIONAL_ENCLOSURE',Interval.bounds(fronts[0][-1],fronts[1][-1],b),tuple(out),tuple(heat),tuple(flux),gaps)


def verify_stefan_barriers_dev(result,*args,**kwargs):
    """Replay exact barrier inequalities from original inputs, not result data."""
    if type(result) is not StefanBarrierDEVResult:return False
    try:return result==certify_stefan_barriers_dev(*args,**kwargs)
    except (ValueError,TypeError,ArithmeticError):return False
