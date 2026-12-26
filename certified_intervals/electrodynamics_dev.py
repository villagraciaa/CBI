"""Stage 71B: periodic homogeneous Maxwell Yee step and Boris pusher.
FP64 CPU/GPU candidates; independent exact rational point-data replay.
No continuum discretization, PIC coupling or runtime certification claim.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, prod
from operator import index
from .hamiltonian_md_dev import _backend, _finite
from .core import Interval


def _q(x):
    if hasattr(x, 'item'):
        x=x.item()
    if isinstance(x, bool): raise ValueError('boolean is not physical data')
    q=Fraction(x)
    if max(q.numerator.bit_length(),q.denominator.bit_length())>4096:
        raise ValueError('rational input bit cap')
    return q


def _controls(dt, inverse_spacing, epsilon, mu):
    h=_q(dt); s=tuple(_q(x) for x in inverse_spacing); e=_q(epsilon); m=_q(mu)
    if len(s)!=3 or min(s)<=0 or min(h,e,m)<=0: raise ValueError('positive step, material and three inverse spacings required')
    cfl=h*h*sum(x*x for x in s)/(e*m)
    if cfl>=1: raise ValueError('strict Yee CFL bound required')
    return h,s,e,m,cfl


def _shape(a, cap):
    if len(a.shape)!=4 or a.shape[0]!=3 or min(a.shape[1:])<1:
        raise ValueError('field shape must be (3,nx,ny,nz)')
    if prod(a.shape[1:])>index(cap): raise MemoryError('Maxwell cell cap')
    return a.shape


def _fp(x,xp,shape=None):
    a=xp.asarray(x)
    if xp.iscomplexobj(a): raise ValueError('real input required')
    if shape is not None and a.shape!=shape: raise ValueError('shape mismatch')
    return _finite(xp.asarray(a,dtype=xp.float64),xp)


def _points(x,np,shape=None):
    if hasattr(x,'__cuda_array_interface__'): raise ValueError('explicit host proof data required')
    a=np.asarray(x,dtype=object)
    if shape is not None and a.shape!=shape: raise ValueError('shape mismatch')
    return np.array([_q(v) for v in a.flat],dtype=object).reshape(a.shape)


def _diff(a,j,s,forward,xp):
    return s[j]*(xp.roll(a,-1,axis=j)-a if forward else a-xp.roll(a,1,axis=j))


def _curl(a,s,forward,xp):
    return xp.stack([_diff(a[k],j,s,forward,xp)-_diff(a[j],k,s,forward,xp)
                     for j,k in ((1,2),(2,0),(0,1))])


def _div(a,s,forward,xp):
    return sum(_diff(a[j],j,s,forward,xp) for j in range(3))


@dataclass(frozen=True,slots=True)
class MaxwellStepDEVResult:
    electric: object
    magnetic: object
    cfl_squared: float
    status: str='DEV_MAXWELL_CANDIDATE_PENDING'
    verification_certified: bool=False


@dataclass(frozen=True,slots=True)
class MaxwellProofDEVResult:
    electric_error_upper: Fraction
    magnetic_error_upper: Fraction
    cfl_squared: Fraction
    magnetic_divergence_initial: Fraction
    magnetic_divergence_candidate: Fraction
    electric_gauss_initial: Fraction | None
    electric_gauss_candidate: Fraction | None
    continuity_residual: Fraction | None
    exact_discrete_energy_balance: Fraction
    candidate_energy_balance: Fraction
    status: str='DEV_MAXWELL_PROOF_PENDING'
    verification_certified: bool=False


def maxwell_yee_step_dev(electric,magnetic,*,dt,inverse_spacing,epsilon=1,mu=1,current=None,
                         backend='cpu',gpu_device=None,max_cells=1_000_000):
    """E at integer time, B at previous half time; J at half time.
    E edge and B face components on periodic uniform Cartesian lattice.
    Homogeneous positive scalar epsilon,mu; mutually adjoint discrete curls.
    Returns backend arrays; input arrays not modified.
    """
    xp=_backend(backend,gpu_device)
    E=_fp(electric,xp); shape=_shape(E,max_cells); B=_fp(magnetic,xp,shape)
    J=xp.zeros_like(E) if current is None else _fp(current,xp,shape)
    # Candidate arithmetic uses binary64 controls, so check those exact values too.
    h,s,e,m,_=_controls(dt,inverse_spacing,epsilon,mu)
    h,s,e,m=float(h),tuple(map(float,s)),float(e),float(m)
    _,_,_,_,cfl=_controls(h,s,e,m)
    B1=_finite(B-h*_curl(E,s,True,xp),xp)
    E1=_finite(E+(h/e)*(_curl(B1,s,False,xp)/m-J),xp)
    return MaxwellStepDEVResult(E1,B1,float(cfl))


def verify_maxwell_yee_step_dev(electric,magnetic,candidate_electric,candidate_magnetic,*,dt,
                                inverse_spacing,epsilon=1,mu=1,current=None,
                                charge_initial=None,charge_final=None,max_cells=16384):
    """Exact rational replay on finite host POINT data (binary64 exact or rational).
    Candidate is checked against exact discrete map, not continuum Maxwell.
    Gauss residuals reported, never projected or inferred to be zero.
    Energy is the staggered modified invariant, including source work.
    """
    import numpy as np
    h,s,e,m,cfl=_controls(dt,inverse_spacing,epsilon,mu)
    raw=np.asarray(electric,dtype=object); shape=_shape(raw,max_cells)
    E=_points(raw,np,shape); B=_points(magnetic,np,shape)
    Ec=_points(candidate_electric,np,shape); Bc=_points(candidate_magnetic,np,shape)
    J=np.full(shape,Fraction(0),dtype=object) if current is None else _points(current,np,shape)
    B1=B-h*_curl(E,s,True,np); E1=E+(h/e)*(_curl(B1,s,False,np)/m-J)
    norm=lambda a:max(abs(v) for v in a.flat)
    volume=1/prod(s)
    def energy(X,Y):
        Ynext=Y-h*_curl(X,s,True,np)
        return volume*(e*sum((X*X).flat)+sum((Y*Ynext).flat)/m)/2
    H0=energy(E,B)
    def balance(X,Y):
        return energy(X,Y)-H0+volume*h*sum(((X+E)*J).flat)/2
    exact=balance(E1,B1)
    if exact!=0: raise ArithmeticError('exact discrete energy identity failed')
    if norm(_div(B1,s,True,np)-_div(B,s,True,np))!=0:
        raise ArithmeticError('exact magnetic divergence identity failed')
    if norm(e*_div(E1-E,s,False,np)+h*_div(J,s,False,np))!=0:
        raise ArithmeticError('exact electric divergence identity failed')
    g0=g1=continuity=None
    if (charge_initial is None)!=(charge_final is None): raise ValueError('both charge arrays required')
    if charge_initial is not None:
        r0=_points(charge_initial,np,shape[1:]); r1=_points(charge_final,np,shape[1:])
        g0=norm(e*_div(E,s,False,np)-r0); g1=norm(e*_div(Ec,s,False,np)-r1)
        continuity=norm(r1-r0+h*_div(J,s,False,np))
    return MaxwellProofDEVResult(norm(E1-Ec),norm(B1-Bc),cfl,norm(_div(B,s,True,np)),
            norm(_div(Bc,s,True,np)),g0,g1,continuity,exact,balance(Ec,Bc))


@dataclass(frozen=True,slots=True)
class BorisProofDEVResult:
    velocity_enclosure: tuple[tuple[Interval,...],...]
    velocity_error_upper: Fraction
    max_speed_squared_drift: Fraction
    pure_magnetic: bool
    status: str='DEV_BORIS_PROOF_PENDING'
    verification_certified: bool=False


def _cross(a,b,xp):
    return xp.stack((a[...,1]*b[...,2]-a[...,2]*b[...,1],
                     a[...,2]*b[...,0]-a[...,0]*b[...,2],
                     a[...,0]*b[...,1]-a[...,1]*b[...,0]),axis=-1)


def _boris(v,E,B,k,xp):
    vm=v+k*E; t=k*B
    s=2*t/(1+xp.sum(t*t,axis=-1,keepdims=True))
    return vm+_cross(vm+_cross(vm,t,xp),s,xp)+k*E


def boris_velocity_step_dev(velocity,electric,magnetic,*,dt,charge_to_mass,
                            backend='cpu',gpu_device=None,max_particles=1_000_000):
    """Nonrelativistic, externally sampled E,B, one staggered velocity update.
    Caller owns position drift, field interpolation and current deposition.
    """
    xp=_backend(backend,gpu_device); v=_fp(velocity,xp)
    if v.ndim!=2 or v.shape[1]!=3 or not 0<v.shape[0]<=index(max_particles): raise ValueError('invalid particle shape or cap')
    E=_fp(electric,xp,v.shape); B=_fp(magnetic,xp,v.shape)
    h=_q(dt); qm=_q(charge_to_mass)
    if h<=0: raise ValueError('positive time step required')
    k=float(h*qm/2)
    if not isfinite(k): raise ValueError('nonfinite kick')
    # Detect intermediate overflow rather than allowing an invalid zero rotation.
    vm=_finite(v+k*E,xp); t=_finite(k*B,xp)
    d=_finite(1+xp.sum(t*t,axis=-1,keepdims=True),xp)
    s=_finite(2*t/d,xp); w=_finite(vm+_cross(vm,t,xp),xp)
    return _finite(vm+_cross(w,s,xp)+k*E,xp)


def verify_boris_velocity_step_dev(velocity,electric,magnetic,candidate,*,dt,charge_to_mass,
                                   bits=128,max_particles=16384):
    """Rational replay, outward enclosure via existing Interval.point.
    Pure magnetic exact map preserves speed; drift reported for candidate.
    """
    import numpy as np
    raw=np.asarray(velocity,dtype=object)
    if raw.ndim!=2 or raw.shape[1]!=3 or not 0<raw.shape[0]<=index(max_particles): raise ValueError('invalid particle shape or cap')
    v=_points(raw,np); E=_points(electric,np,v.shape); B=_points(magnetic,np,v.shape); c=_points(candidate,np,v.shape)
    h=_q(dt); qm=_q(charge_to_mass)
    if h<=0: raise ValueError('positive time step required')
    out=_boris(v,E,B,h*qm/2,np); pure=all(x==0 for x in E.flat)
    if pure and any(x!=0 for x in np.sum(out*out-v*v,axis=-1)): raise ArithmeticError('exact magnetic speed identity failed')
    return BorisProofDEVResult(tuple(tuple(Interval.point(x,bits) for x in row) for row in out),
        max(abs(x) for x in (out-c).flat),max(abs(x) for x in np.sum(c*c-v*v,axis=-1)),pure)
