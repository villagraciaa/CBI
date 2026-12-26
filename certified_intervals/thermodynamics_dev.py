"""Stage 71D: single-component molar Helmholtz thermodynamics, CPU DEV only.
All energies per mole, v volume per mole, T absolute temperature. Consistent
caller units (e.g. J, m^3, mol, K). No global phase stability certificate.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as Q
from .core import Interval
from .calculus import DualInterval
from .sparse_solvers_dev import RealIntervalCSR, _iv
from .distributed_proofs_dev import distributed_sparse_krawczyk_dev


@dataclass(frozen=True, slots=True)
class VanDerWaalsHelmholtzDEV:
    """Constant molar cv; a=b=0 is ideal gas. Reference T0,v0 positive.
    f=-RT log((v-b)/v0)-cv*T log(T/T0)+cv*T-a/v.
    Parameters exact rational (binary floats interpreted exactly).
    """
    gas_constant: Q
    cv: Q
    a: Q = Q(0)
    b: Q = Q(0)
    temperature_reference: Q = Q(1)
    volume_reference: Q = Q(1)

    def __post_init__(self):
        for name in ('gas_constant','cv','a','b','temperature_reference','volume_reference'):
            object.__setattr__(self,name,Q(getattr(self,name)))
        if min(self.gas_constant,self.cv,self.temperature_reference,self.volume_reference)<=0 or min(self.a,self.b)<0:
            raise ValueError('positive R, cv, references; nonnegative a,b required')

    def _domain(self,T,v):
        t=T.value if isinstance(T,DualInterval) else T
        x=v.value if isinstance(v,DualInterval) else v
        if t.lower<=0 or x.lower<=self.b:raise ValueError('requires T>0 and v>b throughout box')

    def free_energy(self,T,v):
        self._domain(T,v)
        return -T*self.gas_constant*((v-self.b)/self.volume_reference).log()-T*self.cv*(T/self.temperature_reference).log()+T*self.cv-self.a/v

    def gradient(self,T,v):
        self._domain(T,v)
        # Both arguments are Interval, or both DualInterval during AD.
        return (-((v-self.b)/self.volume_reference).log()*self.gas_constant-(T/self.temperature_reference).log()*self.cv,
                -T*self.gas_constant/(v-self.b)+self.a/(v**2))

    def critical_point(self):
        if self.a<=0 or self.b<=0:raise ValueError('requires positive a,b')
        return (8*self.a/(27*self.gas_constant*self.b),3*self.b,self.a/(27*self.b**2))


@dataclass(frozen=True, slots=True)
class ThermodynamicStateDEVResult:
    helmholtz: Interval
    entropy: Interval
    pressure: Interval
    internal_energy: Interval
    enthalpy: Interval
    gibbs: Interval
    cv: Interval
    pressure_temperature: Interval
    pressure_volume: Interval
    maxwell_residual: Interval
    local_stability: str
    cp: Interval | None
    compressibility: Interval | None
    expansion: Interval | None
    status: str='DEV_THERMODYNAMIC_PROOF_PENDING'
    verification_certified: bool=False


def thermodynamic_state_dev(free_energy,gradient,T,v,*,bits=128):
    """Caller supplies C2 molar f and its consistent gradient (f_T,f_v).
    Both callbacks must be inclusion extensions, gradient also accepts duals.
    Maxwell residual is a consistency diagnostic, not a proof of equality.
    """
    T,v=_iv(T,bits),_iv(v,bits)
    if T.lo<=0 or v.lo<=0:raise ValueError('positive T and v required throughout box')
    zero=Interval.point(0,bits);one=Interval.point(1,bits)
    f=_iv(free_energy(T,v),bits);ft,fv=tuple(gradient(T,v));ft,fv=_iv(ft,bits),_iv(fv,bits)
    columns=[]
    for dt,dv in ((one,zero),(zero,one)):
        col=tuple(gradient(DualInterval(T,dt),DualInterval(v,dv)))
        if len(col)!=2 or any(not isinstance(x,DualInterval) or x.bits!=bits for x in col):
            raise ValueError('gradient must return two matching dual intervals')
        columns.append(tuple(x.derivative for x in col))
    ftt,fvt=columns[0];ftv,fvv=columns[1];maxwell=ftv-fvt
    if not maxwell.contains(0):raise ValueError('mixed derivative enclosures inconsistent')
    s,p=-ft,-fv;u=f+T*s;g=f+p*v;h=u+p*v;cv=-T*ftt;pt,pv=-fvt,-fvv
    stable='LOCALLY_STABLE' if cv.lo>0 and pv.hi<0 else ('LOCALLY_UNSTABLE' if cv.hi<0 or pv.lo>0 else 'INDETERMINATE')
    cp=kt=alpha=None
    if pv.hi<0:
        cp=cv-T*pt.square()/pv;kt=-1/(v*pv);alpha=-pt/(v*pv)
    return ThermodynamicStateDEVResult(f,s,p,u,h,g,cv,pt,pv,maxwell,stable,cp,kt,alpha)


@dataclass(frozen=True,slots=True)
class PhaseCoexistenceDEVResult:
    root_image: tuple[Interval,...] | None
    pressure: Interval | None
    latent_heat: Interval | None
    clapeyron_slope: Interval | None
    contraction_upper: Q | None
    local_root_conditions: bool
    locally_stable_branches: bool
    status: str='DEV_PHASE_PROOF_PENDING'
    verification_certified: bool=False
    global_phase_stability: bool=False


def verify_phase_coexistence_dev(free_energy,gradient,T,liquid,gas,*,bits=128):
    """At each T in box, conditional local common-tangent root in disjoint
    molar-volume boxes. Reuses sparse Krawczyk; no global minimization.
    C2 consistent f/gradient on open neighborhood of both boxes required.
    """
    T,l,g=_iv(T,bits),_iv(liquid,bits),_iv(gas,bits)
    if T.lo<=0 or l.lo<=0 or l.hi>=g.lo:raise ValueError('positive T and strictly separated positive volumes required')
    def state(v):return thermodynamic_state_dev(free_energy,gradient,T,v,bits=bits)
    sl,sg=state(l),state(g)
    def jac(x,y,sx,sy):
        return (sx.pressure_volume,-sy.pressure_volume,x*sx.pressure_volume,-y*sy.pressure_volume)
    # Match inherited Krawczyk grid midpoint exactly, including odd endpoints.
    lm=Interval((l.lo+l.hi)//2,(l.lo+l.hi)//2,bits);gm=Interval((g.lo+g.hi)//2,(g.lo+g.hi)//2,bits)
    ml,mg=state(lm),state(gm)
    J=RealIntervalCSR((0,2,4),(0,1,0,1),jac(l,g,sl,sg),bits)
    a,b,c,d=(x.midpoint for x in jac(lm,gm,ml,mg));det=a*d-b*c
    if det==0:raise ArithmeticError('midpoint Jacobian singular; local root not established')
    scale=1<<bits
    def point(x):
        n=(x*scale).__floor__();return Interval(n,n,bits)
    R=RealIntervalCSR((0,2,4),(0,1,0,1),tuple(point(x/det) for x in (d,-b,-c,a)),bits)
    result=distributed_sparse_krawczyk_dev(R,J,(ml.pressure-mg.pressure,ml.gibbs-mg.gibbs),(l,g),backend='cpu')
    ok=result.strict_inclusion and result.contraction_below_one
    stable=sl.local_stability==sg.local_stability=='LOCALLY_STABLE'
    p=latent=slope=None
    if ok:
        lo=max(sl.pressure.lo,sg.pressure.lo);hi=min(sl.pressure.hi,sg.pressure.hi)
        if lo>hi:raise ArithmeticError('inconsistent pressure enclosures')
        p=Interval(lo,hi,bits);ds=sg.entropy-sl.entropy;latent=T*ds;slope=ds/(g-l)
    return PhaseCoexistenceDEVResult(result.image,p,latent,slope,result.contraction_upper,ok,stable)
