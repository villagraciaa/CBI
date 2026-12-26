"""Finite statistical ensembles and Ising sampling. Development only.
All energies, chemical potential and k_B*T must use consistent units.
No claim about omitted states, thermodynamic limits or sampling convergence.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import islice
from math import comb, isfinite
from operator import index
from .core import Interval
from .quantum_primitives_dev import _fermi, _iv, _q


def _positive_int(x):
    n=index(x)
    if n<=0: raise ValueError('positive integer required')
    return n


def _bounded(seq,cap):
    out=tuple(islice(iter(seq),cap+1))
    if not out or len(out)>cap: raise ValueError('state count outside budget')
    return out


def _clip(x,lo,hi):
    return Interval.bounds(max(lo,x.lower),min(hi,x.upper),x.bits)


def _scale(x,q):
    a,b=x.lower*q,x.upper*q
    return Interval.bounds(min(a,b),max(a,b),x.bits)


def _positive_divide(x,y):
    # One directed rounding, avoiding an under-resolved reciprocal for large Z.
    if y.lo<=0:raise ArithmeticError("positive denominator required")
    a,b,c,d=x.lower,x.upper,y.lower,y.upper
    v=(a/c,a/d,b/c,b/d)
    return Interval.bounds(min(v),max(v),x.bits)


def _exp_negative(lo,hi,bits):
    # exp(-x), x>=0. Avoid enormous negative arguments to fixed-grid exp.
    if not 0<=lo<=hi: raise ValueError('invalid nonnegative exponent range')
    tiny=Q(1,1<<bits)
    l=Q(0) if hi>=bits+4 else (-Interval.point(hi,bits)).exp().lower
    u=tiny if lo>=bits+4 else (-Interval.point(lo,bits)).exp().upper
    return Interval.bounds(max(Q(0),l),min(Q(1),u),bits)


@dataclass(frozen=True,slots=True)
class FiniteEnsembleDEVResult:
    log_partition: Interval
    potential: Interval # Helmholtz F or grand potential Omega
    mean_energy: Interval
    mean_particles: Interval | None
    mean_effective_energy: Interval
    effective_energy_variance: Interval
    effective_heat_response: Interval # d<E-mu*N>/dT at fixed mu, not d<E>/dT
    entropy: Interval
    probabilities: tuple # aggregate level probabilities including degeneracy
    status: str='DEV_FINITE_ENSEMBLE_PENDING'
    verification_certified: bool=False


def finite_ensemble_dev(energies,temperature,*,boltzmann=1,degeneracies=None,
                        particle_numbers=None,chemical_potential=None,bits=128,max_states=100000):
    """Canonical or finite grand canonical ensemble, complete supplied spectrum.
    T,k_B and mu are exact point values; E_i may be real interval boxes.
    g_i positive integer multiplicity, N_i nonnegative integer. Grand ensemble
    uses K=E-mu*N; returned potential is Omega and heat response is d<K>/dT.
    Shift by min lower K, avoid exp of positive huge arguments. Fail closed if
    fixed-grid resolution cannot establish positive shifted partition.
    """
    cap=_positive_int(max_states);bits=_positive_int(bits)
    if bits>4096: raise ValueError('precision cap 4096 bits')
    E=tuple(_iv(x,bits) for x in _bounded(energies,cap));n=len(E)
    T,k=map(_q,(temperature,boltzmann))
    if T<=0 or k<=0: raise ValueError('positive T and k_B required')
    tau=T*k
    g=(1,)*n if degeneracies is None else tuple(_positive_int(x) for x in _bounded(degeneracies,n))
    if len(g)!=n or any(x.bit_length()>4096 for x in g):raise ValueError('invalid degeneracy or bit cap')
    grand=particle_numbers is not None
    if grand!=(chemical_potential is not None):raise ValueError('supply N and mu together')
    N=tuple(index(x) for x in _bounded(particle_numbers,n)) if grand else (0,)*n
    if len(N)!=n or any(x<0 for x in N):raise ValueError('invalid particle numbers')
    mu=_q(chemical_potential) if grand else Q(0)
    K=tuple(Interval.bounds(e.lower-mu*a,e.upper-mu*a,bits) for e,a in zip(E,N))
    shift=min(x.lower for x in K)
    X=tuple(Interval.bounds(x.lower-shift,x.upper-shift,bits) for x in K)
    # Sum exactly on dyadic grid after rounding individual weighted terms.
    W=tuple(_scale(_exp_negative(x.lower/tau,x.upper/tau,bits),a) for x,a in zip(X,g))
    Z=Interval(sum(x.lo for x in W),sum(x.hi for x in W),bits)
    if Z.lo<=0:raise ArithmeticError('shifted partition lower bound zero: refine energies or raise precision')
    logZs=Z.log();logZ=logZs-Interval.point(shift/tau,bits)
    P=tuple(_clip(_positive_divide(w,Z),Q(0),Q(1)) for w in W)
    def mean(values):
        terms=tuple(w*x for w,x in zip(W,values))
        return _positive_divide(Interval(sum(x.lo for x in terms),sum(x.hi for x in terms),bits),Z)
    m=mean(X);m=_clip(m,min(x.lower for x in X),max(x.upper for x in X))
    # Center variance at exact rational midpoint of bounded mean; subtract
    # squared mean displacement. Avoid catastrophic large energy offsets.
    c=m.midpoint
    centered=tuple(Interval.bounds(x.lower-c,x.upper-c,bits).square() for x in X)
    variance=mean(centered)-(m-Interval.point(c,bits)).square()
    variance=Interval.bounds(max(Q(0),variance.lower),variance.upper,bits)
    meanK=m+Interval.point(shift,bits)
    meanN=mean(tuple(Interval.point(x,bits) for x in N)) if grand else None
    meanE=meanK+_scale(meanN,mu) if grand else meanK
    entropy=_scale(logZs+_scale(m,1/tau),k)
    entropy=Interval.bounds(max(Q(0),entropy.lower),entropy.upper,bits)
    return FiniteEnsembleDEVResult(logZ,Interval.point(shift,bits)-_scale(logZs,tau),meanE,meanN,meanK,
         variance,_scale(variance,k/tau**2),entropy,P)


def statistical_occupation_dev(energy,chemical_potential,thermal_energy,*,statistics='fermi',bits=128):
    """Per-mode Fermi/Bose/Maxwell-Boltzmann occupation (not probability).
    Bose requires E-mu strictly positive on entire box. MB positive exponent
    is capped to avoid unbounded fixed-grid integer allocation.
    """
    bits=_positive_int(bits)
    if bits>4096: raise ValueError('precision cap 4096 bits')
    e,mu=_iv(energy,bits),_iv(chemical_potential,bits);tau=_q(thermal_energy)
    if tau<=0:raise ValueError('positive thermal energy required')
    lo,hi=(e.lower-mu.upper)/tau,(e.upper-mu.lower)/tau
    if statistics=='fermi':return _fermi(e,mu,tau,bits)
    if statistics=='bose':
        if lo<=0:raise ValueError('Bose chemical potential must be below mode energy')
        w=_exp_negative(lo,hi,bits)
        if w.hi>=1<<bits:raise ArithmeticError('Bose denominator not resolved; increase precision')
        return _positive_divide(w,1-w)
    if statistics=='maxwell':
        if lo>=0:return _exp_negative(lo,hi,bits)
        if -lo>4096:raise ValueError('positive exponential resource cap')
        lower=Q(0) if hi>=bits+4 else (-Interval.point(hi,bits)).exp().lower
        upper=(-Interval.point(lo,bits)).exp().upper
        return Interval.bounds(lower,upper,bits)
    raise ValueError('statistics must be fermi, bose or maxwell')


def ising_ring_ensemble_dev(n,J,temperature,*,boltzmann=1,bits=128):
    """Exact finite periodic zero-field 1D Ising spectrum, 3<=n<=4095.
    Even domain wall count w, E=-J(n-2w), multiplicity 2*C(n,w).
    No configuration enumeration or thermodynamic limit approximation.
    """
    n=index(n);J=_q(J)
    if not 3<=n<=4095:raise ValueError('ring size 3..4095')
    walls=range(0,n+1,2)
    return finite_ensemble_dev((-J*(n-2*w) for w in walls),temperature,boltzmann=boltzmann,
        degeneracies=(2*comb(n,w) for w in walls),bits=bits,max_states=n//2+1)


@dataclass(frozen=True,slots=True)
class IsingSamplingDEVResult:
    mean_energy_per_spin: float
    mean_magnetization_per_spin: float
    acceptance_fraction: float
    samples: int
    final_spins: object
    status: str='DEV_MONTE_CARLO_UNCERTIFIED'
    verification_certified: bool=False


def sample_ising_ring_dev(n,J,temperature,*,boltzmann=1,chains=8,sweeps=1000,burnin=100,
                          thin=1,seed=0,max_updates=10_000_000):
    """CPU FP64 random-site Metropolis, independent batched chains.
    One sweep=n attempted flips per chain (with replacement). No IID standard
    error, mixing, thermalization, or confidence claim. Periodic zero field.
    """
    import numpy as np
    n,chains,sweeps,thin=map(_positive_int,(n,chains,sweeps,thin));burnin=index(burnin)
    J,T,k=map(float,(J,temperature,boltzmann));seed=index(seed)
    if n<3 or burnin<0 or burnin>=sweeps or seed<0 or not all(map(isfinite,(J,T,k))) or T<=0 or k<=0:
        raise ValueError('invalid Ising input')
    if n*chains*sweeps>_positive_int(max_updates):raise ValueError('update budget exceeded')
    tau=T*k
    if not isfinite(tau) or tau<=0 or not isfinite(4*J) or not isfinite(4*J/tau) or not isfinite(J*n):raise ValueError('FP64 scale outside supported domain')
    rng=np.random.default_rng(seed);s=rng.choice(np.array([-1,1],dtype=np.int8),size=(chains,n))
    r=np.arange(chains);accepted=0;count=0;sumE=sumM=0.0
    # Precompute positive flip acceptance; signed J is supported.
    uphill=np.exp(-abs(4*J/tau))
    for sweep in range(sweeps):
        for _ in range(n):
            j=rng.integers(n,size=chains);old=s[r,j]
            de=2*J*old*(s[r,(j-1)%n]+s[r,(j+1)%n])
            take=(de<=0)|(rng.random(chains)<uphill)
            s[r[take],j[take]]*=-1;accepted+=int(take.sum())
        if sweep>=burnin and (sweep-burnin)%thin==0:
            sumE+=float((-J*(s*np.roll(s,-1,axis=1)).mean(axis=1)).mean())
            sumM+=float(s.mean(axis=1).mean());count+=1
    return IsingSamplingDEVResult(sumE/count,sumM/count,accepted/(n*chains*sweeps),count*chains,s)
