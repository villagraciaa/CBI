"""DEV autonomous polynomial IVP Taylor propagation; no runtime certification.

A monomial is (coefficient, tuple of variable indices with repetitions).
Only finite polynomial vector fields are accepted. Time dependence can be
represented by adding t'=1 as a state. Proof uses integer-grid Interval ops.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from operator import index
from .core import Interval


@dataclass(frozen=True, slots=True)
class PolynomialODEDEV:
    equations: tuple
    bits: int = 128
    max_nodes: int = 100000

    def __post_init__(self):
        bits = index(self.bits)
        Interval.point(0, bits)
        rows = tuple(tuple(row) for row in self.equations)
        n = len(rows)
        if n == 0 or index(self.max_nodes) < 1:
            raise ValueError('nonempty system and positive node cap required')
        clean = []
        nodes = set()
        for row in rows:
            out = []
            for c, factors in row:
                c = c if isinstance(c, Interval) else Interval.point(c, bits)
                if c.bits != bits:
                    raise ValueError('mixed precision')
                key = tuple(sorted(index(i) for i in factors))
                if any(i < 0 or i >= n for i in key):
                    raise ValueError('variable index out of range')
                if len(key) > self.max_nodes:
                    raise ValueError('monomial degree exceeds node cap')
                for k in range(2, len(key)+1):
                    nodes.add(key[:k])
                    if len(nodes) > self.max_nodes:
                        raise ValueError('monomial DAG node cap exceeded')
                out.append((c,key))
            clean.append(tuple(out))
        object.__setattr__(self,'equations',tuple(clean))
        object.__setattr__(self,'bits',bits)

    @property
    def n(self):
        return len(self.equations)

    def plan(self):
        # Prefix DAG shares monomials and uses an incremental convolution.
        nodes = {key[:j] for row in self.equations for _,key in row for j in range(2,len(key)+1)}
        return tuple(sorted(nodes,key=lambda k:(len(k),k)))

    def interval_vector(self, values):
        v = tuple(x if isinstance(x, Interval) else Interval.point(x,self.bits) for x in values)
        if len(v)!=self.n or any(x.bits!=self.bits for x in v):
            raise ValueError('state dimension/precision mismatch')
        return v


def _jets(rows, plan, y, p, zero, one):
    # Works with interval scalars or NumPy/CuPy batch arrays.
    # Each coefficient of each product node is computed exactly once.
    jets = {(i,):[x] for i,x in enumerate(y)}
    jets[()] = [one]+[zero]*p
    for key in plan:
        jets[key] = []
    for k in range(p):
        for key in plan:
            a,b = jets[key[:-1]],jets[(key[-1],)]
            jets[key].append(sum((a[j]*b[k-j] for j in range(k+1)),zero))
        nxt = [sum((c*jets[key][k] for c,key in row),zero)/(k+1) for row in rows]
        for i,v in enumerate(nxt):
            jets[(i,)].append(v)
    return tuple(jets[(i,)] for i in range(len(y)))


def _eval_field(rows, plan, y, zero, one):
    v = {(i,):x for i,x in enumerate(y)}
    v[()] = one
    for key in plan:
        v[key]=v[key[:-1]]*v[(key[-1],)]
    return tuple(sum((c*v[key] for c,key in row),zero) for row in rows)


def _horner(coeffs,h):
    v=coeffs[-1]
    for c in reversed(coeffs[:-1]):
        v=c+h*v
    return v


@dataclass(frozen=True, slots=True)
class TaylorODEDEVResult:
    time: Fraction
    enclosure: tuple[Interval,...]
    status: str
    accepted_steps: int
    rejected_steps: int
    max_local_remainder: Fraction
    verification_certified: bool = False


def integrate_polynomial_ode_dev(system, initial, t0, t1, *, order=12,
        initial_step='0.01', min_step='1e-12', max_step='0.1', atol='1e-12',
        rtol='1e-10', max_attempts=100000, tube_iterations=8,
        max_jet_entries=1000000, max_endpoint_bits=1000000):
    """Adapt steps by rigorous local remainder; output encloses at reported time.

    Strict Picard tube inclusion and polynomial smoothness establish local
    existence and uniqueness; no certificate is issued by this DEV API.
    Local truncation budget is not a global error/width guarantee.
    """
    if not isinstance(system,PolynomialODEDEV):
        raise TypeError('PolynomialODEDEV required')
    p=index(order); attempts=index(max_attempts); iters=index(tube_iterations)
    t,end=Fraction(t0),Fraction(t1)
    h,hmin,hmax=map(Fraction,(initial_step,min_step,max_step))
    at,rt=map(Fraction,(atol,rtol))
    if not (1<=p<=128 and 0<hmin<=h<=hmax and at>0 and rt>=0 and attempts>0 and iters>0):
        raise ValueError('invalid order, steps, tolerances or attempt limit')
    cap=index(max_endpoint_bits)
    if cap<system.bits+1:
        raise ValueError('endpoint bit cap too small')
    plan=system.plan(); rows=system.equations
    if (system.n+len(plan)+1)*(p+2)>index(max_jet_entries):
        raise MemoryError('Taylor jet entry cap exceeded')
    y=system.interval_vector(initial); bits=system.bits
    zero,one=Interval.point(0,bits),Interval.point(1,bits)
    accepted=rejected=0; maxrem=Fraction(0)
    direction=1 if end>=t else -1
    def bounded(v):
        return all(max(abs(x.lo).bit_length(),abs(x.hi).bit_length())<=cap for x in v)
    def result(status):
        return TaylorODEDEVResult(t,y,status,accepted,rejected,maxrem)
    if not bounded(y) or not bounded([c for row in rows for c,_ in row]):
        raise ValueError('initial endpoint or coefficient exceeds bit cap')
    while t!=end and accepted+rejected<attempts:
        step=min(h,abs(end-t)); hs=direction*step
        hi=Interval.point(hs,bits); span=Interval.bounds(min(0,hs),max(0,hs),bits)
        # Inflate by 1/8 width plus at least two grid units, ensuring strict inclusion even at equilibrium.
        def inflate(v):
            pad=max(2,(v.hi-v.lo+7)//8)
            return Interval(v.lo-pad,v.hi+pad,bits)
        tube=tuple(inflate(a.hull(a+span*f)) for a,f in zip(y,_eval_field(rows,plan,y,zero,one)))
        good=False
        for _ in range(iters):
            if not bounded(tube): break
            image=tuple(a+span*f for a,f in zip(y,_eval_field(rows,plan,tube,zero,one)))
            if all(v.strictly_contains_interval(w) for v,w in zip(tube,image)):
                good=True;break
            tube=tuple(inflate(v.hull(w)) for v,w in zip(tube,image))
        if good:
            # Taylor coefficients on Y and derivative of order p+1 over the full tube.
            remjets=_jets(rows,plan,tube,p+1,zero,one)
            rem=tuple(j[-1]*(hi**(p+1)) for j in remjets)
            del remjets
            radii=tuple(v.magnitude for v in rem)
            budgets=tuple(at+rt*v.magnitude for v in y)
            if all(r<=b for r,b in zip(radii,budgets)):
                coeff=_jets(rows,plan,y,p,zero,one)
                candidate=tuple(_horner(j,hi)+r for j,r in zip(coeff,rem))
                if bounded(candidate):
                    # Tighten with validated tube; both enclose endpoint.
                    y=tuple(Interval(max(v.lo,w.lo),min(v.hi,w.hi),bits) for v,w in zip(candidate,tube))
                    t+=hs;accepted+=1;maxrem=max(maxrem,*radii)
                    if all(8*r<=b for r,b in zip(radii,budgets)):
                        h=min(hmax,2*h)
                    continue
        rejected+=1
        if step/2<hmin:
            return result('DEV_ODE_STEP_LIMIT')
        h=step/2
    return result('DEV_ODE_PROOF_PENDING' if t==end else 'DEV_ODE_ATTEMPT_LIMIT')


def integrate_polynomial_ode_batch_dev(system, local_initials, t0, t1, *, comm=None, **kwargs):
    """Stream rank-local exact interval trajectories; caller assigns disjoint jobs.

    No collective or replicated global trajectory store. With MPI, output is
    (rank, local_index, result); failures propagate to the caller on that rank.
    """
    rank=0 if comm is None else comm.Get_rank()
    for i,y in enumerate(local_initials):
        yield rank,i,integrate_polynomial_ode_dev(system,y,t0,t1,**kwargs)


@dataclass(frozen=True, slots=True)
class TaylorODECandidateDEVResult:
    time: float
    values: object
    status: str
    verification_certified: bool = False


def taylor_ode_candidates_dev(system, local_initials, t0, t1, *, steps=100,
        order=12, backend='cpu', gpu_device=0, max_jet_entries=1000000, comm=None):
    """Fixed-step FP64 batched candidates, CPU/CuPy; rank-local MPI batches.

    No enclosure, no adaptive proof, no claim about midpoint accuracy. Returns
    device-resident arrays for GPU. Coefficients use interval midpoints.
    """
    if not isinstance(system,PolynomialODEDEV):raise TypeError('PolynomialODEDEV required')
    p,s=index(order),index(steps)
    if not 1<=p<=128 or s<1:raise ValueError('invalid order/steps')
    if backend=='cpu':import numpy as xp
    elif backend=='gpu':
        import cupy as xp
        xp.cuda.Device(index(gpu_device)).use()
    else:raise ValueError('backend must be cpu or gpu')
    x=xp.asarray(local_initials,dtype=xp.float64)
    if x.ndim!=2 or x.shape[1]!=system.n:raise ValueError('expected batch by state array')
    plan=system.plan(); batch=x.shape[0]
    if (system.n+len(plan)+1)*(p+1)*batch>index(max_jet_entries):raise MemoryError('batch jet entry cap exceeded')
    t,end=float(t0),float(t1);h=(end-t)/s
    from math import isfinite
    if not all(map(isfinite,(t,end,h))) or not bool(xp.all(xp.isfinite(x)).item()):raise ValueError('nonfinite input')
    rows=tuple(tuple((float(c.midpoint),key) for c,key in row) for row in system.equations)
    zero=xp.zeros(batch,dtype=xp.float64);one=xp.ones_like(zero)
    for j in range(s):
        coeff=_jets(rows,plan,tuple(x.T),p,zero,one)
        trial=xp.stack([_horner(c,h) for c in coeff],axis=1)
        if not bool(xp.all(xp.isfinite(trial)).item()):
            return TaylorODECandidateDEVResult(t+j*h,x,'DEV_ODE_CANDIDATE_NONFINITE')
        x=trial
    return TaylorODECandidateDEVResult(end,x,'DEV_ODE_CANDIDATE_ONLY')
