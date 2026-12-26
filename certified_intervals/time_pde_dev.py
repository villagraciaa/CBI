"""Opt-in autonomous linear semidiscrete time propagation; not runtime certified.

Candidate: distributed Arnoldi exponential action (FP64), step doubling heuristic.
Proof: exact rational tail and integer CSR interval Taylor action, independent of
candidate. No spatial discretization, floating-point candidate or GPU certification.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import factorial, isfinite
from operator import index
from .core import Interval
from .sparse_solvers_dev import RealIntervalCSR, _vec, _mag
from .hermitian_krylov_dev import _Ops


@dataclass(frozen=True, slots=True)
class ExponentialActionDEVResult:
    local_vector: object
    time_reached: float
    accepted_steps: int
    rejected_steps: int
    matvec_columns: int
    last_local_discrepancy: float | None
    completed: bool
    status: str = 'DEV_EXPONENTIAL_CANDIDATE_PENDING'
    verification_certified: bool = False


@dataclass(frozen=True, slots=True)
class LinearTimeProofDEVResult:
    enclosure: tuple[Interval, ...]
    time_reached: Fraction
    accepted_steps: int
    rejected_steps: int
    last_tail_upper: Fraction | None
    completed: bool
    status: str
    verification_certified: bool = False


def _root(o, fn):
    p = None
    if o.rank == 0:
        try: p = (True, fn())
        except Exception as exc: p = (False, str(exc))
    if o.comm is not None: p = o.comm.bcast(p, root=0)
    if not p[0]: raise ArithmeticError(p[1])
    return p[1]


def _norm(o, v):
    # Scaled norm prevents avoidable overflow/underflow, global scalar max.
    a = float(o.host(o.xp.max(abs(v))))
    maxima = [a] if o.comm is None else o.comm.allgather(a)
    if not all(map(isfinite,maxima)): raise ArithmeticError('nonfinite vector')
    a=max(maxima)
    if a == 0: return 0.
    norm = a*float(o.host(o.xp.sqrt(o.sum(o.xp.sum(abs(v/a)**2)))).item())
    if not isfinite(norm): raise ArithmeticError('norm overflow')
    return norm


def _arnoldi_action(o, op, x, h, m):
    from scipy.linalg import expm
    xp, np = o.xp, o.np
    beta = _norm(o,x)
    if beta == 0 or h == 0: return x.copy()
    q = xp.empty((x.size,m),dtype=x.dtype)
    q[:,0] = x/beta
    H = np.zeros((m,m),dtype=np.complex128 if xp.iscomplexobj(x) else np.float64)
    d = m
    for j in range(m):
        w = o.apply(op,q[:,j:j+1])[:,0]
        # Two-pass classical Gram-Schmidt, batched small reductions.
        for _ in range(2):
            c = o.gram(q[:,:j+1],w[:,None])[:,0]
            H[:j+1,j] += o.host(c)
            w = w-q[:,:j+1]@c
        if j+1 == m: break
        a = _norm(o,w)
        if a == 0:
            d = j+1; break
        H[j+1,j] = a
        q[:,j+1] = w/a
    coeff = _root(o,lambda: expm(h*H[:d,:d])[:,0]*beta)
    y = q[:,:d]@xp.asarray(coeff)
    _norm(o,y)  # fail on nonfinite values
    return y


def propagate_exponential_dev(operator, x0, t_final, *, backend='cpu', comm=None,
        gpu_device=None, max_basis=24, max_basis_bytes=64*1024**2,
        initial_step=0.1, min_step=1e-12, max_step=1., max_attempts=10000,
        rtol=1e-9, atol=1e-12):
    """Rank-local autonomous linear callback on (n_local,1) arrays; real/complex.

    Adaptive full-vs-two-half Arnoldi action, heuristic only. No rigorous local
    or global error claim. All MPI ranks use same controls and nonempty shards;
    callbacks manage operator halo communication. Time starts at zero.
    """
    m, cap, limit = map(index,(max_basis,max_basis_bytes,max_attempts))
    t_final, initial_step, min_step, max_step, rtol, atol = map(float,(t_final,initial_step,min_step,max_step,rtol,atol))
    if not all(map(isfinite,(t_final,initial_step,min_step,max_step,rtol,atol))) or not (0<min_step<=initial_step<=max_step and m>=1 and cap>=1 and limit>=1 and rtol>=0 and atol>=0 and rtol+atol>0):
        raise ValueError('invalid propagation controls')
    o = _Ops(backend,comm,gpu_device); xp=o.xp
    # Require SciPy on all ranks before any callback, to avoid partial imports.
    try:
        from scipy.linalg import expm as _expm
        z=xp.asarray(x0); good=z.ndim==1 and z.size>0 and bool(o.host(xp.isfinite(z).all()))
        if good: z=z.astype(xp.complex128 if xp.iscomplexobj(z) else xp.float64)
    except Exception:
        good=False; z=None
    sig=(good,bool(xp.iscomplexobj(z)) if good else False,t_final,m,cap,limit,initial_step,min_step,max_step,rtol,atol)
    if comm is not None:
        ss=comm.allgather(sig);good=all(s[0] and s[1:]==ss[0][1:] for s in ss)
    if not good: raise ValueError('invalid local vectors, dependency or inconsistent MPI controls')
    local_cap=cap//(z.size*z.dtype.itemsize)
    if comm is not None:
        local_cap=min(comm.allgather(local_cap));n=comm.allreduce(z.size)
    else: n=z.size
    m=min(m,local_cap,n)
    if m<min(2,n): raise MemoryError('basis budget/dimension must permit two vectors for a nonscalar problem')
    direction=1. if t_final>=0 else -1.; t=0.; h=initial_step
    accepted=rejected=0; last=None
    for _ in range(limit):
        if t==t_final: break
        remaining=abs(t_final-t); step=min(h,remaining); dt=direction*step
        if t+dt==t or dt/2==0: break
        full=_arnoldi_action(o,operator,z,dt,m)
        half=_arnoldi_action(o,operator,z,dt/2,m)
        fine=_arnoldi_action(o,operator,half,dt/2,m)
        last=_norm(o,fine-full); tol=atol+rtol*max(_norm(o,z),_norm(o,fine))
        if not isfinite(last) or not isfinite(tol): raise ArithmeticError('nonfinite candidate discrepancy')
        if last<=tol:
            z=fine; t=t_final if step==remaining else t+dt; accepted+=1
            h=min(max_step,step*2) if last<tol/8 else step
        else:
            rejected+=1
            if step/2<min_step: break
            h=step/2
    return ExponentialActionDEVResult(o.host(z),t,accepted,rejected,o.calls,last,t==t_final)


def _rational(x):
    # User decimal floats interpreted by their decimal string, not binary time.
    return Fraction(str(x)) if isinstance(x,float) else Fraction(x)


def _taylor_term(A, v, h, k):
    B=1<<A.bits; num=h.numerator; den=h.denominator*B*k; out=[]
    for i in range(A.n):
        lo=hi=0
        for j in A.row(i):
            a=A.data[j]; x=v[A.indices[j]]
            p=(a.lo*x.lo,a.lo*x.hi,a.hi*x.lo,a.hi*x.hi)
            lo+=min(p);hi+=max(p)
        l,u=lo*num,hi*num
        if num<0:l,u=u,l
        out.append(Interval(l//den,-((-u)//den),A.bits))
    return tuple(out)


def propagate_sparse_linear_interval_dev(A, initial, t_final, *, order=16,
        initial_step='0.01',min_step='1e-12',max_step='0.1',max_attempts=100000,
        atol='1e-20',rtol='1e-18'):
    """CPU independent enclosure for u'=A u, constant real interval CSR family.

    Exact rational time and tail; no dense powers, no candidate dependence.
    Local analytic tail tolerance is not a global enclosure-width guarantee.
    Return last accepted enclosure/time on attempt/min-step exhaustion.
    """
    if not isinstance(A,RealIntervalCSR): raise TypeError('RealIntervalCSR required')
    p,limit=map(index,(order,max_attempts))
    end,h,hmin,hmax,atol,rtol=map(_rational,(t_final,initial_step,min_step,max_step,atol,rtol))
    if not (1<=p<=128 and limit>=1 and 0<hmin<=h<=hmax and atol>=0 and rtol>=0 and atol+rtol>0): raise ValueError('invalid proof controls')
    B=1<<A.bits; v=_vec(initial,A.n,A.bits)
    normA=Fraction(max(sum(_mag(A.data[j]) for j in A.row(i)) for i in range(A.n)),B)
    fact=factorial(p+1); t=Fraction(0); direction=1 if end>=0 else -1
    accepted=rejected=0;last=None
    for _ in range(limit):
        if t==end:break
        step=min(h,abs(end-t));dt=direction*step; q=step*normA
        mag=Fraction(max(map(_mag,v)),B); tol=atol+rtol*mag
        tail=None if q>=p+2 else mag*q**(p+1)/fact/(1-q/Fraction(p+2))
        if tail is None or tail>tol:
            rejected+=1
            if step/2<hmin:break
            h=step/2;continue
        term=v; total=list(v)
        for k in range(1,p+1):
            term=_taylor_term(A,term,dt,k)
            total=[Interval(a.lo+b.lo,a.hi+b.hi,A.bits) for a,b in zip(total,term)]
        pad=-(-(tail.numerator*B)//tail.denominator)
        v=tuple(Interval(a.lo-pad,a.hi+pad,A.bits) for a in total)
        t+=dt;accepted+=1;last=tail
        h=min(hmax,step*2) if tail<tol/8 else step
    return LinearTimeProofDEVResult(v,t,accepted,rejected,last,t==end,
        'DEV_LINEAR_TIME_PROOF_PENDING' if t==end else 'DEV_PROOF_INCONCLUSIVE')
