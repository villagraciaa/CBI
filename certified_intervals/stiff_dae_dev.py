"""DEV stiffly accurate implicit ODE / semi-explicit index-one DAE candidates.

Independent exact dissipative linear trajectory defect enclosure. No runtime
certification; candidate step doubling is heuristic, not a proof.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, sqrt
from operator import index
from .core import Interval
from .sparse_solvers_dev import RealIntervalCSR, _vec, _mag, _point_candidate
from .newton_krylov_dev import solve_newton_krylov_dev


@dataclass(frozen=True, slots=True)
class ImplicitDAEDEVResult:
    candidate: tuple[float, ...]
    time_reached: float
    accepted_steps: int
    rejected_steps: int
    newton_solves: int
    last_discrepancy: float | None
    completed: bool
    status: str
    verification_certified: bool = False


@dataclass(frozen=True, slots=True)
class DissipativeDefectDEVResult:
    enclosure: tuple[Interval, ...] | None
    time_reached: Fraction
    error_upper: Fraction | None
    log_norm_upper: Fraction
    segments: int
    status: str
    verification_certified: bool = False


def integrate_implicit_dae_dev(field_rows, initial=None, *, t0=0., t1=1.,
        differential=None, jvp_rows=None, preconditioner_factory=None,
        method='sdirk2', backend='cpu', comm=None, gpu_device=None,
        initial_step=.01, min_step=1e-12, max_step=.1,
        atol=1e-8, rtol=1e-6, nonlinear_atol=1e-11,
        consistency_atol=1e-10, max_attempts=10000, max_newton=20,
        restart=24, max_basis_bytes=64*1024**2, max_evaluations=10000,
        on_accept=None):
    """Candidate for u'_i=F_i(t,u) or 0=F_i(t,u), mask given on root.

    Only root supplies initial/mask, optional preconditioner_factory and
    on_accept(t, copy_of_vector). Local field/JVP callbacks take backend
    FP64 vectors and contiguous row range; no collectives. Caller supplies
    index-one regularity; consistency checked at initial time, not projected.
    BE and two-stage stiffly accurate SDIRK2 are L-stable for linear test
    equation in exact arithmetic. Root CPU GMRES, GPU row callbacks and
    host-staged MPI service. Controls identical across ranks. Returned result
    is root-only; workers return None. Step doubling is heuristic; no proof.
    """
    rank,size=(0,1) if comm is None else (comm.Get_rank(),comm.Get_size())
    error=None; config=None
    try:
        import numpy as np
        if backend=='cpu': xp=np; host=np.asarray
        elif backend=='gpu':
            import cupy as xp
            count=xp.cuda.runtime.getDeviceCount()
            dev=(0 if count==1 else None) if gpu_device is None else index(gpu_device)
            if dev is None or not 0<=dev<count: raise ValueError('explicit GPU selection required')
            xp.cuda.Device(dev).use(); host=xp.asnumpy
        else: raise ValueError('backend must be cpu or gpu')
        if not callable(field_rows) or (jvp_rows is not None and not callable(jvp_rows)):
            raise TypeError('invalid row callbacks')
        t0,t1,initial_step,min_step,max_step,atol,rtol,nonlinear_atol,consistency_atol=map(float,(t0,t1,initial_step,min_step,max_step,atol,rtol,nonlinear_atol,consistency_atol))
        max_attempts,max_newton,restart,max_basis_bytes,max_evaluations=map(index,(max_attempts,max_newton,restart,max_basis_bytes,max_evaluations))
        if not all(map(isfinite,(t0,t1,initial_step,min_step,max_step,atol,rtol,nonlinear_atol,consistency_atol))) or not (0<min_step<=initial_step<=max_step and atol>0 and rtol>=0 and nonlinear_atol>0 and consistency_atol>=0 and min(max_attempts,max_newton,restart,max_basis_bytes,max_evaluations)>0):
            raise ValueError('invalid integration controls')
        if not isfinite(t1-t0): raise ValueError('integration interval overflows FP64')
        if method not in ('be','sdirk2'): raise ValueError('method must be be or sdirk2')
        config=(backend,method,jvp_rows is not None,t0,t1,initial_step,min_step,max_step,atol,rtol,nonlinear_atol,consistency_atol,max_attempts,max_newton,restart,max_basis_bytes,max_evaluations)
        if rank==0:
            raw=np.asarray(initial)
            if np.iscomplexobj(raw):raise ValueError('real state required')
            u=np.array(raw,dtype=np.float64,copy=True)
            if u.ndim!=1 or not u.size or not np.isfinite(u).all():raise ValueError('invalid initial state')
            mask=np.ones(u.size,dtype=bool) if differential is None else np.asarray(differential)
            if mask.shape!=u.shape or mask.dtype.kind!='b' or not mask.any():raise ValueError('boolean differential mask with at least one differential variable required')
            if preconditioner_factory is not None and not callable(preconditioner_factory):raise TypeError('invalid preconditioner factory')
            if on_accept is not None and not callable(on_accept):raise TypeError('invalid on_accept')
    except Exception as exc:error=f'rank {rank}: {type(exc).__name__}: {exc}'
    setups=[(error,config)] if comm is None else comm.allgather((error,config))
    if any(e for e,_ in setups):raise RuntimeError('; '.join(e for e,_ in setups if e))
    if any(c!=setups[0][1] for _,c in setups):raise ValueError('inconsistent MPI controls')
    def share(x):return x if comm is None else comm.bcast(x if rank==0 else None,root=0)
    def synced(fn):
        # All ranks report ordinary setup or callback errors before next collective.
        err=None; value=None
        try:value=fn()
        except Exception as exc:err=f'rank {rank}: {type(exc).__name__}: {exc}'
        errors=[err] if comm is None else comm.allgather(err)
        if any(errors):raise RuntimeError('; '.join(e for e in errors if e))
        return value
    u,mask=share((u,mask) if rank==0 else None);n=u.size
    start,stop=n*rank//size,n*(rank+1)//size
    md=synced(lambda:xp.asarray(mask));gamma=1-1/sqrt(2.)
    def row_output(v,count):
        a=xp.asarray(v)
        if xp.iscomplexobj(a) or a.shape!=(count,) or not bool(host(xp.isfinite(a).all())):raise ArithmeticError('invalid field or JVP rows')
        return a
    def initial_check():
        if start==stop or mask[start:stop].all():return 0.
        f=row_output(field_rows(t0,xp.asarray(u),start,stop),stop-start)
        return float(host(xp.max(xp.abs(f[~md[start:stop]]))))
    c=synced(initial_check);cs=[c] if comm is None else comm.allgather(c)
    if max(cs)>consistency_atol:raise ValueError('initial algebraic constraints inconsistent')
    solves=0
    def stage(time,base,guess,dt):
        nonlocal solves
        bd=synced(lambda:xp.asarray(base))
        def residual(x,a,b):
            f=row_output(field_rows(time,x,a,b),b-a)
            return xp.where(md[a:b],x[a:b]-bd[a:b]-dt*f,f)
        def jvp(x,v,a,b):
            f=row_output(jvp_rows(time,x,v,a,b),b-a)
            return xp.where(md[a:b],v[a:b]-dt*f,f)
        pc=synced(lambda:preconditioner_factory(time,dt,guess.copy(),mask.copy()) if rank==0 and preconditioner_factory is not None else None)
        res=synced(lambda:solve_newton_krylov_dev(residual,guess if rank==0 else None,jvp_rows=jvp if jvp_rows is not None else None,comm=comm,candidate_backend=backend,gpu_device=gpu_device,rtol=0.,atol=nonlinear_atol,maxiter=max_newton,restart=restart,max_basis_bytes=max_basis_bytes,max_evaluations=max_evaluations,preconditioner=pc))
        solves+=1
        return share(np.asarray(res.candidate,dtype=np.float64) if rank==0 and res.converged else None)
    def advance(t,x,dt):
        if method=='be':return stage(t+dt,x,x,dt)
        first=stage(t+gamma*dt,x,x,gamma*dt)
        if first is None:return None
        base=x+((1-gamma)/gamma)*(first-x)
        return stage(t+dt,base,first,gamma*dt)
    t=t0;h=initial_step;accepted=rejected=0;last=None
    direction=1. if t1>=t0 else -1.
    for _ in range(max_attempts):
        if t==t1:break
        remaining=abs(t1-t);step=min(h,remaining);dt=direction*step
        if t+dt==t or t+dt/2==t or t+dt/2==t+dt:break
        full=advance(t,u,dt)
        half=advance(t,u,dt/2) if full is not None else None
        fine=advance(t+dt/2,half,dt/2) if half is not None else None
        if fine is not None:
            last=float(np.max(np.abs(fine-full)))
            tol=atol+rtol*max(float(np.max(np.abs(u))),float(np.max(np.abs(fine))))
            if not isfinite(last) or not isfinite(tol):raise ArithmeticError('nonfinite step discrepancy')
        if fine is not None and last<=tol:
            u=fine;t=t1 if step==remaining else t+dt;accepted+=1
            synced(lambda:on_accept(t,u.copy()) if rank==0 and on_accept is not None else None)
            h=min(max_step,step*2) if last<tol/8 else step
        else:
            rejected+=1
            if step/2<min_step:break
            h=step/2
    return ImplicitDAEDEVResult(tuple(map(float,u)),t,accepted,rejected,solves,last,t==t1,'DEV_IMPLICIT_CANDIDATE_PENDING' if t==t1 else 'DEV_IMPLICIT_INCOMPLETE') if rank==0 else None


def verify_dissipative_linear_trajectory_dev(A, initial, trajectory, *, max_segments=100000):
    """Forward real linear interval CSR family, u'=Au; streamed (time, point).

    Exact piecewise-linear defect bound when upper logarithmic infinity norm
    is nonpositive. First point is at initial time. Each point is converted to
    an exact dyadic midpoint; this *chosen path* is the proof reference.
    No approximation of exp, no stiffness-driven Taylor step restriction.
    No DAE, backward, positive log-norm or continuum-discretization proof.
    """
    if not isinstance(A,RealIntervalCSR):raise TypeError('RealIntervalCSR required')
    limit=index(max_segments)
    if limit<1:raise ValueError('positive segment cap required')
    B=1<<A.bits;n=A.n
    # mu_infty(A)=max_i(a_ii+sum_{j!=i}|a_ij|).
    mu=Fraction(max(sum(A.data[k].hi if A.indices[k]==i else _mag(A.data[k]) for k in A.row(i)) for i in range(n)),B)
    it=iter(trajectory)
    try:t,p=next(it)
    except StopIteration:raise ValueError('initial trajectory point required') from None
    t=Fraction(t);x=_point_candidate(p,n,A.bits);u=_vec(initial,n,A.bits)
    if mu>0:return DissipativeDefectDEVResult(None,t,None,mu,0,'DEV_PROOF_INCONCLUSIVE')
    err=Fraction(max(max(abs(a.lo-z),abs(a.hi-z)) for a,z in zip(u,x)),B)
    def mat(v):
        out=[]
        for i in range(n):
            lo=hi=0
            for k in A.row(i):
                a=A.data[k];z=v[A.indices[k]];p,q=a.lo*z,a.hi*z
                lo+=min(p,q);hi+=max(p,q)
            out.append((lo,hi))
        return out
    ax=mat(x);count=0
    for time,point in it:
        if count==limit:raise ValueError('trajectory exceeds segment cap')
        time=Fraction(time);h=time-t
        if h<=0:raise ValueError('strictly increasing trajectory times required')
        y=_point_candidate(point,n,A.bits);ay=mat(y)
        # ||A p(t) - p'||_inf is convex on the segment. Bound its integral
        # by h/2 times endpoint upper bounds, using exact rational arithmetic.
        den=B*B*h.numerator;mul=h.numerator;vscale=B*h.denominator
        d0=d1=0
        for i,((l0,r0),(l1,r1)) in enumerate(zip(ax,ay)):
            slope=(y[i]-x[i])*vscale
            d0=max(d0,abs(l0*mul-slope),abs(r0*mul-slope))
            d1=max(d1,abs(l1*mul-slope),abs(r1*mul-slope))
        err+=h*Fraction(d0+d1,2*den)
        t,x,ax=time,y,ay;count+=1
    pad=-(-(err.numerator*B)//err.denominator)
    enc=tuple(Interval(z-pad,z+pad,A.bits) for z in x)
    return DissipativeDefectDEVResult(enc,t,err,mu,count,'DEV_DISSIPATIVE_DEFECT_PENDING')
