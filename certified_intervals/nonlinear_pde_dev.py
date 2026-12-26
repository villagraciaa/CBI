"""DEV autonomous/nonautonomous real semidiscrete PDE: IMEX Euler candidates.
Independent tube/defect proof, conditional on rigorous interval callbacks.
No runtime certification, continuum discretization proof or automatic pruning.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from operator import index
from .core import Interval
from .sparse_solvers_dev import RealIntervalCSR, _vec, _point_candidate, _mag, _weights
from .newton_krylov_dev import solve_newton_krylov_dev


@dataclass(frozen=True, slots=True)
class IMEXDEVResult:
    candidate: tuple[float, ...]
    time_reached: float
    accepted_steps: int
    rejected_steps: int
    implicit_solves: int
    last_discrepancy: float | None
    completed: bool
    status: str
    verification_certified: bool = False


@dataclass(frozen=True, slots=True)
class NonlinearDefectDEVResult:
    enclosure: tuple[Interval, ...]
    time_reached: Fraction
    error_upper: Fraction
    segments: int
    last_log_norm_upper: Fraction | None
    last_defect_upper: Fraction | None
    completed: bool
    status: str
    verification_certified: bool = False


def integrate_imex_dev(implicit_rows, explicit_rows, initial=None, *, t0=0., t1=1.,
        implicit_jvp_rows=None, preconditioner_factory=None, backend='cpu', comm=None,
        gpu_device=None, initial_step=.01, min_step=1e-12, max_step=.1,
        atol=1e-8, rtol=1e-6, nonlinear_atol=1e-11, max_attempts=10000,
        max_newton=20, restart=24, max_basis_bytes=64*1024**2,
        max_evaluations=10000, on_accept=None):
    """IMEX Euler: y=x+h*G(t,x)+h*F(t+h,y); accept two half steps.

    Root supplies initial, preconditioner_factory(time,h,guess) returning a
    fixed linear inverse action for the stage Jacobian, and on_accept.
    All row callbacks (time, full backend state, start, stop) are local,
    noncollective; JVP additionally receives full direction after state.
    MPI row evaluations and GPU callbacks, root CPU GMRES. Root-only output.
    Step doubling is a heuristic. No unconditional IMEX stability claim.
    """
    rank,size=(0,1) if comm is None else (comm.Get_rank(),comm.Get_size())
    err=None; config=None
    try:
        import numpy as np
        if backend=='cpu':xp=np;host=np.asarray
        elif backend=='gpu':
            import cupy as xp
            count=xp.cuda.runtime.getDeviceCount()
            dev=(0 if count==1 else None) if gpu_device is None else index(gpu_device)
            if dev is None or not 0<=dev<count:raise ValueError('explicit GPU selection required')
            xp.cuda.Device(dev).use();host=xp.asnumpy
        else:raise ValueError('backend must be cpu or gpu')
        if not callable(implicit_rows) or not callable(explicit_rows) or (implicit_jvp_rows is not None and not callable(implicit_jvp_rows)):
            raise TypeError('invalid row callbacks')
        t0,t1,initial_step,min_step,max_step,atol,rtol,nonlinear_atol=map(float,(t0,t1,initial_step,min_step,max_step,atol,rtol,nonlinear_atol))
        max_attempts,max_newton,restart,max_basis_bytes,max_evaluations=map(index,(max_attempts,max_newton,restart,max_basis_bytes,max_evaluations))
        if not all(map(isfinite,(t0,t1,t1-t0,initial_step,min_step,max_step,atol,rtol,nonlinear_atol))) or not (t1>=t0 and 0<min_step<=initial_step<=max_step and atol>0 and rtol>=0 and nonlinear_atol>0 and min(max_attempts,max_newton,restart,max_basis_bytes,max_evaluations)>0):raise ValueError('invalid forward integration controls')
        config=(backend,implicit_jvp_rows is not None,t0,t1,initial_step,min_step,max_step,atol,rtol,nonlinear_atol,max_attempts,max_newton,restart,max_basis_bytes,max_evaluations)
        if rank==0:
            raw=np.asarray(initial)
            if np.iscomplexobj(raw):raise ValueError('real initial state required')
            u=np.array(raw,dtype=np.float64,copy=True)
            if u.ndim!=1 or not u.size or not np.isfinite(u).all():raise ValueError('invalid initial state')
            if preconditioner_factory is not None and not callable(preconditioner_factory):raise TypeError('invalid preconditioner factory')
            if on_accept is not None and not callable(on_accept):raise TypeError('invalid on_accept')
    except Exception as exc:err=f'rank {rank}: {type(exc).__name__}: {exc}'
    setups=[(err,config)] if comm is None else comm.allgather((err,config))
    if any(e for e,_ in setups):raise RuntimeError('; '.join(e for e,_ in setups if e))
    if any(c!=setups[0][1] for _,c in setups):raise ValueError('inconsistent MPI controls')
    def share(x):return x if comm is None else comm.bcast(x if rank==0 else None,root=0)
    def synced(fn):
        error=None;value=None
        try:value=fn()
        except Exception as exc:error=f'rank {rank}: {type(exc).__name__}: {exc}'
        errors=[error] if comm is None else comm.allgather(error)
        if any(errors):raise RuntimeError('; '.join(e for e in errors if e))
        return value
    u=share(u if rank==0 else None);n=u.size;start,stop=n*rank//size,n*(rank+1)//size
    def rows(value,count):
        a=xp.asarray(value)
        if xp.iscomplexobj(a) or a.shape!=(count,) or not bool(host(xp.isfinite(a).all())):raise ArithmeticError('invalid field/JVP rows')
        return a
    solves=0
    def advance(t,x,h):
        nonlocal solves
        # Explicit field is evaluated once per substep, not each Newton call.
        base=synced(lambda:rows(xp.asarray(x[start:stop])+h*rows(explicit_rows(t,xp.asarray(x),start,stop),stop-start),stop-start) if start<stop else xp.empty(0,dtype=xp.float64))
        def residual(y,a,b):
            if (a,b)!=(start,stop):raise RuntimeError('row partition mismatch')
            return y[a:b]-base-h*rows(implicit_rows(t+h,y,a,b),b-a)
        def jvp(y,v,a,b):return v[a:b]-h*rows(implicit_jvp_rows(t+h,y,v,a,b),b-a)
        pc=synced(lambda:preconditioner_factory(t+h,h,x.copy()) if rank==0 and preconditioner_factory is not None else None)
        sol=synced(lambda:solve_newton_krylov_dev(residual,x if rank==0 else None,jvp_rows=jvp if implicit_jvp_rows is not None else None,comm=comm,candidate_backend=backend,gpu_device=gpu_device,rtol=0.,atol=nonlinear_atol,maxiter=max_newton,restart=restart,max_basis_bytes=max_basis_bytes,max_evaluations=max_evaluations,preconditioner=pc))
        solves+=1
        return share(np.asarray(sol.candidate,dtype=np.float64) if rank==0 and sol.converged else None)
    t=t0;h=initial_step;accepted=rejected=0;last=None
    for _ in range(max_attempts):
        if t==t1:break
        remaining=t1-t;step=min(h,remaining)
        if t+step==t or t+step/2==t or t+step/2==t+step:break
        full=advance(t,u,step)
        half=advance(t,u,step/2) if full is not None else None
        fine=advance(t+step/2,half,step/2) if half is not None else None
        if fine is not None:
            last=float(np.max(np.abs(fine-full)));tol=atol+rtol*max(float(np.max(np.abs(u))),float(np.max(np.abs(fine))))
            if not isfinite(last) or not isfinite(tol):raise ArithmeticError('nonfinite step discrepancy')
        if fine is not None and last<=tol:
            u=fine;t=t1 if step==remaining else t+step;accepted+=1
            synced(lambda:on_accept(t,u.copy()) if rank==0 and on_accept is not None else None)
            h=min(max_step,2*step) if last<tol/8 else step
        else:
            rejected+=1
            if step/2<min_step:break
            h=step/2
    return IMEXDEVResult(tuple(map(float,u)),t,accepted,rejected,solves,last,t==t1,'DEV_IMEX_CANDIDATE_PENDING' if t==t1 else 'DEV_IMEX_INCOMPLETE') if rank==0 else None


def verify_nonlinear_trajectory_dev(field_interval, jacobian_interval, initial, trajectory, *, bits=128, weights=None, tube_radius='0.1', max_segments=100000):
    """Exact forward piecewise-linear defect proof for u'=F(t,u).

    field_interval(T,X) must enclose F over the complete closed time/state
    rectangle; jacobian_interval(T,X) returns square RealIntervalCSR enclosing
    all spatial Jacobians there, including any uncertain parameters. Require
    continuous F and continuously differentiable in u on an open neighborhood.
    Positive integer weights define weighted infinity norm. Tube radius is
    physical weighted norm units. Stop at last proven endpoint if insufficient
    inclusion. All successful bounds remain DEV (not runtime certified).
    """
    if not callable(field_interval) or not callable(jacobian_interval):raise TypeError('interval callbacks required')
    bits=index(bits);limit=index(max_segments);radius=Fraction(tube_radius)
    Interval.point(0,bits)
    if limit<1 or radius<=0:raise ValueError('positive tube radius and segment cap required')
    initial=tuple(initial);n=len(initial)
    if n<1:raise ValueError('nonempty initial state required')
    B=1<<bits;w=_weights(weights,n);u=_vec(initial,n,bits)
    it=iter(trajectory)
    try:time,point=next(it)
    except StopIteration:raise ValueError('initial trajectory point required') from None
    t=Fraction(time);x=_point_candidate(point,n,bits)
    error=max(Fraction(max(abs(a.lo-z),abs(a.hi-z)),B*wi) for a,z,wi in zip(u,x,w))
    count=0;mu=defect=None
    def result(completed):
        pads=[-(-(error.numerator*B*wi)//error.denominator) for wi in w]
        enc=tuple(Interval(z-r,z+r,bits) for z,r in zip(x,pads))
        return NonlinearDefectDEVResult(enc,t,error,count,mu,defect,completed,'DEV_NONLINEAR_DEFECT_PENDING' if completed else 'DEV_NONLINEAR_DEFECT_INCOMPLETE')
    for time,point in it:
        if count>=limit:return result(False)
        end=Fraction(time);h=end-t
        if h<=0:raise ValueError('strictly increasing trajectory times required')
        if error>=radius:return result(False)
        y=_point_candidate(point,n,bits)
        T=Interval.bounds(t,end,bits)
        path=tuple(Interval(min(a,b),max(a,b),bits) for a,b in zip(x,y))
        pad=[-(-(radius.numerator*B*wi)//radius.denominator) for wi in w]
        tube=tuple(Interval(a.lo-r,a.hi+r,bits) for a,r in zip(path,pad))
        f=_vec(field_interval(T,path),n,bits)
        J=jacobian_interval(T,tube)
        if not isinstance(J,RealIntervalCSR) or J.n!=n or J.bits!=bits:raise ValueError('invalid interval Jacobian')
        mu=max(Fraction(sum(J.data[k].hi*w[i] if J.indices[k]==i else _mag(J.data[k])*w[J.indices[k]] for k in J.row(i)),B*w[i]) for i in range(n))
        defect=max(max(abs(a.lower-Fraction(b-z,B)/h),abs(a.upper-Fraction(b-z,B)/h))/wi for a,z,b,wi in zip(f,x,y,w))
        q=h*max(mu,Fraction(0))
        if q>=1:return result(False)
        bound=(error+h*defect)/(1-q)
        if bound>=radius:return result(False)
        x=y;t=end;error=bound;count+=1
    return result(True)
