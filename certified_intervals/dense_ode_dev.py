"""DEV embedded RK5(4), exact cubic dense reference paths and event exclusion.

Candidate errors are heuristic. Exact interval proofs require inclusion callbacks
and continuity/regularity assumptions; all certification flags remain false.
"""
from __future__ import annotations
from dataclasses import dataclass, field as dc_field
from fractions import Fraction
from math import isfinite
from operator import index
from .core import Interval
from .sparse_solvers_dev import RealIntervalCSR, _vec, _mag, _weights
from .distributed_proofs_dev import distributed_sparse_krawczyk_dev


@dataclass(frozen=True, slots=True)
class CubicHermiteSegmentDEV:
    """Exact rational endpoints and derivatives in physical time units."""
    t0: Fraction
    t1: Fraction
    y0: tuple[Fraction, ...]
    y1: tuple[Fraction, ...]
    f0: tuple[Fraction, ...]
    f1: tuple[Fraction, ...]
    _bernstein: tuple = dc_field(init=False,repr=False,compare=False)

    def __post_init__(self):
        for name in ('t0','t1'):
            object.__setattr__(self,name,Fraction(getattr(self,name)))
        for name in ('y0','y1','f0','f1'):
            object.__setattr__(self,name,tuple(map(Fraction,getattr(self,name))))
        if self.t1<=self.t0 or not self.y0 or any(len(v)!=len(self.y0) for v in (self.y1,self.f0,self.f1)):
            raise ValueError('positive duration and equal nonempty endpoint vectors required')

        h=self.t1-self.t0
        object.__setattr__(self,'_bernstein',tuple((a,a+h*c/3,b-h*d/3,b) for a,b,c,d in zip(self.y0,self.y1,self.f0,self.f1)))

    def _controls(self):
        return self._bernstein

    def _point(self,t,controls):
        s=(t-self.t0)/(self.t1-self.t0);r=1-s;h=self.t1-self.t0
        p=[];v=[]
        for a,b,c,d in controls:
            p.append(r*r*r*a+3*r*r*s*b+3*r*s*s*c+s*s*s*d)
            v.append(3*(r*r*(b-a)+2*r*s*(c-b)+s*s*(d-c))/h)
        return tuple(p),tuple(v)

    def point(self,t):
        t=Fraction(t)
        if not self.t0<=t<=self.t1:raise ValueError('no extrapolation')
        return self._point(t,self._controls())

    def enclose(self,a,b,*,bits=128):
        """Restricted Bernstein hull of p and p', no floating arithmetic."""
        a,b=Fraction(a),Fraction(b)
        if not self.t0<=a<=b<=self.t1:raise ValueError('outside segment')
        controls=self._controls();pa,va=self._point(a,controls);pb,vb=self._point(b,controls)
        h=b-a;P=[];V=[]
        for x,y,u,v in zip(pa,pb,va,vb):
            c=(x,x+h*u/3,y-h*v/3,y)
            d=(u,3*(c[2]-c[1])/h,v) if h else (u,)
            P.append(Interval.bounds(min(c),max(c),bits));V.append(Interval.bounds(min(d),max(d),bits))
        return tuple(P),tuple(V)


@dataclass(frozen=True, slots=True)
class RK45DEVResult:
    candidate: tuple[float, ...]
    time_reached: float
    accepted_steps: int
    rejected_steps: int
    field_evaluations: int
    last_scaled_error: float | None
    completed: bool
    status: str
    verification_certified: bool=False


def integrate_rk45_dev(field,initial,*,t0=0.,t1=1.,backend='cpu',gpu_device=None,
        initial_step=.01,min_step=1e-12,max_step=.1,atol=1e-9,rtol=1e-6,
        max_attempts=100000,on_accept=None):
    """Dormand-Prince 5(4), forward real ODE, FSAL; field(t,backend_vector).

    on_accept receives exact rational cubic reference constructed from FP64
    endpoint data; no trajectory retained. This is not DP's order-5 dense
    extension, nor a certified error estimate. GPU callbacks are rank-local.
    """
    import numpy as np
    if backend=='cpu':xp=np;host=np.asarray
    elif backend=='gpu':
        import cupy as xp
        count=xp.cuda.runtime.getDeviceCount();dev=(0 if count==1 else None) if gpu_device is None else index(gpu_device)
        if dev is None or not 0<=dev<count:raise ValueError('explicit valid GPU device required')
        xp.cuda.Device(dev).use();host=xp.asnumpy
    else:raise ValueError('backend must be cpu or gpu')
    t,t1,h,min_step,max_step,atol,rtol=map(float,(t0,t1,initial_step,min_step,max_step,atol,rtol))
    limit=index(max_attempts)
    if not all(map(isfinite,(t,t1,t1-t,h,min_step,max_step,atol,rtol))) or not (t<=t1 and 0<min_step<=h<=max_step and atol>0 and rtol>=0 and limit>0):raise ValueError('invalid controls')
    if not callable(field) or (on_accept is not None and not callable(on_accept)):raise TypeError('invalid callback')
    x=xp.asarray(initial)
    if x.ndim!=1 or not x.size or xp.iscomplexobj(x):raise ValueError('real nonempty vector required')
    x=x.astype(xp.float64,copy=True)
    def finite(a):
        if not bool(host(xp.isfinite(a).all())):raise ArithmeticError('nonfinite RK data')
        return a
    finite(x);calls=accepted=rejected=0;last=None;k1=None
    def evaluate(time,y):
        nonlocal calls
        finite(y);a=xp.asarray(field(time,y));calls+=1
        if a.shape!=x.shape or xp.iscomplexobj(a):raise ValueError('invalid field shape or dtype')
        return finite(a.astype(xp.float64,copy=True))
    # DP54 exact rational constants represented in FP64 for candidate only.
    nodes=(1/5,3/10,4/5,8/9,1.,1.)
    rows=((1/5,),(3/40,9/40),(44/45,-56/15,32/9),
          (19372/6561,-25360/2187,64448/6561,-212/729),
          (9017/3168,-355/33,46732/5247,49/176,-5103/18656),
          (35/384,0.,500/1113,125/192,-2187/6784,11/84))
    err=(35/384-5179/57600,0.,500/1113-7571/16695,125/192-393/640,
         -2187/6784+92097/339200,11/84-187/2100,-1/40)
    for _ in range(limit):
        if t==t1:break
        end=t1 if h>=t1-t else min(t1,t+h);step=end-t
        if step<=0 or not isfinite(step):break
        if k1 is None:k1=evaluate(t,x)
        k=[k1];y=None
        for c,row in zip(nodes,rows):
            y=x.copy()
            for a,v in zip(row,k):
                if a:y+=step*a*v
            k.append(evaluate(end if c==1 else min(end,max(t,t+c*step)),y))
        e=xp.zeros_like(x)
        for a,v in zip(err,k):
            if a:e+=step*a*v
        scale=finite(atol+rtol*xp.maximum(xp.abs(x),xp.abs(y)))
        last=float(host(xp.max(xp.abs(e)/scale)))
        if not isfinite(last):raise ArithmeticError('nonfinite embedded discrepancy')
        factor=5. if last==0 else max(.2,min(5.,.9*last**(-.2)))
        if last<=1:
            if on_accept is not None:
                on_accept(CubicHermiteSegmentDEV(t,end,tuple(map(float,host(x))),tuple(map(float,host(y))),tuple(map(float,host(k1))),tuple(map(float,host(k[-1])))))
            x=y;t=end;k1=k[-1];accepted+=1;h=min(max_step,max(min_step,step*factor))
        else:
            rejected+=1
            if step*min(.9,factor)<min_step:break
            h=step*min(.9,factor)
    return RK45DEVResult(tuple(map(float,host(x))),t,accepted,rejected,calls,last,t==t1,'DEV_RK45_CANDIDATE_PENDING' if t==t1 else 'DEV_RK45_INCOMPLETE')


@dataclass(frozen=True, slots=True)
class DenseSegmentProofDEV:
    segment: CubicHermiteSegmentDEV
    endpoint: tuple[Interval, ...] | None
    uniform_error_upper: Fraction | None
    log_norm_upper: Fraction
    defect_upper: Fraction
    weights: tuple[int, ...]
    bits: int
    inclusion_met: bool
    status: str
    verification_certified: bool=False


def _pad(P,r,w,bits):
    return tuple(Interval.bounds(a.lower-r*wi,a.upper+r*wi,bits) for a,wi in zip(P,w))


def verify_dense_segment_dev(segment,initial,field_interval,jacobian_interval,*,bits=128,
        weights=None,tube_radius='0.1',subcells=16,max_subcells=4096):
    """Reuse Stage58 weighted logarithmic-norm defect theorem for cubic p.

    F continuous and C1 in u on neighborhood of whole tube; callbacks enclose
    F(T,P), J(T,tube) for all time/state points, including outward rounding.
    Exact rational error arithmetic; successful inclusion is DEV only.
    """
    if not isinstance(segment,CubicHermiteSegmentDEV):raise TypeError('cubic segment required')
    if not callable(field_interval) or not callable(jacobian_interval):raise TypeError('interval callbacks required')
    bits=index(bits);Interval.point(0,bits);n=len(segment.y0);w=_weights(weights,n);B=1<<bits
    radius=Fraction(tube_radius);cells=index(subcells);cap=index(max_subcells)
    if radius<=0 or not 1<=cells<=cap:raise ValueError('positive radius and bounded subcell count required')
    u=_vec(initial,n,bits);e0=max(max(abs(a.lower-x),abs(a.upper-x))/wi for a,x,wi in zip(u,segment.y0,w))
    h=segment.t1-segment.t0;D=Fraction(0);mu=None
    for i in range(cells):
        a=segment.t0+h*i/cells;b=segment.t0+h*(i+1)/cells
        T=Interval.bounds(a,b,bits);P,V=segment.enclose(a,b,bits=bits)
        f=_vec(field_interval(T,P),n,bits);J=jacobian_interval(T,_pad(P,radius,w,bits))
        if not isinstance(J,RealIntervalCSR) or J.n!=n or J.bits!=bits:raise ValueError('invalid interval Jacobian')
        # Same weighted row log norm as Stage58; missing diagonal is zero.
        m=max(Fraction(sum(J.data[k].hi*w[j] if J.indices[k]==j else _mag(J.data[k])*w[J.indices[k]] for k in J.row(j)),B*w[j]) for j in range(n))
        mu=m if mu is None else max(mu,m)
        D=max(D,max((a-b).magnitude/wi for a,b,wi in zip(f,V,w)))
    q=h*max(mu,Fraction(0));E=(e0+h*D)/(1-q) if q<1 else None
    ok=E is not None and E<radius
    end=tuple(Interval.bounds(x-E*wi,x+E*wi,bits) for x,wi in zip(segment.y1,w)) if ok else None
    return DenseSegmentProofDEV(segment,end,E if ok else None,mu,D,w,bits,ok,'DEV_DENSE_DEFECT_PENDING' if ok else 'DEV_DENSE_DEFECT_INCONCLUSIVE')


@dataclass(frozen=True, slots=True)
class DenseTrajectoryDEVResult:
    endpoint: tuple[Interval, ...]
    time_reached: Fraction | None
    segments: int
    completed: bool
    status: str
    verification_certified: bool=False


def verify_dense_trajectory_dev(segments,initial,field_interval,jacobian_interval,*,bits=128,max_segments=100000,on_verified=None,**kwargs):
    """Stream contiguous segments; outward endpoint enclosures feed next proof.
    No stored history unless caller retains per-segment proofs via callback.
    """
    cap=index(max_segments);initial=tuple(initial);bits=index(bits)
    if cap<1 or not initial or (on_verified is not None and not callable(on_verified)):raise ValueError('invalid trajectory controls')
    enc=_vec(initial,len(initial),bits);t=None;last=None;count=0;complete=True
    for s in segments:
        if count>=cap:complete=False;break
        if not isinstance(s,CubicHermiteSegmentDEV):raise TypeError('cubic segment required')
        if last is not None and (s.t0!=t or s.y0!=last):raise ValueError('discontinuous reference trajectory')
        if t is None:t=s.t0
        proof=verify_dense_segment_dev(s,enc,field_interval,jacobian_interval,bits=bits,**kwargs)
        if not proof.inclusion_met:complete=False;break
        enc=proof.endpoint;t=s.t1;last=s.y1;count+=1
        if on_verified is not None:on_verified(proof)
    if not count:complete=False
    return DenseTrajectoryDEVResult(enc,t,count,complete,'DEV_DENSE_TRAJECTORY_PENDING' if complete else 'DEV_DENSE_TRAJECTORY_INCOMPLETE')


@dataclass(frozen=True, slots=True)
class EventIsolationDEVResult:
    possible_windows: tuple[tuple[Fraction,Fraction], ...]
    existence_bracket: tuple[Fraction,Fraction] | None
    width_target_met: bool
    evaluations: int
    status: str
    verification_certified: bool=False


def isolate_dense_event_dev(proof,event_interval,*,time_tolerance='1e-6',max_cells=4096):
    """Exclude intervals only when g(T, true-state tube) excludes zero.

    Continuity of g(t,u(t)) required for opposite-endpoint sign existence.
    Windows cover ALL possible zeros of every trajectory admitted by proof;
    each window is not an existence or uniqueness claim. Exact rational times.
    """
    if not isinstance(proof,DenseSegmentProofDEV) or not proof.inclusion_met or proof.uniform_error_upper is None:raise ValueError('successful dense segment inclusion required')
    if not callable(event_interval):raise TypeError('event inclusion callback required')
    tol=Fraction(time_tolerance);cap=index(max_cells)
    if tol<=0 or cap<1:raise ValueError('positive time tolerance and cell cap required')
    s=proof.segment;bits=proof.bits;calls=0;E=proof.uniform_error_upper
    def g(a,b):
        nonlocal calls
        P,_=s.enclose(a,b,bits=bits);v=event_interval(Interval.bounds(a,b,bits),_pad(P,E,proof.weights,bits));calls+=1
        if not isinstance(v,Interval) or v.bits!=bits:raise ValueError('event must return same-precision Interval')
        return v
    left=g(s.t0,s.t0);right=g(s.t1,s.t1)
    bracket=(s.t0,s.t1) if (left.hi<0<right.lo or right.hi<0<left.lo) else None
    stack=[(s.t0,s.t1)];out=[];leaves=1
    while stack:
        a,b=stack.pop();v=g(a,b)
        if v.lo>0 or v.hi<0:continue
        if b-a<=tol or leaves>=cap:out.append((a,b));continue
        m=(a+b)/2;leaves+=1;stack.extend(((m,b),(a,m)))
    out.sort()
    if bracket is not None:
        if not out:raise ArithmeticError('event exclusion contradicts endpoint signs')
        bracket=(out[0][0],out[-1][1])
    return EventIsolationDEVResult(tuple(out),bracket,all(b-a<=tol for a,b in out),calls,'DEV_EVENT_ISOLATION_PENDING')


def verify_dae_algebraic_box_dev(R,time,differential_box,algebraic_box,constraint_interval,algebraic_jacobian_interval,*,weights=None,max_row_nnz=65536,max_row_products=1000000):
    """Parametric Krawczyk adapter for 0=g(t,y,z), fixed dyadic inverse R.

    All t,y parameters in the supplied boxes, z in algebraic_box. Require
    g continuous and C1 in all variables on an open neighborhood and rigorous
    inclusion callbacks g(T,Y,Z), g_z(T,Y,Z). Both returned diagnostics
    strict_inclusion and contraction_below_one must hold for the conditional
    unique algebraic branch in the box. Does not prove a DAE trajectory, a
    supplied initial point's consistency, or the reduced ODE Jacobian.
    """
    if not isinstance(R,RealIntervalCSR):raise TypeError('point CSR inverse required')
    if not callable(constraint_interval) or not callable(algebraic_jacobian_interval):raise TypeError('interval callbacks required')
    bits=R.bits;B=1<<bits
    if not isinstance(time,Interval) or time.bits!=bits:raise ValueError('time must be same-precision Interval')
    y=tuple(differential_box);Y=_vec(y,len(y),bits);Z=_vec(algebraic_box,R.n,bits)
    if not Y:raise ValueError('nonempty differential state required')
    # Identical exact dyadic midpoint convention to Stage56.
    center=tuple(Interval.point(Fraction((a.lo+a.hi)//2,B),bits) for a in Z)
    F=_vec(constraint_interval(time,Y,center),R.n,bits)
    J=algebraic_jacobian_interval(time,Y,Z)
    return distributed_sparse_krawczyk_dev(R,J,F,Z,weights=weights,backend='cpu',max_row_nnz=max_row_nnz,max_row_products=max_row_products)
