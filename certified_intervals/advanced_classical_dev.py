"""Stage 71L bounded classical mechanics. DEV candidates and conditional proofs.
All quantities use consistent caller units; no runtime certification.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as Q
from math import isfinite
from operator import index
from .core import Interval
from .quantum_primitives_dev import _iv, _q
from .physics_extensions_dev import _bounded, _dense_csr
from .distributed_proofs_dev import distributed_sparse_krawczyk_dev
from .hamiltonian_md_dev import _backend, _finite
from .mhd_ct_dev import _agree
from .linalg import Matrix
from .solvers import solve_linear_verified


def _local(comm, call):
    """Independent rank-local batches. All ranks enter once; no state gathers."""
    if comm is None: return call()
    out=None;err=None
    try: out=call()
    except Exception as e: err=f'{type(e).__name__}: {e}'
    _agree(comm,err)
    return out


def _real(x,xp):
    a=xp.asarray(x)
    if xp.iscomplexobj(a):raise ValueError('real input required')
    return _finite(xp.asarray(a,dtype=xp.float64),xp)


def _admit(n,cap,words):
    if n<=0 or index(cap)<8*words*n:raise ValueError('logical workspace cap exceeded')


@dataclass(frozen=True,slots=True)
class SymplecticMapDEVResult:
    defect_upper: Q
    exactly_symplectic: bool
    status: str='DEV_SYMPLECTIC_MAP_PENDING'
    verification_certified: bool=False


def verify_affine_symplectic_dev(matrix,*,max_dof=64):
    """Exact rational point matrix in (q,p) order; translation arbitrary.
    Computes ||A^T J A-J||_infinity with J=[[0,I],[-I,0]].
    Floats are their exact binary values; no tolerance-based equality claim.
    """
    cap=2*index(max_dof);A=tuple(tuple(_q(a) for a in _bounded(row,cap)) for row in _bounded(matrix,cap));n=len(A)
    if n%2 or any(len(row)!=n for row in A):raise ValueError('even square matrix required')
    m=n//2;rows=[Q(0)]*n
    for i in range(n):
        for j in range(i+1,n):
            v=sum((A[k][i]*A[k+m][j]-A[k+m][i]*A[k][j] for k in range(m)),Q(0))
            if j==i+m:v-=1
            v=abs(v);rows[i]+=v;rows[j]+=v
    d=max(rows);return SymplecticMapDEVResult(d,d==0)


@dataclass(frozen=True,slots=True)
class ActionAngleDEVResult:
    position: object
    momentum: object
    action: object
    angle: object
    status: str='DEV_ACTION_ANGLE_PENDING'
    verification_certified: bool=False


def harmonic_action_angle_dev(q,p,mass,omega,*,step=0.,backend='cpu',gpu_device=None,comm=None,max_workspace_bytes=256*1024**2):
    """Independent positive-frequency oscillators, broadcast mass/frequency.
    q,p same nonempty shape; phase atan2(-p/sqrt(m*w),sqrt(m*w)*q).
    Undefined phase at zero action returned as NaN; all other outputs finite.
    MPI independent shards, not coupled spatial modes. Returned local arrays.
    """
    def run():
        xp=_backend(backend,gpu_device);x=_real(q,xp);y=_real(p,xp);h=float(step)
        if x.shape!=y.shape or not isfinite(h):raise ValueError('shape or step')
        _admit(x.size,max_workspace_bytes,24)
        m=xp.broadcast_to(_real(mass,xp),x.shape);w=xp.broadcast_to(_real(omega,xp),x.shape)
        if bool(xp.any((m<=0)|(w<=0)).item()):raise ValueError('positive mass and frequency required')
        a=_finite(xp.sqrt(m*w),xp)
        if bool(xp.any(a<=0).item()):raise ArithmeticError('scale underflow')
        u=_finite(a*x,xp);v=_finite(y/a,xp);phi=_finite(h*w,xp)
        c=xp.cos(phi);s=xp.sin(phi);U=u*c+v*s;V=v*c-u*s
        I=_finite((u*u+v*v)*.5,xp);ang=xp.where((U==0)&(V==0),xp.nan,xp.arctan2(-V,U))
        return ActionAngleDEVResult(_finite(U/a,xp),_finite(V*a,xp),I,ang)
    return _local(comm,run)


def verify_harmonic_action_dev(q,p,mass,omega,*,bits=128):
    """One oscillator action enclosure, I=H/omega; no angle branch claim."""
    x,y,m,w=(_iv(a,bits) for a in (q,p,mass,omega))
    if m.lo<=0 or w.lo<=0:raise ValueError('positive mass/frequency required')
    a=m*w
    if a.lo<=0:raise ArithmeticError('scale lower unresolved; increase bits')
    return (a*x.square()+y.square()/a)/2


@dataclass(frozen=True,slots=True)
class ForcedRigidBodyDEVResult:
    quaternion: object
    momentum_body: object
    iterations: int
    midpoint_residual: float
    status: str='DEV_FORCED_RIGID_BODY_PENDING'
    verification_certified: bool=False


def forced_rigid_body_step_dev(quaternion,momentum,inertia,torque_body,*,step,tolerance=1e-12,maxiter=64,backend='cpu',gpu_device=None,comm=None,max_workspace_bytes=256*1024**2):
    """Independent principal-axis bodies, prescribed constant midpoint body torque.
    Shapes (...,4), (...,3), broadcast positive inertia and torque (...,3).
    Picard solve of Euler midpoint, norm-preserving Cayley quaternion map.
    No attitude-dependent torque callback or certification of exact flow.
    """
    def run():
        xp=_backend(backend,gpu_device);q=_real(quaternion,xp);L=_real(momentum,xp)
        h=float(step);tol=float(tolerance);cap=index(maxiter)
        if L.ndim<1 or L.shape[-1]!=3 or q.shape!=L.shape[:-1]+(4,) or not isfinite(h) or h==0 or not isfinite(tol) or tol<=0 or cap<1:raise ValueError('invalid body state or controls')
        _admit(L.size,max_workspace_bytes,40)
        I=xp.broadcast_to(_real(inertia,xp),L.shape);tau=xp.broadcast_to(_real(torque_body,xp),L.shape)
        if bool(xp.any(I<=0).item()) or bool(xp.any(xp.abs(xp.sum(q*q,axis=-1)-1)>tol).item()):raise ValueError('positive inertia and normalized quaternion required')
        inv=_finite(1/I,xp);z=L.copy()
        for it in range(cap+1):
            mid=(L+z)*.5;w=mid*inv;rhs=L+h*(xp.cross(mid,w)+tau)
            err=float(xp.max(xp.abs(z-rhs)).item())
            if not isfinite(err):raise ArithmeticError('nonfinite midpoint residual')
            if err<=tol:break
            if it==cap:raise ArithmeticError('forced midpoint budget exhausted')
            z=rhs
        b=h*w/4;s=xp.sum(b*b,axis=-1,keepdims=True);d=_finite(1+s,xp);a=(1-s)/d;c=2*b/d
        q0=q[...,:1];qv=q[...,1:];qn=_finite(xp.concatenate((q0*a-xp.sum(qv*c,axis=-1,keepdims=True),q0*c+a*qv+xp.cross(qv,c)),axis=-1),xp)
        if bool(xp.any(xp.abs(xp.sum(qn*qn,axis=-1)-1)>4*tol).item()):raise ArithmeticError('quaternion norm drift')
        return ForcedRigidBodyDEVResult(qn,_finite(z,xp),it,err)
    return _local(comm,run)


def verify_forced_body_work_dev(initial,final,inertia,torque_body,*,step,bits=128):
    """Endpoint energy-work defect enclosure of the represented midpoint equation.
    Does not prove the nonlinear midpoint root or torque interpolation accuracy.
    """
    L,Z,I,tau=(tuple(_iv(a,bits) for a in _bounded(v,3)) for v in (initial,final,inertia,torque_body))
    if any(len(v)!=3 for v in (L,Z,I,tau)) or any(a.lo<=0 for a in I):raise ValueError('three positive principal inertias required')
    h=_iv(step,bits);zero=Interval.point(0,bits)
    return sum(((b.square()-a.square())/(2*c)-h*d*(a+b)/(2*c) for a,b,c,d in zip(L,Z,I,tau)),zero)


@dataclass(frozen=True,slots=True)
class PlanarImpactDEVResult:
    position: tuple
    momentum: tuple
    impact_time: Q|None
    energy_loss: Q
    status: str='DEV_PLANAR_IMPACT_PENDING'
    verification_certified: bool=False


def planar_impact_step_dev(q,p,mass,normal,offset,*,step,restitution=1,max_dof=64):
    """Exact rational free flight in halfspace n.q>=offset, stationary frictionless plane.
    Single point particle, scalar mass>0, 0<=e<=1; at most one incoming impact.
    Zero normal velocity on plane stays tangent, no friction or sustained forces.
    """
    x,y,n=(tuple(_q(a) for a in _bounded(v,max_dof)) for v in (q,p,normal));m,b,h,e=map(_q,(mass,offset,step,restitution))
    if len(x)!=len(y) or len(x)!=len(n) or m<=0 or h<0 or not 0<=e<=1:raise ValueError('invalid planar impact data')
    dot=lambda a,b:sum((u*v for u,v in zip(a,b)),Q(0))
    nn=dot(n,n);gap=dot(n,x)-b;pn=dot(n,y)
    if nn<=0 or gap<0:raise ValueError('nonzero normal and feasible initial position required')
    t=-m*gap/pn if pn<0 else None
    if t is None or t>h:return PlanarImpactDEVResult(tuple(a+h*v/m for a,v in zip(x,y)),y,None,Q(0))
    z=tuple(v-(1+e)*pn*a/nn for v,a in zip(y,n));out=tuple(a+t*v/m+(h-t)*w/m for a,v,w in zip(x,y,z));loss=(1-e*e)*pn*pn/(2*m*nn)
    return PlanarImpactDEVResult(out,z,t,loss)


@dataclass(frozen=True,slots=True)
class RattleStepProofDEVResult:
    positions: tuple
    momenta: tuple
    position_contraction: Q
    velocity_contraction: Q
    status: str='DEV_RATTLE_STEP_PROOF_PENDING'
    verification_certified: bool=False


def verify_rattle_step_dev(q,p,masses,impulse_box,force,constraints,jacobian,*,step,bits=128,max_dof=64):
    """Enclose a local RATTLE step for each initial state in supplied boxes.
    Caller establishes initial holonomic/tangent constraints, constant diagonal
    masses, C1 constraint Jacobian consistency and smooth force. No continuum
    proof. Impulse box encloses position multiplier; strict inclusion required.
    Returned endpoint boxes can be used for successive conditional step proofs.
    """
    import numpy as np
    ncap=index(max_dof);x,y,m=(tuple(_iv(a,bits) for a in _bounded(v,ncap)) for v in (q,p,masses));n=len(x)
    B=tuple(_iv(a,bits) for a in _bounded(impulse_box,n));k=len(B);h=_iv(step,bits);zero=Interval.point(0,bits)
    if len(y)!=n or len(m)!=n or any(a.lo<=0 for a in m) or h.lower<=0<=h.upper:raise ValueError('invalid RATTLE state/step')
    def vec(v,size):
        a=tuple(_iv(z,bits) for z in _bounded(v,size))
        if len(a)!=size:raise ValueError('callback vector dimension')
        return a
    def G(q):
        a=tuple(vec(row,n) for row in _bounded(jacobian(q),k))
        if len(a)!=k:raise ValueError('callback Jacobian dimension')
        return a
    G0=G(x);inv=tuple(1/a for a in m);free=tuple(a+h*b/2 for a,b in zip(y,vec(force(x),n)))
    def state(lam):
        ph=tuple(free[i]-sum((G0[j][i]*lam[j] for j in range(k)),zero) for i in range(n))
        return tuple(x[i]+h*inv[i]*ph[i] for i in range(n)),ph
    center=tuple(Interval((a.lo+a.hi)//2,(a.lo+a.hi)//2,bits) for a in B)
    X,_=state(B);GX=G(X);F=vec(constraints(state(center)[0]),k)
    A=tuple(tuple(-h*sum((GX[i][l]*inv[l]*G0[j][l] for l in range(n)),zero) for j in range(k)) for i in range(k))
    R=np.linalg.inv(np.array([[float(a.midpoint) for a in row] for row in A]));_finite(R,np);scale=1<<bits
    def point(v):
        t=(Q(float(v))*scale).__floor__();return Interval(t,t,bits)
    proof=distributed_sparse_krawczyk_dev(_dense_csr(tuple(tuple(point(a) for a in row) for row in R),bits),_dense_csr(A,bits),F,B,backend='cpu')
    if not proof.strict_inclusion or not proof.contraction_below_one:raise ArithmeticError('position impulse root not established')
    X,ph=state(proof.image);GX=G(X);pf=tuple(a+h*b/2 for a,b in zip(ph,vec(force(X),n)))
    C=Matrix([[sum((GX[i][l]*inv[l]*GX[j][l] for l in range(n)),zero) for j in range(k)] for i in range(k)],bits=bits)
    rhs=tuple(sum((GX[i][l]*inv[l]*pf[l] for l in range(n)),zero) for i in range(k))
    r=solve_linear_verified(C,rhs,backend='cpu',use_mpi=False,proof_backend='cpu')
    if not r.family_invertible:raise ArithmeticError('tangency multiplier regularity not established')
    pn=tuple(pf[l]-sum((GX[j][l]*r.enclosure[j] for j in range(k)),zero) for l in range(n))
    return RattleStepProofDEVResult(X,pn,proof.contraction_upper,r.gamma)
