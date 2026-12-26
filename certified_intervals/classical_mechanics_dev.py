"""Stage 71A development-only classical mechanics. Consistent caller units.
CPU FP64 candidates; independent CPU interval checks. No runtime certification.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from operator import index
from .core import Interval
from .calculus import DualInterval
from .linalg import Matrix
from .solvers import solve_linear_verified
from .generalized_hermitian_dev import solve_generalized_hermitian_dev
from .sparse_solvers_dev import _mag, _vec


def _array(x, shape=None):
    import numpy as np
    a=np.asarray(x)
    if np.iscomplexobj(a): raise ValueError('real values required')
    a=np.asarray(a,dtype=np.float64)
    if (shape is not None and a.shape!=shape) or not np.all(np.isfinite(a)):
        raise ValueError('invalid shape or nonfinite value')
    return a


def lagrangian_acceleration_dev(q,v,t,derivatives,*,max_dof=256):
    """derivatives(t,q,v) -> (L_q,L_vv,L_vq,L_vt), row i is momentum i.
    Regular C2 Lagrangian; nonsingular velocity Hessian assumed. FP64 only.
    """
    import numpy as np
    q=_array(q);v=_array(v,q.shape);t=float(t)
    if q.ndim!=1 or not 0<q.size<=index(max_dof) or not isfinite(t):raise ValueError('invalid state or cap')
    n=q.size;g,M,C,d=derivatives(t,q,v)
    g=_array(g,(n,));M=_array(M,(n,n));C=_array(C,(n,n));d=_array(d,(n,))
    return _array(np.linalg.solve(M,g-C@v-d),(n,))


@dataclass(frozen=True,slots=True)
class LagrangianAccelerationDEVResult:
    acceleration: tuple
    contraction: Fraction
    status: str='DEV_LAGRANGIAN_PROOF_PENDING'
    verification_certified: bool=False


def verify_lagrangian_acceleration_dev(q,v,t,gradient_q,momentum,*,bits=128,max_dof=64):
    """C2 L; gradient_q(t,q,v) encloses L_q; momentum(t,q,v)=L_v.
    Momentum must support DualInterval arguments and preserve derivatives.
    Differentiate supplied momentum (not nested AD of a scalar L).
    Entire real box verified using inherited Neumann linear-solve proof.
    Failure to establish nonsingularity raises; no trajectory claim.
    """
    q=tuple(q);v=tuple(v);n=len(q)
    if not 0<n<=index(max_dof) or len(v)!=n:raise ValueError('invalid dimensions')
    q=_vec(q,n,bits);v=_vec(v,n,bits);T=_vec((t,),1,bits)[0];X=(T,)+q+v
    g=_vec(tuple(gradient_q(T,q,v)),n,bits)
    if len(g)!=n:raise ValueError('gradient shape mismatch')
    zero=Interval.point(0,bits);one=Interval.point(1,bits);cols=[]
    for j in range(2*n+1):
        z=tuple(DualInterval(x,one if i==j else zero) for i,x in enumerate(X))
        p=tuple(momentum(z[0],z[1:n+1],z[n+1:]))
        if len(p)!=n or any(not isinstance(x,DualInterval) or x.bits!=bits for x in p):
            raise ValueError('momentum must return n matching dual intervals')
        cols.append(tuple(x.derivative for x in p))
    M=Matrix([[cols[n+1+j][i] for j in range(n)] for i in range(n)],bits=bits)
    rhs=tuple(g[i]-cols[0][i]-sum((cols[j+1][i]*v[j] for j in range(n)),zero) for i in range(n))
    r=solve_linear_verified(M,rhs,backend='cpu',use_mpi=False,proof_backend='cpu')
    if not r.family_invertible:raise ArithmeticError('regularity not established')
    return LagrangianAccelerationDEVResult(r.enclosure,r.gamma)


@dataclass(frozen=True,slots=True)
class RattleDEVResult:
    positions: object
    momenta: object
    iterations: int
    position_residual: float
    velocity_residual: float
    status: str='DEV_RATTLE_PENDING'
    verification_certified: bool=False


def rattle_step_dev(q,p,masses,force,constraints,jacobian,*,step,tolerance=1e-10,maxiter=32,max_dof=256):
    """One autonomous separable Hamiltonian RATTLE step, diagonal mass per DOF.
    Full-row-rank smooth holonomic constraints; initial state must satisfy both
    constraints to absolute tolerance. No projection on initial state, no fallback.
    Newton selects a local candidate root only, not a globally unique solution.
    """
    import numpy as np
    q=_array(q);p=_array(p,q.shape);m=_array(masses,q.shape);h=float(step);tol=float(tolerance);cap=index(maxiter)
    if q.ndim!=1 or not 0<q.size<=index(max_dof) or np.any(m<=0) or not isfinite(h) or h==0 or not isfinite(tol) or tol<=0 or cap<1:raise ValueError('invalid state or controls')
    inv=_array(1/m);g=_array(constraints(q));k=g.size;n=q.size
    if g.ndim!=1 or not 0<k<=n:raise ValueError('invalid constraint count')
    G=_array(jacobian(q),(k,n));norm=lambda a:float(np.max(np.abs(a)))
    if norm(g)>tol or norm(G@(inv*p))>tol:raise ValueError('initial constraints not satisfied')
    # Scaling multiplier as an impulse; avoids dividing by h in Newton solve.
    pfree=p+h*.5*_array(force(q),(n,));A=inv[:,None]*G.T;lam=np.zeros(k)
    for it in range(cap+1):
        ph=_array(pfree-G.T@lam);qn=_array(q+h*inv*ph);res=_array(constraints(qn),(k,));Gn=_array(jacobian(qn),(k,n))
        if norm(res)<=tol:break
        if it==cap:raise ArithmeticError('RATTLE position Newton budget exhausted')
        lam=_array(lam+np.linalg.solve(h*(Gn@A),res),(k,))
    # Tangency impulse at final position. No rank-deficient pseudo-inverse.
    pf=_array(ph+h*.5*_array(force(qn),(n,)))
    pn=_array(pf-Gn.T@np.linalg.solve((Gn*inv)@Gn.T,Gn@(inv*pf)),(n,))
    rp=norm(_array(constraints(qn),(k,)));rv=norm(Gn@(inv*pn))
    if not isfinite(rv) or rp>tol or rv>tol:raise ArithmeticError('RATTLE endpoint residual exceeds tolerance')
    return RattleDEVResult(qn,pn,it,rp,rv)


@dataclass(frozen=True,slots=True)
class ConstraintResidualDEVResult:
    position: tuple
    velocity: tuple
    max_position: Fraction
    max_velocity: Fraction
    status: str='DEV_CONSTRAINT_RESIDUAL_PENDING'
    verification_certified: bool=False


def verify_holonomic_residual_dev(q,p,masses,constraints_interval,jacobian_interval,*,bits=128,max_dof=256):
    """Enclose endpoint g(q) and G(q) M^-1 p; not a root existence proof."""
    q=tuple(q);n=len(q)
    if not 0<n<=index(max_dof):raise ValueError('dimension cap')
    q=_vec(q,n,bits);p=_vec(tuple(p),n,bits);m=_vec(tuple(masses),n,bits)
    if len(p)!=n or len(m)!=n or any(a.lower<=0 for a in m):raise ValueError('invalid masses or momenta')
    raw=tuple(constraints_interval(q));k=len(raw);g=_vec(raw,k,bits)
    if not 0<k<=n:raise ValueError('invalid constraint count')
    G=tuple(_vec(tuple(r),n,bits) for r in jacobian_interval(q))
    if len(G)!=k or any(len(r)!=n for r in G):raise ValueError('Jacobian shape mismatch')
    v=tuple(a/b for a,b in zip(p,m));z=Interval.point(0,bits)
    gv=tuple(sum((a*b for a,b in zip(row,v)),z) for row in G)
    return ConstraintResidualDEVResult(g,gv,Fraction(max(map(_mag,g)),1<<bits),Fraction(max(map(_mag,gv)),1<<bits))


@dataclass(frozen=True,slots=True)
class RigidBodyDEVResult:
    quaternion: object
    angular_momentum_body: object
    iterations: int
    midpoint_residual: float
    status: str='DEV_RIGID_BODY_PENDING'
    verification_certified: bool=False


def rigid_body_midpoint_step_dev(quaternion,L,inertia,*,step,tolerance=1e-12,maxiter=64):
    """Torque-free principal-axis body; scalar-first unit quaternion body->space.
    Implicit midpoint for Euler body momentum, Cayley quaternion update with
    same midpoint angular velocity. Bounded Picard iteration, fail on residual.
    No normalization of candidate, no claim of exact FP64 invariants.
    """
    import numpy as np
    q=_array(quaternion,(4,));L=_array(L,(3,));I=_array(inertia,(3,));h=float(step);tol=float(tolerance);cap=index(maxiter)
    if np.any(I<=0) or not isfinite(h) or h==0 or not isfinite(tol) or tol<=0 or cap<1 or abs(q@q-1)>tol:raise ValueError('invalid rigid-body data')
    z=L.copy()
    for it in range(cap+1):
        mid=(L+z)*.5;w=_array(mid/I);r=_array(z-L-h*np.cross(mid,w));err=float(np.max(np.abs(r)))
        if err<=tol:break
        if it==cap:raise ArithmeticError('rigid-body midpoint budget exhausted')
        z=_array(L+h*np.cross(mid,w))
    b=h*w/4;s=float(b@b);d=1+s
    if not isfinite(d):raise ArithmeticError('Cayley overflow')
    a=(1-s)/d;c=2*b/d
    qn=_array(np.r_[q[0]*a-q[1:]@c,q[0]*c+a*q[1:]+np.cross(q[1:],c)],(4,))
    if abs(qn@qn-1)>4*tol:raise ArithmeticError('quaternion norm drift exceeds tolerance')
    return RigidBodyDEVResult(qn,z,it,err)


def verify_rigid_body_invariants_dev(quaternion,L,inertia,*,bits=128):
    """Return interval (norm(q)^2-1, energy, |L|^2). Endpoint diagnostics only."""
    q=_vec(tuple(quaternion),4,bits);L=_vec(tuple(L),3,bits);I=_vec(tuple(inertia),3,bits)
    if len(q)!=4 or len(L)!=3 or len(I)!=3 or any(a.lower<=0 for a in I):raise ValueError('invalid rigid-body data')
    z=Interval.point(0,bits)
    return (sum((a.square() for a in q),z)-1,
            sum((a.square()/(2*b) for a,b in zip(L,I)),z),sum((a.square() for a in L),z))


def solve_normal_modes_dev(stiffness,mass,x0,**kwargs):
    """Reuse generalized Hermitian solver for Kx=omega^2 Mx at equilibrium.
    K Hermitian, M positive definite; negative eigenvalues signal candidate
    instability. No square root, ordering or stability certification here.
    """
    return solve_generalized_hermitian_dev(stiffness,mass,x0,**kwargs)
