"""DEV stationary solvers and SCF mixing. Candidate convergence is not a proof.
Exact real CSR Richardson contraction independently bounds the solution family.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from operator import index
from .core import Interval
from .sparse_solvers_dev import RealIntervalCSR, _vec, _weights, _midpoint_raw
from .hermitian_krylov_dev import _Ops
from .periodic_fft_dev import PeriodicFFTDEV

@dataclass(frozen=True, slots=True)
class StationaryDEVResult:
    local_vector: object
    residual_norm: float
    converged: bool
    iterations: int
    method: str
    status: str = 'DEV_STATIONARY_PENDING'
    verification_certified: bool = False

@dataclass(frozen=True, slots=True)
class RichardsonProofDEVResult:
    enclosure: tuple[Interval,...] | None
    contraction_upper: Fraction
    weighted_error_upper: Fraction | None
    status: str
    verification_certified: bool = False

@dataclass(frozen=True, slots=True)
class SCFMixingDEVResult:
    local_vector: object
    residual_norm: float
    converged: bool
    iterations: int
    history_resets: int
    method: str
    status: str = 'DEV_SCF_MIXING_PENDING'
    verification_certified: bool = False


def _inputs(o,b,x0,controls):
    xp=o.xp
    try:
        b=xp.asarray(b); x=xp.zeros_like(b) if x0 is None else xp.asarray(x0)
        good=b.ndim==1 and b.size>0 and x.shape==b.shape and bool(o.host(xp.isfinite(b).all() & xp.isfinite(x).all()))
        complex_=bool(xp.iscomplexobj(b) or xp.iscomplexobj(x))
    except Exception: good=False; complex_=False
    sig=(good,complex_,controls)
    if o.comm is not None:
        signatures=o.comm.allgather(sig)
        good=good and all(v==sig for v in signatures)
    # Even invalid ranks must participate in the same collective.
    if not good: raise ValueError('invalid or inconsistent vector/controls')
    dtype=xp.complex128 if complex_ else xp.float64
    return b.astype(dtype)[:,None],x.astype(dtype)[:,None]


def _norm(o,v):
    return float(o.host(o.xp.sqrt(o.sum(o.xp.sum(abs(v)**2)))).item())


def _controls(maxiter,rtol,atol):
    maxiter=index(maxiter)
    if maxiter<1 or not all(isfinite(t) and t>=0 for t in (rtol,atol)): raise ValueError('invalid stopping controls')
    return maxiter


def solve_stationary_dev(A,b,x0=None,*,method='richardson',preconditioner=None,
        omega=1.,spectral_bounds=None,backend='cpu',comm=None,gpu_device=None,
        maxiter=1000,rtol=1e-10,atol=1e-12):
    """Real/complex FP64 Richardson or Chebyshev semi-iteration.
    A and fixed linear inverse-preconditioner callbacks take (n_local,1).
    Chebyshev requires caller-established spectrum [a,b] of M^-1 A, SPD
    in a suitable metric; supplied bounds are not certified by this routine.
    """
    maxiter=_controls(maxiter,rtol,atol)
    if method not in ('richardson','chebyshev') or not isfinite(omega) or omega<=0: raise ValueError('invalid method/omega')
    bounds=None
    if method=='chebyshev':
        if spectral_bounds is None: raise ValueError('positive spectral bounds required')
        a,beta=map(float,spectral_bounds); bounds=(a,beta)
        if not isfinite(a) or not isfinite(beta) or not 0<a<=beta: raise ValueError('invalid spectral interval')
        d=a/2+beta/2; c=beta/2-a/2; ratio=c/d
    o=_Ops(backend,comm,gpu_device); xp=o.xp
    b,x=_inputs(o,b,x0,(method,omega,bounds,maxiter,rtol,atol,preconditioner is not None)); bn=_norm(o,b); p=None; rho=None
    for it in range(maxiter+1):
        r=b-o.apply(A,x); rn=_norm(o,r)
        if not isfinite(rn): raise ArithmeticError('nonfinite residual')
        if rn<=atol+rtol*bn or it==maxiter:
            return StationaryDEVResult(o.host(x)[:,0],rn,rn<=atol+rtol*bn,it,method)
        z=r if preconditioner is None else o.apply(preconditioner,r,count=False)
        if method=='richardson': p=omega*z
        elif it==0 or ratio==0: p=z/d; rho=ratio
        else:
            # rho=T_(k-1)(d/c)/T_k(d/c); avoid explicitly forming d/c.
            newrho=ratio/(2-ratio*rho)
            p=newrho*rho*p+(2/(d*(2-ratio*rho)))*z; rho=newrho
        x=x+p
    raise AssertionError('unreachable')


def verify_richardson_contraction_dev(A,b,candidate,*,inverse_diagonal=None,omega=1,weights=None):
    """Independent exact real interval proof. D is fixed rational diagonal.
    q=||I-omega D A||_w<1 implies invertibility of all A and bounds error.
    Candidate is the midpoint of its binary enclosure, not original FP value.
    """
    if not isinstance(A,RealIntervalCSR): raise TypeError('RealIntervalCSR required')
    n,bits=A.n,A.bits; B=1<<bits; w=_weights(weights,n)
    def scalars(v): return tuple(t.item() if hasattr(t,"item") else t for t in v)
    rhs=_vec(scalars(b),n,bits); x=tuple(_midpoint_raw(v) for v in _vec(scalars(candidate),n,bits))
    d=(Fraction(1),)*n if inverse_diagonal is None else tuple(Fraction(v) for v in scalars(inverse_diagonal))
    omega=Fraction(omega)
    if len(d)!=n or any(v==0 for v in d) or omega<=0: raise ValueError('nonzero fixed inverse diagonal and positive omega required')
    q=Fraction(0); eta=Fraction(0)
    for i in range(n):
        factor=omega*d[i]; row=Fraction(0); diag_seen=False; lo=hi=0
        for j in A.row(i):
            col=A.indices[j]; a=A.data[j]; u,v=sorted((factor*a.lo/B,factor*a.hi/B))
            if col==i: u,v=1-v,1-u; diag_seen=True
            row+=max(abs(u),abs(v))*w[col]
            u,v=sorted((a.lo*x[col],a.hi*x[col]));lo+=u;hi+=v
        if not diag_seen: row+=w[i]
        q=max(q,row/w[i]); eta=max(eta,abs(factor)*Fraction(max(abs(rhs[i].lo*B-hi),abs(rhs[i].hi*B-lo)),B*B*w[i]))
    if q>=1: return RichardsonProofDEVResult(None,q,None,'DEV_RICHARDSON_INCONCLUSIVE')
    e=eta/(1-q); enclosure=[]
    for i in range(n):
        a=e*w[i]*B; radius=-((-a.numerator)//a.denominator)
        enclosure.append(Interval(x[i]-radius,x[i]+radius,bits))
    return RichardsonProofDEVResult(tuple(enclosure),q,e,'DEV_RICHARDSON_PROOF_PENDING')


class KerkerPreconditionerDEV:
    """Periodic discrete Kerker filter L(L+q0^2 I)^-1. Real local slabs.
    Uses inherited FFT implementation, not a native FFTW replacement.
    Zero mode is suppressed; caller must enforce total charge separately.
    """
    def __init__(self,shape,*,q0_squared=1.,weights=None,backend='cpu',comm=None,gpu_device=None):
        if not isfinite(float(q0_squared)) or float(q0_squared)<=0: raise ValueError('positive q0_squared required')
        self.fft=PeriodicFFTDEV(shape,weights=weights,shift=q0_squared,backend=backend,comm=comm,gpu_device=gpu_device)
    def apply(self,r):
        x=self.fft._input(r); return x-float(self.fft.shift)*self.fft._apply(x)
    def __call__(self,r):
        if r.ndim!=2 or r.shape[1]!=1: raise ValueError('column vector required')
        return self.apply(r[:,0].reshape(self.fft.local_shape)).reshape(-1,1)


def solve_scf_mixing_dev(mapping,x0,*,method='pulay',preconditioner=None,beta=.3,
        history=8,regularization=1e-12,max_step_ratio=10.,reset_growth=4.,
        backend='cpu',comm=None,gpu_device=None,maxiter=200,rtol=1e-8,atol=1e-10):
    """SCF fixed-point iteration x=G(x). Raw residual gates acceptance.
    Preconditioner takes a local column. Pulay uses affine combinations of
    damped iterates; Anderson type II uses residual differences. Complex
    candidates use real coefficients to minimize the complex residual norm.
    """
    maxiter=_controls(maxiter,rtol,atol); history=index(history)
    if method not in ('linear','pulay','anderson') or history<1 or not 0<beta<=1 or not isfinite(regularization) or regularization<0 or not isfinite(max_step_ratio) or max_step_ratio<1 or not isfinite(reset_growth) or reset_growth<=1: raise ValueError('invalid mixing controls')
    o=_Ops(backend,comm,gpu_device); xp,np=o.xp,o.np
    _,x=_inputs(o,x0,x0,(method,beta,history,regularization,max_step_ratio,reset_growth,maxiter,rtol,atol,preconditioner is not None))
    hist=[]; resets=0; previous=None; reference=None
    def root(fn):
        payload=None
        if o.rank==0:
            try: payload=(True,fn())
            except Exception as exc: payload=(False,str(exc))
        if comm is not None: payload=comm.bcast(payload,root=0)
        if not payload[0]: raise ArithmeticError(payload[1])
        return payload[1]
    for it in range(maxiter+1):
        r=o.apply(mapping,x)-x; rn=_norm(o,r)
        if not isfinite(rn): raise ArithmeticError('nonfinite SCF residual')
        if reference is None: reference=rn
        if rn<=atol+rtol*reference or it==maxiter:
            return SCFMixingDEVResult(o.host(x)[:,0],rn,rn<=atol+rtol*reference,it,resets,method)
        z=r if preconditioner is None else o.apply(preconditioner,r,count=False)
        if previous is not None and rn>reset_growth*previous: hist.clear(); resets+=1
        previous=rn; step=beta*z
        if method!='linear':
            hist.append((x,z))
            if len(hist)>history: hist.pop(0)
            if len(hist)>1:
                xx=xp.concatenate([a for a,_ in hist],axis=1); zz=xp.concatenate([a for _,a in hist],axis=1)
                if method=='pulay':
                    g=o.host(o.gram(zz,zz)).real; m=len(hist)
                    def weights():
                        scale=max(float(np.max(abs(g))),np.finfo(float).tiny)
                        a=np.zeros((m+1,m+1)); a[:m,:m]=(g+g.T)*(.5/scale)+regularization*np.eye(m); a[m,:m]=a[:m,m]=1
                        b=np.zeros(m+1); b[m]=1; c=np.linalg.lstsq(a,b,rcond=None)[0][:m]
                        return c if np.isfinite(c).all() and abs(c.sum()-1)<1e-8 else np.eye(m)[-1]
                    step=(xx+beta*zz)@xp.asarray(root(weights))[:,None]-x
                else:
                    dx=xx[:,1:]-xx[:,:-1]; dz=zz[:,1:]-zz[:,:-1]; g=o.host(o.gram(dz,dz)).real; rhs=o.host(o.gram(dz,z)).real[:,0]
                    def coeff():
                        scale=max(float(np.max(abs(g))),np.finfo(float).tiny)
                        return np.linalg.lstsq((g+g.T)*(.5/scale)+regularization*np.eye(g.shape[0]),rhs/scale,rcond=None)[0]
                    step=beta*z-(dx+beta*dz)@xp.asarray(root(coeff))[:,None]
                if not isfinite(_norm(o,step)) or _norm(o,step)>max_step_ratio*_norm(o,beta*z):
                    hist.clear(); resets+=1; step=beta*z
        x=x+step
    raise AssertionError('unreachable')
