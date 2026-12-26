"""Development-only regular non-Hermitian pencils, exact residual/exclusion bounds.
The candidate path assumes fixed linear inverse callbacks for nonsingular S.
A pencil residual bound is not an eigenvalue-distance certificate.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, isqrt
from operator import index
from .hermitian_krylov_dev import _Ops
from .nonnormal_krylov_dev import solve_arnoldi_dev
from .complex_sparse_gpu_dev import ComplexIntervalCSR, _box
from .sparse_solvers_dev import RealIntervalCSR, _weights

@dataclass(frozen=True, slots=True)
class GeneralizedNonnormalDEVResult:
    values: object
    local_right_vectors: object
    local_left_vectors: object
    left_values: object
    right_relative_residuals: object
    left_relative_residuals: object
    pair_mismatch: object
    overlap_magnitudes: object
    biorthogonality_defect: float
    condition_indicators: object
    converged: bool
    status: str = 'DEV_GENERALIZED_NONNORMAL_CANDIDATE_PENDING'
    verification_certified: bool = False

@dataclass(frozen=True, slots=True)
class PencilResidualDEVResult:
    center_real: Fraction
    center_imag: Fraction
    singular_value_upper: Fraction
    status: str = 'DEV_PENCIL_PSEUDOSPECTRAL_BOUND_PENDING'
    verification_certified: bool = False
    eigenvalue_distance_certified: bool = False

@dataclass(frozen=True, slots=True)
class PencilExclusionDEVResult:
    minimum_weighted_margin: Fraction
    inverse_weighted_norm_upper: Fraction | None
    exclusion_condition_met: bool
    status: str = 'DEV_PENCIL_EXCLUSION_PENDING'
    verification_certified: bool = False
    excluded: bool = False


def solve_generalized_nonnormal_dev(H, S, solve_S, H_adjoint, S_adjoint,
        solve_S_adjoint, x0, y0, *, k=1, which='largest_magnitude', target=0j,
        backend='cpu', comm=None, gpu_device=None, max_basis=32,
        max_basis_bytes=64*1024**2, maxiter=100, rtol=1e-10, atol=1e-12,
        rank_tol=1e-12, overlap_tol=1e-10, pair_tol=1e-8):
    """Two sequential restarted Arnoldi solves on S^-1 H and S^-H H^H.

    All callbacks operate on rank-local complex128 blocks; exact fixed linear
    inverses are mathematical assumptions, not checked. Approximate solves may
    give misleading search directions; original pencil residuals are checked.
    Pairing by eigenvalue assignment is heuristic, especially for clusters.
    Condition indicators ||x|| ||y|| / |y^H S x| concern simple eigenvalues
    and H perturbations with S fixed. No global eigenvalue ordering guarantee.
    Basis cap counts Q and transformed AQ only, not returned vectors/workspace.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    o=_Ops(backend,comm,gpu_device); xp=o.xp
    k,max_basis,max_basis_bytes,maxiter=map(index,(k,max_basis,max_basis_bytes,maxiter))
    x=xp.asarray(x0,dtype=xp.complex128); y=xp.asarray(y0,dtype=xp.complex128)
    if x.ndim==1: x=x[:,None]
    if y.ndim==1: y=y[:,None]
    good=(x.ndim==y.ndim==2 and x.shape[0]==y.shape[0]>0 and
          k>=1 and x.shape[1]>=k and y.shape[1]>=k and max_basis>=k+1 and
          max_basis_bytes>0 and maxiter>0 and 0<rank_tol<1 and
          all(isfinite(t) and t>=0 for t in (rtol,atol,pair_tol,overlap_tol)) and
          bool(o.host(xp.isfinite(x).all() & xp.isfinite(y).all())))
    sig=(good,x.shape[1] if x.ndim==2 else -1,y.shape[1] if y.ndim==2 else -1,
         k,which,complex(target),max_basis,max_basis_bytes,maxiter,rtol,atol,rank_tol,overlap_tol,pair_tol,backend)
    if comm is not None:
        sigs=comm.allgather(sig); good=all(s[0] and s[1:]==sig[1:] for s in sigs)
    if not good: raise ValueError('invalid or inconsistent pencil inputs')
    local_cap=min(max_basis,max_basis_bytes//(32*x.shape[0]))
    cap=min(comm.allgather(local_cap)) if comm is not None else local_cap
    if cap<max(k+1,x.shape[1],y.shape[1]): raise MemoryError('pencil Krylov basis cap too small')
    kwargs=dict(k=k,which=which,backend=backend,comm=comm,gpu_device=gpu_device,
                max_basis=cap,maxiter=maxiter,rtol=rtol,atol=atol,rank_tol=rank_tol)
    def right(v): return o.apply(solve_S,o.apply(H,v))
    def left(v): return o.apply(solve_S_adjoint,o.apply(H_adjoint,v))
    rr=solve_arnoldi_dev(right,x,target=target,**kwargs)
    ll=solve_arnoldi_dev(left,y,target=complex(target).conjugate(),**kwargs)
    d=np.asarray(rr.values); e=np.asarray(ll.values).conj()
    payload=None
    if o.rank==0:
        try:
            cost=abs(d[:,None]-e[None,:])/np.maximum(1.,np.maximum(abs(d[:,None]),abs(e[None,:])))
            i,j=linear_sum_assignment(cost); perm=np.empty(k,dtype=int);perm[i]=j
            payload=(True,perm)
        except Exception as exc: payload=(False,str(exc))
    if comm is not None: payload=comm.bcast(payload,root=0)
    if not payload[0]: raise ArithmeticError('left/right assignment failed: '+payload[1])
    perm=payload[1]; e=e[perm]; x=xp.asarray(rr.local_vectors);y=xp.asarray(ll.local_vectors[:,perm])
    def norms(v): return o.host(xp.sqrt(o.sum(xp.sum(abs(v)**2,axis=0))))
    # Normalize both vectors before scale-invariant residual diagnostics.
    nx,ny=norms(x),norms(y)
    if not np.all(np.isfinite(nx)&np.isfinite(ny)&(nx>0)&(ny>0)): raise ArithmeticError('invalid eigenvector norms')
    x=x/xp.asarray(nx); y=y/xp.asarray(ny)
    hx,sx=o.apply(H,x),o.apply(S,x);hy,sy=o.apply(H_adjoint,y),o.apply(S_adjoint,y)
    # Check the left eigenvector against the matched RIGHT eigenvalue.
    rd=norms(hx-sx*xp.asarray(d));ld=norms(hy-sy*xp.asarray(d.conj()))
    rs=norms(hx)+abs(d)*norms(sx);ls=norms(hy)+abs(d)*norms(sy)
    rrel=rd/np.maximum(rs,np.finfo(float).tiny);lrel=ld/np.maximum(ls,np.finfo(float).tiny)
    overlap=o.host(o.gram(y,sx)); diag=np.diag(overlap); mag=abs(diag)
    finite=np.isfinite(mag)&np.isfinite(rd)&np.isfinite(ld)&np.isfinite(rs)&np.isfinite(ls)
    # Relative overlap guard based on unit Euclidean y, and norm of Sx.
    sxnorm=norms(sx); ok=finite&(mag>0)&(mag>overlap_tol*sxnorm)
    scaling=np.ones(k,dtype=complex); scaling[ok]=1/diag[ok].conj()
    y=y*xp.asarray(scaling); post=o.host(o.gram(y,sx)); defect=float(np.max(abs(post-np.eye(k))))
    cond=np.full(k,np.inf); cond[ok]=1/mag[ok]
    mismatch=abs(d-e)/np.maximum(1.,np.maximum(abs(d),abs(e)))
    converged=bool(np.all(ok&(rd<=atol+rtol*rs)&(ld<=atol+rtol*ls)&(mismatch<=pair_tol)) and np.isfinite(defect) and np.all(np.isfinite(cond)))
    return GeneralizedNonnormalDEVResult(d,o.host(x),o.host(y),e,rrel,lrel,mismatch,mag,defect,cond,converged)


def _pencil(H,S):
    if not isinstance(H,(RealIntervalCSR,ComplexIntervalCSR)) or not isinstance(S,(RealIntervalCSR,ComplexIntervalCSR)):
        raise TypeError('square real or complex interval CSR required')
    if H.n!=S.n or H.bits!=S.bits: raise ValueError('incompatible pencil shape or precision')
    return H.n,H.bits


def _raw(z,b,point=False):
    if hasattr(z,'item'): z=z.item()
    c=_box(z,b); a=(c.real.lo,c.real.hi); d=(c.imag.lo,c.imag.hi)
    if point: a=((a[0]+a[1])//2,)*2;d=((d[0]+d[1])//2,)*2
    return a,d


def _mul(a,b):
    v=(a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]);return min(v),max(v)


def _add(a,b): return a[0]+b[0],a[1]+b[1]
def _sub(a,b): return a[0]-b[1],a[1]-b[0]
def _cmul(a,b): return _sub(_mul(a[0],b[0]),_mul(a[1],b[1])),_add(_mul(a[0],b[1]),_mul(a[1],b[0]))
def _mag(a): return max(abs(a[0]),abs(a[1]))
def _mig(a): return 0 if a[0]<=0<=a[1] else min(abs(a[0]),abs(a[1]))
_ZERO=((0,0),(0,0))


def _rows(H,S,z,b):
    """Merge sorted CSR patterns and yield entries on the 2^(-2b) grid."""
    scale=1<<b
    for i in range(H.n):
        def row(i=i):
            p,q=H.indptr[i],S.indptr[i];pe,qe=H.indptr[i+1],S.indptr[i+1]
            while p<pe or q<qe:
                j=min(H.indices[p] if p<pe else H.n,S.indices[q] if q<qe else S.n)
                a=c=_ZERO
                if p<pe and H.indices[p]==j:
                    a=tuple(tuple(v*scale for v in t) for t in _raw(H.data[p],b));p+=1
                if q<qe and S.indices[q]==j:
                    c=_cmul(z,_raw(S.data[q],b));q+=1
                yield j,(_sub(a[0],c[0]),_sub(a[1],c[1]))
        yield i,row()


def verify_sparse_pencil_residual_dev(H,S,candidate,eigenvalue):
    """Exact CPU upper bound sigma_min(H-zS) for every interval realization.
    Candidate and eigenvalue are represented by their dyadic midpoints.
    Residual on cubic grid; returned radius on squared grid. Not a distance
    to the spectrum, nor a bound for sigma_min(S^-1 H-zI).
    """
    n,b=_pencil(H,S);scale=1<<b;z=_raw(eigenvalue,b,True)
    x=tuple(_raw(v,b,True) for v in candidate)
    if len(x)!=n: raise ValueError('candidate length mismatch')
    D=sum(v[0][0]**2+v[1][0]**2 for v in x)
    if not D: raise ValueError('zero dyadic candidate')
    R=0
    for _,row in _rows(H,S,z,b):
        a=c=(0,0)
        for j,t in row:
            l,u=_cmul(t,x[j]);a=_add(a,l);c=_add(c,u)
        R+=_mag(a)**2+_mag(c)**2
    q=isqrt(R//D)
    if q*q*D<R:q+=1
    return PencilResidualDEVResult(Fraction(z[0][0],scale),Fraction(z[1][0],scale),Fraction(q,scale**2))


def exclude_sparse_pencil_box_dev(H,S,spectral_box,*,weights=None):
    """Sufficient regularity of H-zS for every z in the complex box.
    Weighted strict row dominance, using conservative rectangular modulus
    bounds, implies nonsingularity and a weighted infinity resolvent bound.
    A failed condition is inconclusive. No assertion about infinity eigenvalues.
    """
    n,b=_pencil(H,S);scale=1<<b;w=_weights(weights,n);z=_raw(spectral_box,b)
    gap=None
    for i,row in _rows(H,S,z,b):
        diag=off=0
        for j,t in row:
            if j==i:diag=max(_mig(t[0]),_mig(t[1]))*w[i]
            else:off+=(_mag(t[0])+_mag(t[1]))*w[j]
        g=Fraction(diag-off,scale**2*w[i]);gap=g if gap is None else min(gap,g)
    return PencilExclusionDEVResult(gap,1/gap if gap>0 else None,gap>0)
