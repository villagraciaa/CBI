"""Development-only generalized Hermitian eigensolvers and exact residual bound.

H and S callbacks are collective rank-local block actions; S must be SPD.
No result is runtime-certified, no automatic backend routing is changed.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, isqrt
from operator import index
from bisect import bisect_left
from .core import Interval
from .sparse_solvers_dev import RealIntervalCSR, _midpoint_raw
from .hermitian_krylov_dev import _Ops


@dataclass(frozen=True, slots=True)
class GeneralizedHermitianDEVResult:
    values: object
    local_vectors: object
    residual_norms: object
    overlap_orthogonality_error: float
    converged: bool
    iterations: int
    h_columns: int
    s_columns: int
    status: str = 'DEV_GENERALIZED_HERMITIAN_CANDIDATE_PENDING'
    verification_certified: bool = False


@dataclass(frozen=True, slots=True)
class GeneralizedEigenvalueDEVResult:
    enclosure: Interval | None
    overlap_gap_lower: Fraction | None
    residual_radius: Fraction | None
    status: str
    verification_certified: bool = False
    eigenvalue_index_certified: bool = False


class _MetricOps(_Ops):
    def __init__(self, backend, comm, gpu_device, H, S):
        super().__init__(backend, comm, gpu_device)
        self.H, self.S = H, S
        self.s_calls = 0

    def h(self, z):
        return self.apply(self.H, z)

    def s(self, z):
        out = self.apply(self.S, z, count=False)
        self.s_calls += z.shape[1]
        return out

    def root_compute(self, fn):
        # Do not strand other ranks at broadcast if root eigensolve fails.
        payload = None
        if self.rank == 0:
            try:
                payload = (True, fn())
            except Exception as exc:
                payload = (False, f'{type(exc).__name__}: {exc}')
        if self.comm is not None:
            payload = self.comm.bcast(payload, root=0)
        if not payload[0]:
            raise ArithmeticError(payload[1])
        return payload[1]

    def metric_transform(self, gram, tol, require_full=False, reference=0.):
        np = self.np
        g = self.host((gram + gram.conj().T)*0.5)
        d, u = np.linalg.eigh(g)
        scale = max(0., float(d[-1]), reference)
        if not np.isfinite(d).all() or not np.isfinite(scale) or d[0] < -tol*scale:
            raise ArithmeticError('nonpositive or invalid projected overlap')
        keep = d > tol*scale
        if require_full and not np.all(keep):
            raise ArithmeticError('projected overlap rank loss')
        return u[:,keep]/np.sqrt(d[keep])

    def orth_metric(self, z, sz, q, sq, tol):
        if not z.shape[1]:
            return z, sz
        reference = 0.
        if q is not None and q.shape[1]:
            reference = float(self.np.max(abs(self.host(self.gram(z,sz)))))
            # Cached S-images are transformed along with the basis.
            for _ in range(2):
                t = self.gram(q, sz)
                z, sz = z-q@t, sz-sq@t
        g = self.gram(z, sz)
        # Permit an exactly exhausted block. Negative projected norms are not
        # accepted as a positive metric. Tiny positive rank is only heuristic.
        if not bool(self.host(self.xp.any(g))):
            return z[:,:0], sz[:,:0]
        t = self.xp.asarray(self.root_compute(lambda: self.metric_transform(g,tol,reference=reference)))
        return z@t, sz@t

    def metric_ritz(self,q,hq,sq,k,which,tol):
        a, b = self.gram(q,hq), self.gram(q,sq)
        def solve():
            np = self.np
            t = self.metric_transform(b,tol,require_full=True)
            c = t.conj().T@self.host((a+a.conj().T)*0.5)@t
            d,u = np.linalg.eigh((c+c.conj().T)*0.5)
            ids = np.arange(k) if which=='smallest' else np.arange(len(d)-1,len(d)-k-1,-1)
            return d[ids],t@u[:,ids]
        d,t = self.root_compute(solve)
        t = self.xp.asarray(t)
        return d,q@t,hq@t,sq@t,t

    def norms(self,z):
        return self.host(self.xp.sqrt(self.xp.maximum(0,self.sum(self.xp.sum(abs(z)**2,axis=0)))))


def solve_generalized_hermitian_dev(H, S, x0, *, k=1, method='krylov',
        which='smallest', backend='cpu', comm=None, gpu_device=None,
        preconditioner=None, max_basis=32, maxiter=100, rtol=1e-10,
        atol=1e-12, rank_tol=1e-12, orth_tol=1e-8):
    """Generalized block Rayleigh-Ritz / LOBPCG, Hx=lambda Sx.

    H and S must be fixed linear Hermitian operators and S positive definite.
    Caller supplies identical controls and local callbacks on all ranks. Input
    is (n_local,k or more), real or complex FP64. No dense S^-1 is formed.
    max_basis caps active columns, not absolute allocation. No locking.
    Preconditioner (optional fixed or variable candidate map) in LOBPCG only.
    """
    import numpy as np
    k,max_basis,maxiter=map(index,(k,max_basis,maxiter))
    if method not in ('krylov','lobpcg') or which not in ('smallest','largest'):
        raise ValueError('unknown method/which')
    if k<1 or maxiter<1 or max_basis<k+1 or (method=='lobpcg' and max_basis<3*k):
        raise ValueError('invalid basis or iteration limits')
    if not all(isfinite(t) and t>=0 for t in (rtol,atol)) or not 0<rank_tol<1 or not isfinite(orth_tol) or orth_tol<=0:
        raise ValueError('invalid tolerances')
    if method=='krylov' and preconditioner is not None:
        raise ValueError('use lobpcg for preconditioning')
    o=_MetricOps(backend,comm,gpu_device,H,S); xp=o.xp
    z=xp.asarray(x0)
    if z.ndim==1: z=z[:,None]
    good=z.ndim==2 and z.shape[0]>0 and k<=z.shape[1]<=max_basis and bool(o.host(xp.isfinite(z).all()))
    if comm is not None:
        sig=(good,z.shape[1] if z.ndim==2 else -1,bool(xp.iscomplexobj(z)),k,method,which,max_basis,maxiter,rtol,atol,rank_tol,orth_tol,preconditioner is not None)
        signatures=comm.allgather(sig)
        good=all(a[0] and a[1:]==signatures[0][1:] for a in signatures)
    if not good: raise ValueError('invalid or inconsistent starting blocks')
    z=z.astype(xp.complex128 if xp.iscomplexobj(z) else xp.float64)
    n=z.shape[0] if comm is None else comm.allreduce(z.shape[0]); cap=min(n,max_basis)
    if k>n or z.shape[1]>n: raise ValueError('starting block exceeds global dimension')
    q,sq=o.orth_metric(z,o.s(z),None,None,rank_tol)
    if q.shape[1]<k: raise ValueError('rank-deficient starting block')
    hq=o.h(q)
    d,x,hx,sx,_=o.metric_ritz(q,hq,sq,k,which,rank_tol)
    p=sp=None
    def finish(it, allow_convergence):
        # Independent fresh original H and S actions; not a proof.
        h,s=o.h(x),o.s(x)
        res=o.norms(h-s*xp.asarray(d)[None,:])
        scale=o.norms(h)+abs(d)*o.norms(s)
        err=float(np.max(abs(o.host(o.gram(x,s))-np.eye(k))))
        ok=bool(allow_convergence and np.all(np.isfinite(res)) and np.all(np.isfinite(scale)) and np.all(res<=atol+rtol*scale) and err<=orth_tol)
        return GeneralizedHermitianDEVResult(d,o.host(x),res,err,ok,it,o.calls,o.s_calls)
    for it in range(1,maxiter+1):
        r=hx-sx*xp.asarray(d)[None,:]
        res=o.norms(r); scale=o.norms(hx)+abs(d)*o.norms(sx)
        err=float(np.max(abs(o.host(o.gram(x,sx))-np.eye(k))))
        if (np.all(res<=atol+rtol*scale) and err<=orth_tol) or it==maxiter:
            return finish(it,True)
        if method=='krylov':
            if q.shape[1]>=cap: q,hq,sq=x,hx,sx
            w,sw=o.orth_metric(r,o.s(r),q,sq,rank_tol)
            free=max(0,cap-q.shape[1]); w,sw=w[:,:free],sw[:,:free]
            if not w.shape[1]: return finish(it,False)
            q=xp.concatenate((q,w),axis=1); sq=xp.concatenate((sq,sw),axis=1)
            hq=xp.concatenate((hq,o.h(w)),axis=1)
            d,x,hx,sx,_=o.metric_ritz(q,hq,sq,k,which,rank_tol)
        else:
            w=r if preconditioner is None else o.apply(preconditioner,r,count=False)
            w,sw=o.orth_metric(w,o.s(w),x,sx,rank_tol)
            free=max(0,cap-k); w,sw=w[:,:free],sw[:,:free]
            q=xp.concatenate((x,w),axis=1); sq=xp.concatenate((sx,sw),axis=1)
            if p is not None and p.shape[1]:
                p,sp=o.orth_metric(p,sp,q,sq,rank_tol)
                free=max(0,cap-q.shape[1]); p,sp=p[:,:free],sp[:,:free]
                q=xp.concatenate((q,p),axis=1); sq=xp.concatenate((sq,sp),axis=1)
            if q.shape[1]==k: return finish(it,False)
            hq=xp.concatenate((hx,o.h(q[:,k:])),axis=1)
            d,x,hx,sx,t=o.metric_ritz(q,hq,sq,k,which,rank_tol)
            p,sp=q[:,k:]@t[k:,:],sq[:,k:]@t[k:,:]
    raise AssertionError('unreachable')


def verify_sparse_generalized_eigenvalue_dev(H, S, candidate, eigenvalue):
    """Exact CPU proof for real symmetric interval CSR H,S; S must be SPD.

    Every realization must have correlated symmetric transposed entries.
    A strictly positive Gershgorin lower bound for S is required; failure is
    inconclusive. Complex dyadic candidate allowed. No eigenvalue index/count.
    """
    if not isinstance(H,RealIntervalCSR) or not isinstance(S,RealIntervalCSR):
        raise TypeError('RealIntervalCSR required for H and S')
    if H.n!=S.n or H.bits!=S.bits: raise ValueError('incompatible H/S')
    n,bits=H.n,H.bits; B=1<<bits
    def raw(v):
        if hasattr(v,'item'): v=v.item()
        a=v if isinstance(v,Interval) else Interval.point(v,bits)
        if a.bits!=bits: raise ValueError('mixed precision')
        return _midpoint_raw(a)
    v=tuple(candidate)
    if len(v)!=n: raise ValueError('vector length mismatch')
    x=tuple((raw(t.real),raw(t.imag)) if hasattr(t,'real') and hasattr(t,'imag') else (raw(t),0) for t in v)
    theta=raw(eigenvalue); D=sum(a*a+b*b for a,b in x)
    if not D: raise ValueError('zero dyadic candidate')
    def symmetric_gap(A):
        gap=None
        for i in range(n):
            diag=off=0
            for k in A.row(i):
                j,a=A.indices[k],A.data[k]
                t=bisect_left(A.indices,i,A.indptr[j],A.indptr[j+1])
                if t==A.indptr[j+1] or A.indices[t]!=i or (A.data[t].lo,A.data[t].hi)!=(a.lo,a.hi):
                    raise ValueError('matrix interval pattern is not symmetric')
                if i==j: diag=a.lo
                else: off+=max(abs(a.lo),abs(a.hi))
            margin=diag-off
            gap=margin if gap is None else min(gap,margin)
        return gap
    symmetric_gap(H); g=symmetric_gap(S)
    if g<=0:
        return GeneralizedEigenvalueDEVResult(None,Fraction(g,B),None,'DEV_PROOF_INCONCLUSIVE')
    # residual encoded on B^3 grid; both terms accumulated exactly.
    R=0
    for i in range(n):
        lo=[0,0]; hi=[0,0]
        for A,factor in ((H,B),(S,-theta)):
            for k in A.row(i):
                j,a=A.indices[k],A.data[k]
                for c in (0,1):
                    l,h=a.lo*x[j][c]*factor,a.hi*x[j][c]*factor
                    lo[c]+=min(l,h); hi[c]+=max(l,h)
        R+=sum(max(abs(l),abs(h))**2 for l,h in zip(lo,hi))
    den=g*g*D
    q=isqrt(R//den)
    if q*q*den<R: q+=1
    return GeneralizedEigenvalueDEVResult(Interval.bounds(Fraction(theta-q,B),Fraction(theta+q,B),bits),
        Fraction(g,B),Fraction(q,B),'DEV_GENERALIZED_RESIDUAL_PROOF_PENDING')
