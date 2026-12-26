"""Opt-in, uncertified Hermitian block Krylov and LOBPCG candidates.
Distributed callbacks take rank-local blocks and return rank-local blocks.
All ranks must call collectively with identical controls and column counts.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt, isfinite
from operator import index
from bisect import bisect_left
from .core import Interval
from .sparse_solvers_dev import RealIntervalCSR, _midpoint_raw

@dataclass(frozen=True, slots=True)
class HermitianKrylovDEVResult:
    values: object
    local_vectors: object
    residual_norms: object
    converged: bool
    iterations: int
    matvec_columns: int
    status: str = 'DEV_HERMITIAN_CANDIDATE_PENDING'
    verification_certified: bool = False

@dataclass(frozen=True, slots=True)
class SparseEigenvalueDEVResult:
    enclosure: Interval
    residual_radius: Fraction
    gershgorin: Interval
    status: str = 'DEV_HERMITIAN_RESIDUAL_PROOF_PENDING'
    verification_certified: bool = False
    eigenvalue_index_certified: bool = False

class _Ops:
    def __init__(self, backend, comm, gpu_device):
        import numpy as np
        self.np, self.comm = np, comm
        if backend == 'gpu':
            import cupy as cp
            if gpu_device is not None: cp.cuda.Device(index(gpu_device)).use()
            self.xp = cp
        elif backend == 'cpu': self.xp = np
        else: raise ValueError('backend must be cpu or gpu')
        self.rank = 0 if comm is None else comm.Get_rank()
        self.calls = 0
    def host(self,a):
        return self.np.asarray(a) if self.xp is self.np else self.xp.asnumpy(a)
    def sum(self,a):
        h = self.np.ascontiguousarray(self.host(a))
        if self.comm is not None:
            out = self.np.empty_like(h)
            self.comm.Allreduce(h,out)
            h = out
        return self.xp.asarray(h)
    def gram(self,a,b): return self.sum(a.conj().T @ b)
    def orth(self,z,q=None,rank_tol=1e-12):
        xp = self.xp
        if z.shape[1] == 0: return z
        if q is not None and q.shape[1]:
            for _ in range(2): z = z-q@self.gram(q,z)
        g = self.gram(z,z); h = self.host((g+g.conj().T)*0.5)
        if self.rank == 0:
            d,u = self.np.linalg.eigh(h)
            keep = d > max(0., float(d[-1]))*rank_tol
            t = u[:,keep]/self.np.sqrt(d[keep])
        else: t = None
        if self.comm is not None: t = self.comm.bcast(t,root=0)
        return z@xp.asarray(t)
    def apply(self,fn,z,count=True):
        xp=self.xp
        try:
            v=xp.asarray(fn(z))
            good = (v.shape == z.shape and
                    (xp.iscomplexobj(z) or not xp.iscomplexobj(v)) and
                    bool(self.host(xp.isfinite(v).all())))
            if good: v=v.astype(z.dtype,copy=False)
        except Exception:
            good=False; v=None
        if self.comm is not None: good = all(self.comm.allgather(good))
        if not good: raise ArithmeticError('callback shape/nonfinite failure')
        if count: self.calls += z.shape[1]
        return v
    def ritz(self,q,aq,k,which):
        g=self.gram(q,aq); h=self.host((g+g.conj().T)*0.5)
        if self.rank == 0:
            d,u=self.np.linalg.eigh(h)
            ix=self.np.arange(k) if which=='smallest' else self.np.arange(len(d)-1,len(d)-k-1,-1)
            payload=(d[ix],u[:,ix])
        else: payload=None
        if self.comm is not None: payload=self.comm.bcast(payload,root=0)
        d,t=payload; t=self.xp.asarray(t)
        return d,q@t,aq@t,t
    def residual(self,x,ax,d):
        r=ax-x*self.xp.asarray(d)[None,:]
        norm=self.host(self.xp.sqrt(self.xp.maximum(0,self.sum(self.xp.sum(abs(r)**2,axis=0)))))
        return r,norm

def solve_hermitian_krylov_dev(operator, x0, *, k=1, method='lanczos', which='smallest',
        backend='cpu', comm=None, gpu_device=None, preconditioner=None,
        max_basis=32, maxiter=100, rtol=1e-10, atol=1e-12, rank_tol=1e-12):
    """Block thick-restarted Hermitian Krylov (full reorthogonalization) or LOBPCG.

    x0 is a local (n_local,k or more) block; globally independent columns required.
    operator and preconditioner accept local 2-D arrays of the chosen backend.
    Hermiticity is a caller assumption; no eigenvalue ordering certificate.
    max_basis caps trial columns, not total memory bytes. Result vectors stay local.
    """
    import numpy as np
    k,max_basis,maxiter=map(index,(k,max_basis,maxiter))
    if method not in ('lanczos','lobpcg') or which not in ('smallest','largest'):
        raise ValueError('unknown method/which')
    if k<1 or maxiter<1 or max_basis<k+1 or not all(isfinite(t) and t>=0 for t in (rtol,atol)) or not 0<rank_tol<1:
        raise ValueError('invalid limits/tolerances')
    if method=='lobpcg' and max_basis<3*k: raise ValueError('LOBPCG requires max_basis >= 3*k')
    if method=='lanczos' and preconditioner is not None: raise ValueError('use lobpcg for preconditioning')
    o=_Ops(backend,comm,gpu_device); xp=o.xp
    z=xp.asarray(x0)
    if z.ndim==1: z=z[:,None]
    good=z.ndim==2 and z.shape[0]>0 and k<=z.shape[1]<=max_basis and bool(o.host(xp.isfinite(z).all()))
    if comm is not None:
        signatures=comm.allgather((good,z.shape[1] if z.ndim==2 else -1,bool(xp.iscomplexobj(z)),k,method,which,max_basis,maxiter,rtol,atol,rank_tol))
        good=all(s[0] and s[1:]==signatures[0][1:] for s in signatures)
    if not good: raise ValueError('invalid or inconsistent starting blocks')
    z=z.astype(xp.complex128 if xp.iscomplexobj(z) else xp.float64)
    n=z.shape[0] if comm is None else comm.allreduce(z.shape[0])
    if k>n: raise ValueError('k exceeds global dimension')
    q=o.orth(z,rank_tol=rank_tol)
    if q.shape[1]<k: raise ValueError('rank-deficient starting block')
    aq=o.apply(operator,q)
    d,x,ax,_=o.ritz(q,aq,k,which); p=None
    for it in range(1,maxiter+1):
        r,res=o.residual(x,ax,d)
        converged=bool(np.all(res<=atol+rtol*np.maximum(1.,abs(d))))
        if converged or it==maxiter:
            # Reapply the original operator for a fresh final residual.
            _,res=o.residual(x,o.apply(operator,x),d)
            converged=bool(np.all(res<=atol+rtol*np.maximum(1.,abs(d))))
            return HermitianKrylovDEVResult(d,o.host(x),res,converged,it,o.calls)
        if method=='lanczos':
            # Restart retaining k Ritz vectors. Expand using the residual block;
            # full reorthogonalization is a robust block Lanczos/Arnoldi variant.
            if q.shape[1]>=min(n,max_basis): q,aq=x,ax
            w=o.orth(r,q,rank_tol)[:,:max(0,min(n,max_basis)-q.shape[1])]
            if w.shape[1]==0: return HermitianKrylovDEVResult(d,o.host(x),res,False,it,o.calls)
            aw=o.apply(operator,w)
            q=xp.concatenate((q,w),axis=1); aq=xp.concatenate((aq,aw),axis=1)
            d,x,ax,_=o.ritz(q,aq,k,which)
        else:
            w=r if preconditioner is None else o.apply(preconditioner,r,count=False)
            w=o.orth(w,x,rank_tol)
            q=xp.concatenate((x,w),axis=1)
            if p is not None:
                p=o.orth(p,q,rank_tol)
                q=xp.concatenate((q,p),axis=1)
            if q.shape[1]==k: return HermitianKrylovDEVResult(d,o.host(x),res,False,it,o.calls)
            aq=xp.concatenate((ax,o.apply(operator,q[:,k:])),axis=1)
            d,x,ax,t=o.ritz(q,aq,k,which)
            p=q[:,k:]@t[k:,:]
    raise AssertionError('unreachable')

def verify_sparse_hermitian_eigenvalue_dev(A, candidate, eigenvalue):
    """Exact integer residual enclosure for real symmetric interval CSR family.

    Candidate may be complex FP64 or real dyadic scalars. Matrix entries at
    transposed positions must have identical intervals, and each realization
    MUST be symmetric (shared uncertain entries). No index/count/uniqueness claim.
    CPU only, O(n) auxiliary storage, O(nnz log(max row nnz)) symmetry audit.
    """
    if not isinstance(A,RealIntervalCSR): raise TypeError('RealIntervalCSR required')
    n,bits=A.n,A.bits; S=1<<bits
    def raw(t):
        if hasattr(t,'item'): t=t.item()
        a=t if isinstance(t,Interval) else Interval.point(t,bits)
        if a.bits!=bits: raise ValueError('mixed precision')
        return _midpoint_raw(a)
    v=tuple(candidate)
    if len(v)!=n: raise ValueError('vector length mismatch')
    # Python/numpy complex support without silently discarding imaginary parts.
    x=tuple((raw(t.real),raw(t.imag)) if hasattr(t,'real') and hasattr(t,'imag') else (raw(t),0) for t in v)
    mu=raw(eigenvalue); norm2=sum(a*a+b*b for a,b in x)
    if not norm2: raise ValueError('zero dyadic candidate')
    R=0; gl=gu=None
    for i in range(n):
        lo=[-mu*x[i][0],-mu*x[i][1]]; hi=lo.copy(); dl=du=off=0
        for k in A.row(i):
            j,a=A.indices[k],A.data[k]
            t=bisect_left(A.indices,i,A.indptr[j],A.indptr[j+1])
            if t==A.indptr[j+1] or A.indices[t]!=i or (A.data[t].lo,A.data[t].hi)!=(a.lo,a.hi):
                raise ValueError('matrix interval pattern is not symmetric')
            if i==j: dl,du=a.lo,a.hi
            else: off+=max(abs(a.lo),abs(a.hi))
            for c in (0,1):
                l,h=a.lo*x[j][c],a.hi*x[j][c]
                lo[c]+=min(l,h); hi[c]+=max(l,h)
        R+=sum(max(abs(l),abs(h))**2 for l,h in zip(lo,hi))
        gl=dl-off if gl is None else min(gl,dl-off)
        gu=du+off if gu is None else max(gu,du+off)
    # radius = sqrt(R/norm2)/S, rounded upward on the endpoint grid.
    rad=isqrt(R//norm2)
    if rad*rad*norm2<R: rad+=1
    low,high=max(mu-rad,gl),min(mu+rad,gu)
    if low>high: raise ArithmeticError('inconsistent residual/Gershgorin bounds')
    return SparseEigenvalueDEVResult(Interval.bounds(Fraction(low,S),Fraction(high,S),bits),
        Fraction(rad,S),Interval.bounds(Fraction(gl,S),Fraction(gu,S),bits))
