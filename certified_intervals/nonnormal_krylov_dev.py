"""Opt-in, unverified non-Hermitian restarted block Arnoldi and exact CSR bounds.

Residual smallness is not an eigenvalue-distance bound for nonnormal A.
Callbacks operate on rank-local complex128 2-D arrays; all ranks participate.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite,isqrt
from operator import index
from .core import Interval
from .sparse_solvers_dev import RealIntervalCSR,_midpoint_raw
from .hermitian_krylov_dev import _Ops

@dataclass(frozen=True,slots=True)
class ArnoldiDEVResult:
    values: object
    local_vectors: object
    residual_norms: object
    converged: bool
    iterations: int
    matvec_columns: int
    status: str='DEV_NONHERMITIAN_CANDIDATE_PENDING'
    verification_certified: bool=False

@dataclass(frozen=True,slots=True)
class SparseGershgorinClusterDEV:
    real: Interval
    imag: Interval
    algebraic_count: int
    rows: tuple[int,...]
    status: str='DEV_GERSHGORIN_COUNT_PENDING'
    verification_certified: bool=False

@dataclass(frozen=True,slots=True)
class NonnormalResidualDEVResult:
    center_real: Fraction
    center_imag: Fraction
    singular_value_upper: Fraction
    status: str='DEV_NONNORMAL_PSEUDOSPECTRAL_BOUND_PENDING'
    verification_certified: bool=False
    eigenvalue_distance_certified: bool=False

def solve_arnoldi_dev(operator,x0,*,k=1,which='largest_magnitude',target=0j,
                      backend='cpu',comm=None,gpu_device=None,max_basis=32,
                      maxiter=100,rtol=1e-10,atol=1e-12,rank_tol=1e-12):
    """Bounded, explicitly restarted block Arnoldi/Rayleigh-Ritz candidates.

    Retains selected Ritz span on restart; stops if it loses rank. Not implicit
    restarting, no shift-invert or guarantee of finding interior eigenvalues.
    Returned vectors local (host); convergence is only a residual diagnostic.
    """
    import numpy as np
    k,max_basis,maxiter=map(index,(k,max_basis,maxiter));target=complex(target)
    modes=('largest_magnitude','smallest_magnitude','largest_real','smallest_real','nearest')
    if k<1 or maxiter<1 or max_basis<k+1 or which not in modes or not all(isfinite(t) and t>=0 for t in (rtol,atol)) or not 0<rank_tol<1 or not (isfinite(target.real) and isfinite(target.imag)):
        raise ValueError('invalid solver controls')
    o=_Ops(backend,comm,gpu_device);xp=o.xp
    z=xp.asarray(x0,dtype=xp.complex128)
    if z.ndim==1:z=z[:,None]
    good=z.ndim==2 and z.shape[0]>0 and k<=z.shape[1]<=max_basis and bool(o.host(xp.isfinite(z).all()))
    if comm is not None:
        sig=comm.allgather((good,z.shape[1] if z.ndim==2 else -1,k,which,target,max_basis,maxiter,rtol,atol,rank_tol))
        good=all(s[0] and s[1:]==sig[0][1:] for s in sig)
    if not good:raise ValueError('invalid or inconsistent starting blocks')
    n=z.shape[0] if comm is None else comm.allreduce(z.shape[0]);cap=min(n,max_basis)
    if k>n:raise ValueError('k exceeds global dimension')
    q=o.orth(z,rank_tol=rank_tol)
    if q.shape[1]<k:raise ValueError('rank-deficient starting block')
    aq=o.apply(operator,q);front=q.shape[1]
    def ritz():
        h=o.host(o.gram(q,aq)); payload=None
        if o.rank==0:
            try:
                d,t=np.linalg.eig(h)
                key={'largest_magnitude':-abs(d),'smallest_magnitude':abs(d),'largest_real':-d.real,'smallest_real':d.real,'nearest':abs(d-target)}[which]
                ix=np.argsort(key,kind='stable')[:k];v=t[:,ix];v=v/np.linalg.norm(v,axis=0)
                if not np.isfinite(d[ix]).all() or not np.isfinite(v).all():raise ArithmeticError('nonfinite projected Ritz pair')
                payload=(True,d[ix],v)
            except Exception as exc:payload=(False,str(exc),None)
        if comm is not None:payload=comm.bcast(payload,root=0)
        ok,d,t=payload
        if not ok:raise ArithmeticError('projected eigensolve failed: '+d)
        t=xp.asarray(t);return d,q@t,aq@t
    def finish(d,x,it):
        _,r=o.residual(x,o.apply(operator,x),d)
        ok=bool(np.all(r<=atol+rtol*np.maximum(1.,abs(d))))
        return ArnoldiDEVResult(d,o.host(x),r,ok,it,o.calls)
    for it in range(1,maxiter+1):
        d,x,ax=ritz();r,res=o.residual(x,ax,d)
        if bool(np.all(res<=atol+rtol*np.maximum(1.,abs(d)))) or it==maxiter:return finish(d,x,it)
        if q.shape[1]>=cap:
            q=o.orth(x,rank_tol=rank_tol)
            if q.shape[1]<k:return finish(d,x,it)
            aq=o.apply(operator,q);front=q.shape[1]
        room=cap-q.shape[1]
        if room<=0:return finish(d,x,it)
        w=o.orth(aq[:,-front:],q,rank_tol)[:,:room]
        if w.shape[1]==0:w=o.orth(r,q,rank_tol)[:,:room]
        if w.shape[1]==0:return finish(d,x,it)
        aw=o.apply(operator,w);front=w.shape[1]
        q=xp.concatenate((q,w),axis=1);aq=xp.concatenate((aq,aw),axis=1)
    raise AssertionError('unreachable')

def sparse_gershgorin_clusters_dev(A):
    """Exact real-axis separated Gershgorin groups, with algebraic counts.

    For each real interval matrix realization, every row disk lies in its
    enclosing rectangle. Strictly disjoint real projections separate groups.
    Count follows by Gershgorin/homotopy from the diagonal. Touching groups merge.
    """
    if not isinstance(A,RealIntervalCSR):raise TypeError('RealIntervalCSR required')
    S=1<<A.bits; rows=[]
    for i in range(A.n):
        dl=du=off=0
        for p in A.row(i):
            a=A.data[p]
            if A.indices[p]==i:dl,du=a.lo,a.hi
            else:off+=max(abs(a.lo),abs(a.hi))
        rows.append((dl-off,du+off,off,i))
    rows.sort();out=[];l,u,r,i=rows[0];group=[i]
    def emit():
        return SparseGershgorinClusterDEV(Interval.bounds(Fraction(l,S),Fraction(u,S),A.bits),Interval.bounds(Fraction(-r,S),Fraction(r,S),A.bits),len(group),tuple(group))
    for a,b,c,i in rows[1:]:
        if a>u:out.append(emit());l,u,r,group=a,b,c,[i]
        else:u=max(u,b);r=max(r,c);group.append(i)
    out.append(emit());return tuple(out)

def verify_sparse_nonnormal_residual_dev(A,candidate,eigenvalue):
    """Exact upper bound on sigma_min(A-zI), NOT on eigenvalue distance."""
    if not isinstance(A,RealIntervalCSR):raise TypeError('RealIntervalCSR required')
    bits=A.bits;S=1<<bits
    def raw(t):
        if hasattr(t,'item'):t=t.item()
        a=t if isinstance(t,Interval) else Interval.point(t,bits)
        if a.bits!=bits:raise ValueError('mixed interval precision')
        return _midpoint_raw(a)
    def pair(t):return (raw(t.real),raw(t.imag)) if hasattr(t,'real') and hasattr(t,'imag') else (raw(t),0)
    x=tuple(pair(t) for t in candidate)
    if len(x)!=A.n:raise ValueError('vector length mismatch')
    tr,ti=pair(eigenvalue);D=sum(a*a+b*b for a,b in x)
    if not D:raise ValueError('zero dyadic candidate')
    R=0
    for i,(a,b) in enumerate(x):
        lo=[-tr*a+ti*b,-tr*b-ti*a];hi=lo.copy()
        for p in A.row(i):
            iv=A.data[p]
            for c,v in enumerate(x[A.indices[p]]):
                l,h=iv.lo*v,iv.hi*v;lo[c]+=min(l,h);hi[c]+=max(l,h)
        R+=sum(max(abs(l),abs(h))**2 for l,h in zip(lo,hi))
    q=isqrt(R//D)
    if q*q*D<R:q+=1
    return NonnormalResidualDEVResult(Fraction(tr,S),Fraction(ti,S),Fraction(q,S))
