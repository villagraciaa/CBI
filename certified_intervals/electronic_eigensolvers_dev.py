"""DEV electronic-structure candidates. H Hermitian, S positive definite.
Collective rank-local block callbacks; no eigenvalue index or runtime certification.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from operator import index
from .generalized_hermitian_dev import _MetricOps

@dataclass(frozen=True, slots=True)
class ElectronicEigenDEVResult:
    values: object
    local_vectors: object
    residual_norms: object
    overlap_orthogonality_error: float
    converged: bool
    iterations: int
    h_columns: int
    s_columns: int
    method: str
    status: str = 'DEV_ELECTRONIC_EIGEN_PENDING'
    verification_certified: bool = False


def _jd(o, x, sx, residual, theta, diagonal, steps, tol):
    """Approximately solve P_L(H-theta*S)P_R t=-P_L r via right-preconditioned GMRES.
    P_R=I-X X^H S, P_L=I-S X X^H; X^H S X approximately I.
    """
    xp,np=o.xp,o.np
    def left(v): return v-sx@o.gram(x,v)
    def right(v): return v-x@o.gram(x,o.s(v))
    b=-left(residual); beta=float(o.norms(b)[0])
    if beta==0: return xp.zeros_like(b)
    q=xp.empty((x.shape[0],steps+1),dtype=x.dtype); q[:,0:1]=b/beta
    z=xp.empty((x.shape[0],steps),dtype=x.dtype); h=np.zeros((steps+1,steps),dtype=np.complex128 if xp.iscomplexobj(x) else np.float64)
    coeff=None
    for j in range(steps):
        v=right(q[:,j:j+1]/diagonal)
        z[:,j:j+1]=v
        w=left(o.h(v)-theta*o.s(v))
        for _ in range(2):
            basis=q[:,:j+1]; c=o.gram(basis,w)
            h[:j+1,j]+=o.host(c)[:,0]; w=w-basis@c
        norm=float(o.norms(w)[0]); h[j+1,j]=norm
        def projected():
            rhs=np.zeros(j+2,dtype=h.dtype); rhs[0]=beta
            a=h[:j+2,:j+1]; c=np.linalg.lstsq(a,rhs,rcond=None)[0]
            return c,float(np.linalg.norm(a@c-rhs))
        coeff,err=o.root_compute(projected)
        if err<=tol*beta or norm<=1e-14*max(beta,float(np.max(abs(h[:j+2,j])))) or j+1==steps: break
        q[:,j+1:j+2]=w/norm
    return z[:,:len(coeff)]@xp.asarray(coeff)[:,None]


def solve_electronic_eigen_dev(H, S, x0, h_diagonal, *, s_diagonal=None,
        k=1, method='davidson', backend='cpu', comm=None, gpu_device=None,
        max_basis=32, maxiter=100, jd_steps=8, jd_rtol=0.2, diis_history=5,
        diis_regularization=1e-12, denominator_floor=1e-8,
        rtol=1e-10, atol=1e-12, orth_tol=1e-8, rank_tol=1e-12):
    """Lowest Ritz candidates using Davidson, projected JD, or RMM-DIIS-style iteration.

    Diagonals are local real FP64 values. S=None means identity. For RMM-DIIS,
    combine band histories at frozen current Ritz shifts, with affine weights,
    then restore overlap orthogonality and perform Rayleigh-Ritz. Histories are
    matched by Ritz order, not an identity certificate at crossings. max_basis
    caps active Davidson columns; JD and DIIS have separate bounded workspaces.
    """
    import numpy as np
    k,max_basis,maxiter,jd_steps,diis_history=map(index,(k,max_basis,maxiter,jd_steps,diis_history))
    if method not in ('davidson','jacobi_davidson','rmm_diis'): raise ValueError('unknown electronic method')
    if k<1 or max_basis<k+1 or min(maxiter,jd_steps,diis_history)<1: raise ValueError('invalid limits')
    if not all(isfinite(t) and t>=0 for t in (rtol,atol,diis_regularization)) or not all(isfinite(t) and t>0 for t in (orth_tol,denominator_floor)) or not 0<jd_rtol<1 or not 0<rank_tol<1: raise ValueError('invalid tolerance')
    o=_MetricOps(backend,comm,gpu_device,H,(lambda z:z) if S is None else S); xp=o.xp
    try:
        z=xp.asarray(x0); z=z[:,None] if z.ndim==1 else z
        hd=xp.asarray(h_diagonal); sd=xp.ones_like(hd) if s_diagonal is None else xp.asarray(s_diagonal)
        good=(z.ndim==2 and z.shape[0]>0 and k<=z.shape[1]<=max_basis and hd.shape==sd.shape==(z.shape[0],) and not xp.iscomplexobj(hd) and not xp.iscomplexobj(sd) and bool(o.host(xp.isfinite(z).all() & xp.isfinite(hd).all() & xp.isfinite(sd).all() & (sd>0).all())))
    except Exception: good=False; z=None
    sig=(good,z.shape[1] if good else -1,bool(xp.iscomplexobj(z)) if good else False,S is None,k,method,max_basis,maxiter,jd_steps,jd_rtol,diis_history,diis_regularization,denominator_floor,rtol,atol,orth_tol,rank_tol)
    if comm is not None: good=all(s==sig for s in comm.allgather(sig)) and good
    if not good: raise ValueError('invalid or inconsistent electronic inputs')
    z=z.astype(xp.complex128 if xp.iscomplexobj(z) else xp.float64); hd=hd.astype(xp.float64); sd=sd.astype(xp.float64)
    n=z.shape[0] if comm is None else comm.allreduce(z.shape[0]); cap=min(n,max_basis)
    if k>n or z.shape[1]>n: raise ValueError('starting block too large')
    q,sq=o.orth_metric(z,o.s(z),None,None,rank_tol)
    if q.shape[1]<k: raise ValueError('initial rank loss')
    hq=o.h(q); d,x,hx,sx,_=o.metric_ritz(q,hq,sq,k,'smallest',rank_tol); hist=[]
    def finish(it):
        h,s=o.h(x),o.s(x); res=o.norms(h-s*xp.asarray(d)[None,:]); scale=o.norms(h)+abs(d)*o.norms(s)
        err=float(np.max(abs(o.host(o.gram(x,s))-np.eye(k))))
        ok=bool(np.all(np.isfinite(res)) and np.all(np.isfinite(scale)) and np.all(res<=atol+rtol*scale) and err<=orth_tol)
        return ElectronicEigenDEVResult(d,o.host(x),res,err,ok,it,o.calls,o.s_calls,method)
    for it in range(1,maxiter+1):
        theta=xp.asarray(d)[None,:]; r=hx-sx*theta; res=o.norms(r); scale=o.norms(hx)+abs(d)*o.norms(sx)
        err=float(np.max(abs(o.host(o.gram(x,sx))-np.eye(k))))
        if it==maxiter or (np.all(res<=atol+rtol*scale) and err<=orth_tol): return finish(it)
        diag=hd[:,None]-sd[:,None]*theta
        floor=denominator_floor*xp.maximum(1.,xp.abs(hd[:,None])+xp.abs(sd[:,None]*theta))
        diag=xp.where(xp.abs(diag)<floor,xp.where(diag<0,-floor,floor),diag)
        w=-r/diag
        if method=='jacobi_davidson':
            w=xp.concatenate([_jd(o,x,sx,r[:,j:j+1],float(d[j]),diag[:,j:j+1],jd_steps,jd_rtol) for j in range(k)],axis=1)
        if method=='rmm_diis':
            # Cache trial images, then minimize each frozen-shift residual over
            # affine combinations. A regularizer controls ill-conditioned DIIS.
            w=w-x@o.gram(x,o.s(w)); trial=x+w
            hist.append((trial,o.h(trial),o.s(trial)))
            if len(hist)>diis_history: hist.pop(0)
            cols=[]
            for j in range(k):
                v=xp.stack([t[0][:,j] for t in hist],axis=1)
                sh=xp.stack([t[2][:,j] for t in hist],axis=1)
                # Align the gauge of each history vector to the current band.
                overlap=o.gram(x[:,j:j+1],sh)[0]; mag=xp.abs(overlap)
                phase=xp.conj(overlap)/xp.where(mag>0,mag,1)
                phase=xp.where(mag>0,phase,1)
                v=v*phase[None,:]
                rr=(xp.stack([t[1][:,j] for t in hist],axis=1)-d[j]*sh)*phase[None,:]
                gram=o.host(o.gram(rr,rr)).real; m=len(hist)
                def mix():
                    g=(gram+gram.T)*0.5; scale=max(float(np.max(abs(g))),np.finfo(float).tiny)
                    g=g/scale+diis_regularization*np.eye(m)
                    mat=np.zeros((m+1,m+1)); mat[:m,:m]=g; mat[m,:m]=mat[:m,m]=1
                    rhs=np.zeros(m+1); rhs[m]=1
                    a=np.linalg.lstsq(mat,rhs,rcond=None)[0][:m]
                    return a if np.isfinite(a).all() and abs(np.sum(a)-1)<1e-8 and np.linalg.norm(a,1)<1e4 else np.eye(m)[-1]
                cols.append(v@xp.asarray(o.root_compute(mix)))
            t=xp.stack(cols,axis=1)
            # Keep old Ritz span as fallback, accept a Ritz update in its union
            # with the DIIS proposal. No guaranteed monotone residual norm.
            q,hq,sq=x,hx,sx; w=t
        elif q.shape[1]>=cap: q,hq,sq=x,hx,sx
        w,sw=o.orth_metric(w,o.s(w),q,sq,rank_tol)
        if not w.shape[1] and method in ('jacobi_davidson','rmm_diis'):
            # DIIS mixes full Ritz vectors; its projected correction may be
            # discarded relative to an O(1) unprojected norm. Restart with
            # the small residual correction itself, preserving the rank test
            # and the original fresh residual/orthogonality tolerances.
            if method=='rmm_diis': hist.clear()
            w=-r/diag; w,sw=o.orth_metric(w,o.s(w),q,sq,rank_tol)
        free=cap-q.shape[1]; w,sw=w[:,:free],sw[:,:free]
        if not w.shape[1]: return finish(it)
        q=xp.concatenate((q,w),axis=1); sq=xp.concatenate((sq,sw),axis=1); hq=xp.concatenate((hq,o.h(w)),axis=1)
        d,x,hx,sx,_=o.metric_ritz(q,hq,sq,k,'smallest',rank_tol)
    raise AssertionError('unreachable')
