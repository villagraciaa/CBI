"""Stage48 opt-in block Schur / flexible GMRES. No certified return status.
Callbacks operate on rank-local FP64 vectors; distributed callbacks own their
halo communication. A and D square, B and C rectangular. Real systems only.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, hypot
from operator import index
from .core import Interval
from .sparse_solvers_dev import RealIntervalCSR, _vec, _weights, _mig, _mag, _point_candidate
from .structured_solvers_dev import RealRectangularIntervalCSR

@dataclass(frozen=True, slots=True)
class BlockSchurDEVResult:
    local_x: object
    local_y: object
    residual_norm: float
    converged: bool
    iterations: int
    restarts: int
    status: str = 'DEV_BLOCK_SCHUR_CANDIDATE_PENDING'
    verification_certified: bool = False

@dataclass(frozen=True, slots=True)
class BlockSchurProofDEVResult:
    x_enclosure: tuple[Interval, ...] | None
    y_enclosure: tuple[Interval, ...] | None
    coupling_product: Fraction | None = None
    x_radius: Fraction | None = None
    y_radius: Fraction | None = None
    status: str = 'DEV_BLOCK_PROOF_INCONCLUSIVE'
    verification_certified: bool = False

class _Local:
    def __init__(self,backend,comm,gpu_device):
        import numpy as np
        self.np,self.comm=np,comm
        if backend=='cpu': self.xp=np
        elif backend=='gpu':
            import cupy as cp
            if gpu_device is not None: cp.cuda.Device(index(gpu_device)).use()
            self.xp=cp
        else: raise ValueError('unknown backend')
    def host(self,x):
        return self.np.asarray(x) if self.xp is self.np else self.xp.asnumpy(x)
    def good(self,flag):
        return flag if self.comm is None else all(self.comm.allgather(bool(flag)))
    def sum(self,x):
        h=self.np.ascontiguousarray(self.host(x),dtype=self.np.float64)
        if self.comm is not None:
            out=self.np.empty_like(h);self.comm.Allreduce(h,out);h=out
        return h
    def norm(self,x):
        # Scaled norm avoids FP64 overflow/underflow in the squared norm.
        xp=self.xp
        if not self.good(bool(self.host(xp.isfinite(x).all()))):raise ArithmeticError('nonfinite norm input')
        scale=float(self.host(xp.max(xp.abs(x)))) if x.size else 0.
        if self.comm is not None:scale=max(self.comm.allgather(scale))
        if not isfinite(scale):raise ArithmeticError('nonfinite norm scale')
        if scale==0:return 0.
        z=x/scale
        v=scale*float(self.np.sqrt(self.sum(xp.dot(z,z))[0]))
        if not isfinite(v):raise ArithmeticError('nonfinite norm')
        return v
    def vector(self,x,n=None):
        xp=self.xp
        a=xp.asarray(x)
        if xp.iscomplexobj(a) or a.ndim!=1 or (n is not None and a.size!=n):raise ValueError('expected real local vector')
        a=a.astype(xp.float64,copy=False)
        if not bool(self.host(xp.isfinite(a).all())):raise ArithmeticError('nonfinite vector')
        return a
    def apply(self,fn,x,n):
        try: y=self.vector(fn(x),n); good=True
        except Exception: y=None;good=False
        if not self.good(good):raise ArithmeticError('block callback failed, nonfinite or wrong shape')
        return y


def _fgmres(o,op,pre,b,x,*,restart,maxiter,tol):
    """Flexible right preconditioning; two-pass batched classical GS.
    Each rank stores V and Z locally. Replicated small Hessenberg on host.
    """
    xp,np=o.xp,o.np
    n=b.size; steps=cycles=0
    r=b-op(x); beta=o.norm(r)
    while beta>tol and steps<maxiter:
        m=min(restart,maxiter-steps);cycles+=1
        V=xp.empty((n,m+1),dtype=xp.float64,order='F')
        Z=xp.empty((n,m),dtype=xp.float64,order='F')
        H=np.zeros((m+1,m),dtype=np.float64); g=np.zeros(m+1);g[0]=beta
        cs=np.zeros(m);sn=np.zeros(m)
        V[:,0]=r/beta
        for j in range(m):
            Z[:,j]=pre(V[:,j]); w=op(Z[:,j]); initial=o.norm(w)
            for _ in range(2):
                h=o.sum(V[:,:j+1].T@w);H[:j+1,j]+=h
                w=w-V[:,:j+1]@xp.asarray(h)
            hnext=o.norm(w);H[j+1,j]=hnext
            # Incremental Givens QR. Only the small triangular solve is
            # performed at restart; rank loss uses a small SVD fallback.
            for i in range(j):
                a,bj=H[i,j],H[i+1,j]
                H[i,j],H[i+1,j]=cs[i]*a+sn[i]*bj,-sn[i]*a+cs[i]*bj
            a,bj=H[j,j],H[j+1,j]; h=hypot(a,bj)
            cs[j],sn[j]=(a/h,bj/h) if h else (1.,0.)
            H[j,j],H[j+1,j]=h,0.
            g[j],g[j+1]=cs[j]*g[j]+sn[j]*g[j+1],-sn[j]*g[j]+cs[j]*g[j+1]
            est=abs(g[j+1]);steps+=1
            breakdown=hnext<=32*np.finfo(np.float64).eps*initial
            if est<=tol or breakdown or j+1==m:break
            V[:,j+1]=w/hnext
        small=H[:j+1,:j+1]
        try:y=np.linalg.solve(small,g[:j+1])
        except np.linalg.LinAlgError:y=np.linalg.lstsq(small,g[:j+1],rcond=None)[0]
        x=x+Z[:,:j+1]@xp.asarray(y)
        r=b-op(x); newbeta=o.norm(r)
        del V,Z,H,g
        if breakdown and newbeta>=beta*(1-32*np.finfo(np.float64).eps):
            beta=newbeta;break
        beta=newbeta
    return x,steps,cycles


def solve_block_schur_dev(A,B,C,D,solve_A,f,g,*,solve_S=None,mode='full',
        backend='cpu',comm=None,gpu_device=None,restart=24,maxiter=1000,
        rtol=1e-10,atol=1e-12,max_basis_bytes=64*1024**2,x0=None,y0=None):
    """Solve [A B; C D][x;y]=[f;g] using local callbacks.

    full: FGMRES with flexible block triangular elimination preconditioner.
    reduced: GMRES on S=D-C A^-1 B; solve_A MUST be a fixed linear inverse
    (approximate fixed inverse is allowed as a candidate only). Full original
    residual always decides convergence. solve_S optional right preconditioner
    for reduced mode or approximation to S inverse for full mode.
    Nonempty block dimensions globally, empty local blocks allowed. All ranks
    call with identical controls, collective callback contract and device mapping.
    Basis cap includes V,Z only, not total RAM/device memory.
    """
    o=_Local(backend,comm,gpu_device);xp=o.xp
    try:
        restart,maxiter,max_basis_bytes=map(index,(restart,maxiter,max_basis_bytes))
        if mode not in ('full','reduced') or restart<1 or maxiter<1 or max_basis_bytes<1:raise ValueError('invalid controls')
        if not all(isfinite(t) and t>=0 for t in (rtol,atol)):raise ValueError('invalid tolerances')
        f,g=o.vector(f),o.vector(g); nx,ny=f.size,g.size
        x=xp.zeros_like(f) if x0 is None else o.vector(x0,nx).copy()
        y=xp.zeros_like(g) if y0 is None else o.vector(y0,ny).copy()
        good=True
    except Exception:good=False
    if not o.good(good):raise ValueError('invalid block data or controls')
    if comm is not None:
        sig=(mode,backend,restart,maxiter,max_basis_bytes,rtol,atol,solve_S is not None)
        if any(t!=sig for t in comm.allgather(sig)):raise ValueError('inconsistent controls')
        counts=comm.allgather((nx,ny)); gx=sum(t[0] for t in counts);gy=sum(t[1] for t in counts)
    else:counts=[(nx,ny)];gx,gy=nx,ny
    if min(gx,gy)<1:raise ValueError('empty global block')
    nlocal=max((a+b if mode=='full' else b) for a,b in counts)
    m=min(restart,maxiter,gx+gy if mode=='full' else gy,(max_basis_bytes//(8*nlocal)-1)//2)
    if m<1:raise ValueError('basis budget cannot fit one step')
    aa=lambda v:o.apply(A,v,nx);bb=lambda v:o.apply(B,v,nx)
    cc=lambda v:o.apply(C,v,ny);dd=lambda v:o.apply(D,v,ny)
    ai=lambda v:o.apply(solve_A,v,nx)
    si=(lambda v:v) if solve_S is None else lambda v:o.apply(solve_S,v,ny)
    def op(v):
        u,w=v[:nx],v[nx:]
        return xp.concatenate((aa(u)+bb(w),cc(u)+dd(w)))
    rhs=xp.concatenate((f,g)); tol=atol+rtol*o.norm(rhs)
    if not isfinite(tol):raise ArithmeticError('nonfinite residual tolerance')
    if mode=='full':
        def pre(v):
            t=ai(v[:nx]); w=si(v[nx:]-cc(t));u=t-ai(bb(w))
            return xp.concatenate((u,w))
        sol,it,cycles=_fgmres(o,op,pre,rhs,xp.concatenate((x,y)),restart=m,maxiter=maxiter,tol=tol)
        x,y=sol[:nx],sol[nx:]
    else:
        t=ai(f); q=g-cc(t)
        def schur(w):return dd(w)-cc(ai(bb(w)))
        y,it,cycles=_fgmres(o,schur,si,q,y,restart=m,maxiter=maxiter,tol=tol)
        x=ai(f-bb(y))
    res=o.norm(rhs-op(xp.concatenate((x,y))))
    return BlockSchurDEVResult(o.host(x),o.host(y),res,res<=tol,it,cycles)


def verify_block_schur_dev(A,B,C,D,f,g,x,y,*,weights_x=None,weights_y=None):
    """Exact weighted 2-block comparison proof for real interval CSR.
    No Schur matrix, dense inverse or rounded matrix product. All proof status DEV.
    """
    if not isinstance(A,RealIntervalCSR) or not isinstance(D,RealIntervalCSR) or not isinstance(B,RealRectangularIntervalCSR) or not isinstance(C,RealRectangularIntervalCSR):raise TypeError('invalid interval block types')
    n,m,bits=A.n,D.n,A.bits
    if (B.nrows,B.ncols,C.nrows,C.ncols)!=(n,m,m,n) or any(t.bits!=bits for t in (B,C,D)):raise ValueError('block shape or precision mismatch')
    S=1<<bits
    f,g=_vec(f,n,bits),_vec(g,m,bits); wx,wy=_weights(weights_x,n),_weights(weights_y,m)
    x,y=_point_candidate(x,n,bits),_point_candidate(y,m,bits)
    def bounds(T,U,rhs,v,z,w,q):
        a=b=Fraction(0)
        for i in range(T.n):
            d=0; off=0; coupling=0; lo=hi=0
            for k in T.row(i):
                j,val=T.indices[k],T.data[k]
                if j==i:d=_mig(val)*w[i]
                else:off+=_mag(val)*w[j]
                l,h=val.lo*v[j],val.hi*v[j];lo+=min(l,h);hi+=max(l,h)
            margin=d-off
            if margin<=0:return None
            for k in U.row(i):
                j,val=U.indices[k],U.data[k];coupling+=_mag(val)*q[j]
                l,h=val.lo*z[j],val.hi*z[j];lo+=min(l,h);hi+=max(l,h)
            residual=max(abs(rhs[i].lo*S-hi),abs(rhs[i].hi*S-lo))
            a=max(a,Fraction(residual,S*margin));b=max(b,Fraction(coupling,margin))
        return a,b
    p,q=bounds(A,B,f,x,y,wx,wy),bounds(D,C,g,y,x,wy,wx)
    if p is None or q is None:return BlockSchurProofDEVResult(None,None)
    a,alpha=p;b,beta=q; product=alpha*beta
    if product>=1:return BlockSchurProofDEVResult(None,None,product)
    rx=(a+alpha*b)/(1-product);ry=(b+beta*a)/(1-product)
    def box(v,w,r):return tuple(Interval.bounds(Fraction(t,S)-wi*r,Fraction(t,S)+wi*r,bits) for t,wi in zip(v,w))
    return BlockSchurProofDEVResult(box(x,wx,rx),box(y,wy,ry),product,rx,ry,'DEV_BLOCK_CPU_PROOF_PENDING')
