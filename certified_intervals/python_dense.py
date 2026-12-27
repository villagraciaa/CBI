"""Independent FP64 dense candidate kernels; no external factorization calls."""
import numpy as np
from .hermitian_eigensolver import _norm
from .cpu_acceleration import compiled


def packed_lu(a):
    f=np.array(a,order="C",copy=True); n=len(f); p=np.arange(n,dtype=np.int64)
    kernel=compiled("lu")
    if kernel is not None:
        kernel(f,p)
        if not np.isfinite(f).all(): raise ArithmeticError("nonfinite LU")
        return f,p
    for k in range(n):
        j=k+int(np.argmax(np.abs(f[k:,k]))); p[k]=j
        if f[j,k]==0: raise ArithmeticError(f'zero LU pivot {k+1}')
        f[[k,j]]=f[[j,k]]
        f[k+1:,k]/=f[k,k]
        f[k+1:,k+1:]-=f[k+1:,k,None]*f[k,None,k+1:]
    if not np.isfinite(f).all(): raise ArithmeticError('nonfinite LU')
    return f,p


def packed_solve(f,p,b):
    x=np.array(b,order="C",copy=True); n=len(f)
    kernel=compiled("solve")
    if kernel is not None:
        kernel(f,p,x)
        if not np.isfinite(x).all(): raise ArithmeticError("nonfinite solve")
        return x
    for k,j in enumerate(p): x[[k,j]]=x[[j,k]]
    for k in range(n): x[k+1:]-=f[k+1:,k,None]*x[k]
    for k in range(n-1,-1,-1):
        if f[k,k]==0: raise ArithmeticError('singular LU')
        x[k]/=f[k,k]; x[:k]-=f[:k,k,None]*x[k]
    if not np.isfinite(x).all(): raise ArithmeticError('nonfinite solve')
    return x


def chol_ldl(a,ldl):
    kernel=compiled("chol")
    if kernel is not None:
        return kernel(a,ldl)
    n=len(a); l=np.zeros_like(a); d=np.empty(n)
    for j in range(n):
        weights=d[:j] if ldl else 1.
        pivot=a[j,j].real-np.sum(np.abs(l[j,:j])**2*weights)
        if not np.isfinite(pivot) or (pivot==0 if ldl else pivot<=0):
            raise ArithmeticError(f'factorization pivot failure {j+1}')
        d[j]=pivot if ldl else 1.
        l[j,j]=1. if ldl else np.sqrt(pivot)
        l[j+1:,j]=(a[j+1:,j]-np.sum(l[j+1:,:j]*l[j,:j].conj()*weights,axis=1))/(pivot if ldl else l[j,j])
    if not np.isfinite(l).all(): raise ArithmeticError('nonfinite factor')
    return l,d


def economy_qr(a):
    kernel=compiled("qr")
    if kernel is not None:
        return kernel(a)
    m,n=a.shape; r=a.copy(); reflectors=[]
    for k in range(min(m,n)):
        x=r[k:,k].copy(); norm=_norm(x)
        if not norm: continue
        phase=x[0]/abs(x[0]) if x[0] else 1.
        v=x/norm; v[0]+=phase; v/=_norm(v)
        r[k:,k:]-=2*v[:,None]*(v.conj()@r[k:,k:])[None,:]
        r[k+1:,k]=0; reflectors.append((k,v))
    q=np.eye(m,min(m,n),dtype=a.dtype)
    for k,v in reversed(reflectors):
        q[k:]-=2*v[:,None]*(v.conj()@q[k:])[None,:]
    return q,r[:min(m,n)].copy()


def jacobi_svd(a,tol,max_sweeps):
    wide=a.shape[0]<a.shape[1]; b=np.array(a.conj().T if wide else a,order="F",copy=True); m,n=b.shape
    if n==0: return np.empty((a.shape[0],0),dtype=a.dtype),np.empty(0),np.empty((0,a.shape[1]),dtype=a.dtype)
    scale=max(np.max(np.abs(b.real)),np.max(np.abs(b.imag))); v=np.asfortranarray(np.eye(n,dtype=b.dtype))
    if scale: b/=scale
    kernel=compiled("jacobi")
    if kernel is not None: kernel(b,v,tol,max_sweeps)
    for sweep in range(0 if kernel is not None else max_sweeps):
        changed=False
        for p in range(n-1):
            for q in range(p+1,n):
                x,y=b[:,p].copy(),b[:,q].copy(); nx,ny=_norm(x),_norm(y)
                if not nx or not ny: continue
                corr=np.sum((x/nx).conj()*(y/ny))
                if abs(corr)<=tol: continue
                s0=max(nx,ny); aa,bb=nx/s0,ny/s0; z=aa*bb*abs(corr)
                if z==0: continue
                delta=(bb*bb-aa*aa)*.5
                t=np.copysign(1.,delta)*z/(abs(delta)+np.hypot(delta,z))
                c=1/np.hypot(1.,t); s=c*t*corr/abs(corr)
                b[:,p],b[:,q]=c*x-s.conjugate()*y,s*x+c*y
                x,y=v[:,p].copy(),v[:,q].copy(); v[:,p],v[:,q]=c*x-s.conjugate()*y,s*x+c*y
                changed=True
        if not changed: break
    else:
        if kernel is None: raise ArithmeticError('Jacobi SVD sweep cap reached')
    sigma=np.array([_norm(b[:,j]) for j in range(n)]); ix=np.argsort(-sigma,kind='stable'); sigma=sigma[ix]; b=b[:,ix]; v=v[:,ix]
    u=np.zeros_like(b)
    for j in range(n):
        if sigma[j]: u[:,j]=b[:,j]/sigma[j]; continue
        for k in range(m):
            x=np.zeros(m,dtype=b.dtype); x[k]=1
            for _ in range(2):
                for i in range(j): x-=np.sum(u[:,i].conj()*x)*u[:,i]
            norm=_norm(x)
            if norm>.1: u[:,j]=x/norm; break
        else: raise ArithmeticError('basis completion failed')
    sigma*=scale
    if not np.isfinite(sigma).all(): raise ArithmeticError('nonfinite singular values')
    return (v,sigma,u.conj().T) if wide else (u,sigma,v.conj().T)

# Historical internal name retained.
real_svd = jacobi_svd


def pivoted_ldl(a):
    """Complete symmetric pivot search, 1x1/2x2 blocks; A[p,p]=L D L^H.

    Not the LAPACK Bunch-Kaufman pivot convention. Singular blocks raise.
    """
    kernel=compiled("bk")
    if kernel is not None:
        try: return kernel(a)
        except ArithmeticError: pass
    h=a.copy(); n=len(h); l=np.eye(n,dtype=h.dtype)
    d=np.zeros_like(h); p=np.arange(n); k=0
    alpha=(1+np.sqrt(17))/8
    def swap(i,j):
        if i!=j:
            h[[i,j],:]=h[[j,i],:]; h[:,[i,j]]=h[:,[j,i]]
            l[[i,j],:k]=l[[j,i],:k]; p[[i,j]]=p[[j,i]]
    while k<n:
        b=h[k:,k:]; diag=np.abs(b.diagonal()); j=int(np.argmax(diag))
        off=np.abs(np.tril(b,-1)); i0,j0=np.unravel_index(np.argmax(off),off.shape)
        peak=off[i0,j0]
        if diag[j]>=alpha*peak:
            swap(k,k+j); width=1
        else:
            i,j=k+i0,k+j0
            swap(k,j)
            if i==k: i=j
            swap(k+1,i); width=2
        end=k+width; block=h[k:end,k:end].copy()
        d[k:end,k:end]=block
        f,piv=packed_lu(block)
        if end<n:
            # Hermitian block solve: X B = C.
            x=packed_solve(f,piv,h[end:,k:end].conj().T).conj().T
            l[end:,k:end]=x
            tail=h[end:,end:]- (x@block)@x.conj().T
            h[end:,end:]=tail*.5+tail.conj().T*.5
        k=end
    if not np.isfinite(l).all() or not np.isfinite(d).all():
        raise ArithmeticError('nonfinite pivoted LDL')
    return p,l,d
