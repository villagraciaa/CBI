"""Opt-in cached JIT kernels; no fastmath or external factorization calls."""
import os
from functools import lru_cache
import numpy as np

@lru_cache(maxsize=None)
def compiled(name):
    if os.environ.get('CBI_NUMBA_CPU') != '1':
        return None
    try:
        from numba import njit
    except ImportError:
        return None
    return njit(cache=True, fastmath=False)(globals()['_' + name])

def _gemm(a,b,c):
    m,k=a.shape; n=b.shape[1]
    c[:,:]=0
    for ii in range(0,m,64):
        for kk in range(0,k,32):
            for jj in range(0,n,64):
                for i in range(ii,min(ii+64,m)):
                    for p in range(kk,min(kk+32,k)):
                        for j in range(jj,min(jj+64,n)):
                            c[i,j]+=a[i,p]*b[p,j]

def _lu(f,p):
    n=len(f)
    for k in range(n):
        j=k
        for i in range(k+1,n):
            if abs(f[i,k])>abs(f[j,k]): j=i
        p[k]=j
        if f[j,k]==0: raise ArithmeticError('zero LU pivot')
        for t in range(n):
            tmp=f[k,t]; f[k,t]=f[j,t]; f[j,t]=tmp
        for i in range(k+1,n):
            f[i,k]/=f[k,k]
            for t in range(k+1,n): f[i,t]-=f[i,k]*f[k,t]

def _solve(f,p,x):
    n=len(f)
    for k in range(n):
        j=p[k]
        for t in range(x.shape[1]):
            tmp=x[k,t]; x[k,t]=x[j,t]; x[j,t]=tmp
    for k in range(n):
        for i in range(k+1,n):
            for t in range(x.shape[1]): x[i,t]-=f[i,k]*x[k,t]
    for k in range(n-1,-1,-1):
        if f[k,k]==0: raise ArithmeticError('singular LU')
        for t in range(x.shape[1]): x[k,t]/=f[k,k]
        for i in range(k):
            for t in range(x.shape[1]): x[i,t]-=f[i,k]*x[k,t]

# Vectorized trailing updates; sequential pivot/reflector dependencies retained.
def _chol(a,ldl):
    n=len(a); l=np.zeros_like(a); d=np.ones(n)
    for j in range(n):
        pivot=a[j,j].real-np.sum(np.abs(l[j,:j])**2*d[:j])
        if not np.isfinite(pivot) or (pivot==0 if ldl else pivot<=0): raise ArithmeticError('invalid pivot')
        d[j]=pivot if ldl else 1.
        l[j,j]=1. if ldl else np.sqrt(pivot)
        for i in range(j+1,n):
            l[i,j]=(a[i,j]-np.sum(l[i,:j]*np.conj(l[j,:j])*d[:j]))/(pivot if ldl else l[j,j])
    return l,d

def _qr(a):
    m,n=a.shape; r=min(m,n); h=a.copy(); v=np.zeros((m,r),dtype=a.dtype)
    for k in range(r):
        x=h[k:,k].copy(); scale=np.max(np.abs(x))
        if scale==0: continue
        x/=scale; x/=np.sqrt(np.sum(np.abs(x)**2)); x[0]+=x[0]/abs(x[0]) if x[0]!=0 else 1.
        x/=np.sqrt(np.sum(np.abs(x)**2)); v[k:,k]=x
        for j in range(k,n): h[k:,j]-=2*x*np.sum(np.conj(x)*h[k:,j])
        h[k+1:,k]=0
    q=np.eye(m,r,dtype=a.dtype)
    for k in range(r-1,-1,-1):
        x=v[k:,k]
        for j in range(r): q[k:,j]-=2*x*np.sum(np.conj(x)*q[k:,j])
    return q,h[:r].copy()

def _jacobi(b,v,tol,max_sweeps):
    m,n=b.shape
    for sweep in range(max_sweeps):
        changed=False
        for p in range(n-1):
            for q in range(p+1,n):
                x=b[:,p].copy(); y=b[:,q].copy(); sx=np.max(np.abs(x)); sy=np.max(np.abs(y))
                if sx==0 or sy==0: continue
                nx=sx*np.sqrt(np.sum(np.abs(x/sx)**2)); ny=sy*np.sqrt(np.sum(np.abs(y/sy)**2))
                corr=np.sum(np.conj(x/nx)*(y/ny))
                if abs(corr)<=tol: continue
                s0=max(nx,ny); aa=nx/s0; bb=ny/s0; z=aa*bb*abs(corr)
                if z==0: continue
                delta=(bb*bb-aa*aa)*.5; t=np.copysign(1.,delta)*z/(abs(delta)+np.hypot(delta,z)); c=1/np.hypot(1.,t); s=c*t*corr/abs(corr)
                b[:,p]=c*x-np.conj(s)*y; b[:,q]=s*x+c*y
                x=v[:,p].copy(); y=v[:,q].copy(); v[:,p]=c*x-np.conj(s)*y; v[:,q]=s*x+c*y
                changed=True
        if not changed: return
    raise ArithmeticError('Jacobi sweep cap reached')

def _radix(x,rev,w):
    batch,n=x.shape; y=np.empty_like(x)
    for b in range(batch):
        for i in range(n): y[b,i]=x[b,rev[i]]
    length=2
    while length<=n:
        h=length//2; stride=n//length
        for b in range(batch):
            for start in range(0,n,length):
                for j in range(h):
                    u=y[b,start+j]; v=w[j*stride]*y[b,start+j+h]
                    y[b,start+j]=u+v; y[b,start+j+h]=u-v
        length*=2
    return y

def _bk(a):
    n=len(a); h=a.copy(); l=np.eye(n,dtype=a.dtype); d=np.zeros_like(a); p=np.arange(n); k=0; alpha=(1+np.sqrt(17.))/8
    while k<n:
        width=1; kp=k; col=0.; imax=k
        for i in range(k+1,n):
            if abs(h[i,k])>col: col=abs(h[i,k]); imax=i
        akk=abs(h[k,k])
        if col>0 and akk<alpha*col:
            row=0.
            for j in range(k,n):
                if j!=imax: row=max(row,abs(h[imax,j]))
            if akk<alpha*col*(col/row):
                kp=imax
                if abs(h[imax,imax])<alpha*row: width=2
        t=k+width-1
        if kp!=t:
            tmp=h[t,:].copy(); h[t,:]=h[kp,:]; h[kp,:]=tmp
            tmp=h[:,t].copy(); h[:,t]=h[:,kp]; h[:,kp]=tmp
            tmp=l[t,:k].copy(); l[t,:k]=l[kp,:k]; l[kp,:k]=tmp
            z=p[t]; p[t]=p[kp]; p[kp]=z
        end=k+width; d[k:end,k:end]=h[k:end,k:end]
        if width==1:
            z=h[k,k].real
            if z==0: raise ArithmeticError('singular pivot')
            l[end:,k]=h[end:,k]/z
        else:
            aa=h[k,k].real; bb=h[k,k+1]; cc=h[k+1,k+1].real; scale=max(abs(aa),abs(bb),abs(cc)); aa/=scale; bb/=scale; cc/=scale
            det=aa*cc-abs(bb)**2
            if abs(det)<=np.finfo(np.float64).eps: raise ArithmeticError('unstable block pivot')
            x=h[end:,k]/scale; y=h[end:,k+1]/scale
            l[end:,k]=(cc*x-np.conj(bb)*y)/det; l[end:,k+1]=(aa*y-bb*x)/det
        for i in range(end,n):
            for j in range(end,i+1):
                z=h[i,j]
                for u in range(k,end):
                    for v in range(k,end): z-=l[i,u]*d[u,v]*np.conj(l[j,v])
                h[i,j]=z; h[j,i]=np.conj(z)
        k=end
    return p,l,d
