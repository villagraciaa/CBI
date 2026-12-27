"""Independent Householder and implicit Wilkinson QL candidate solver.
NumPy supplies array arithmetic, not an eigensolver. Not an interval certificate.
"""
import numpy as np
import os

_FP64_TINY = np.finfo(np.float64).tiny
_FP64_EPS = np.finfo(np.float64).eps


def _ql_iteration(d,e,Z,tol,max_iter):
    n = len(d)
    for l in range(n):
        for iteration in range(max_iter+1):
            m = l
            while m < n-1:
                if abs(e[m]) <= max(_FP64_TINY,tol*(abs(d[m])+abs(d[m+1]))):
                    e[m] = 0.
                    break
                m += 1
            if m == l:
                break
            if iteration == max_iter:
                raise ArithmeticError('implicit QL iteration cap reached')
            # Equivalent Wilkinson correction without a potentially overflowing ratio.
            delta = (d[l+1]-d[l])*.5
            den = abs(delta)+np.hypot(delta,e[l])
            correction = np.copysign(abs(e[l])*(abs(e[l])/den),delta)
            g = d[m]-d[l]+correction
            s,c,p = 1.,1.,0.
            for i in range(m-1,l-1,-1):
                f,b = s*e[i],c*e[i]
                r = np.hypot(f,g)
                e[i+1] = r
                if r == 0:
                    d[i+1] -= p
                    e[m] = 0.
                    break
                s,c = f/r,g/r
                g = d[i+1]-p
                r = (d[i]-g)*s+2*c*b
                p = s*r
                d[i+1] = g+p
                g = c*r-b
                if Z.shape[0]:
                    for j in range(Z.shape[0]):
                        u,v = Z[j,i],Z[j,i+1]
                        Z[j,i],Z[j,i+1] = c*u-s*v,s*u+c*v
            else:
                d[l] -= p
                e[l],e[m] = g,0.


_ql_compiled = None
if os.environ.get("CBI_NUMBA_QL") == "1":
    try:
        from numba import njit
        _ql_compiled = njit(cache=True)(_ql_iteration)
    except ImportError:
        pass


def _norm(x):
    a = np.abs(x)
    s = np.max(a, initial=0.)
    return s * np.sqrt(np.sum((a/s)**2)) if s else 0.


def hermitian_tridiagonal(A, eigenvectors=True, hermitian_tol=None, block_size=32):
    A = np.asarray(A)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.dtype.kind not in 'biufc':
        raise ValueError('square numeric matrix required')
    H = np.array(A, dtype=np.complex128 if np.iscomplexobj(A) else np.float64, copy=True)
    if not np.isfinite(H).all():
        raise ValueError('nonfinite matrix')
    n = len(H)
    tol = 32*_FP64_EPS if hermitian_tol is None else float(hermitian_tol)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('invalid Hermitian tolerance')
    scale = max(np.max(np.abs(H.real), initial=0.), np.max(np.abs(H.imag), initial=0.))
    Q = np.eye(n, dtype=H.dtype) if eigenvectors else None
    if not scale:
        return np.zeros(n), np.zeros(max(n-1,0)), Q, 1.
    H /= scale
    if np.max(np.abs(H-H.conj().T), initial=0.) > tol:
        raise ValueError('matrix is not Hermitian')
    H = (H+H.conj().T)*.5
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError('invalid block size')
    from .hermitian_acceleration import blocked_reduce
    blocked_reduce(H,Q,_norm,block_size)
    sub = np.diag(H,-1)
    e = np.abs(sub)
    if Q is not None:
        phase = np.ones(n,dtype=H.dtype)
        for k in range(n-1):
            phase[k+1] = phase[k]*(sub[k]/e[k] if e[k] else 1.)
        Q *= phase[None,:]
    return np.diag(H).real.copy(),e,Q,scale


def tridiagonal_eigh(diagonal, off_diagonal, eigenvectors=True, tol=None, max_iter=100):
    d = np.array(diagonal,dtype=float,copy=True)
    off = np.asarray(off_diagonal,dtype=float)
    n = d.size
    if d.ndim != 1 or off.shape != (max(n-1,0),) or not np.isfinite(d).all() or not np.isfinite(off).all():
        raise ValueError('invalid tridiagonal input')
    tol = _FP64_EPS if tol is None else float(tol)
    if not np.isfinite(tol) or tol <= 0 or max_iter < 1:
        raise ValueError('invalid iteration controls')
    Z = np.eye(n) if eigenvectors else None
    e = np.zeros(n)
    e[:max(n-1,0)] = off
    scale = max(np.max(np.abs(d),initial=0.),np.max(np.abs(e),initial=0.))
    if not scale:
        return d,Z
    d /= scale
    e /= scale
    work = Z if Z is not None else np.empty((0,0))
    (_ql_compiled or _ql_iteration)(d,e,work,tol,max_iter)
    order = np.argsort(d,kind='stable')
    return d[order]*scale, Z[:,order] if Z is not None else None


def eigh(A, eigenvectors=True, tol=None, max_iter=100, hermitian_tol=None, *, method="ql", block_size=32, workers=1, certify_secular=False):
    if not isinstance(workers,int) or not 1 <= workers <= 64: raise ValueError("invalid worker budget")
    d,e,Q,scale = hermitian_tridiagonal(A,eigenvectors,hermitian_tol,block_size)
    if method == 'auto':
        from .calibrated_dispatch import choose
        method = choose(np.asarray(A),workers) if eigenvectors else 'ql'
    if method not in ('ql','divide_and_conquer'):
        raise ValueError('unknown eigensolver method')
    if method == 'divide_and_conquer' and eigenvectors:
        from .hermitian_acceleration import cuppen
        w,Z = cuppen(d,e,tridiagonal_eigh,tol,max_iter,workers=workers,certify_secular=certify_secular)
    else:
        w,Z = tridiagonal_eigh(d,e,eigenvectors,tol,max_iter)
    w *= scale
    if not np.isfinite(w).all():
        raise ArithmeticError('eigenvalue outside representable range')
    return (w,Q@Z) if eigenvectors else w


def eigvalsh(A, **kwargs):
    return eigh(A,eigenvectors=False,**kwargs)
