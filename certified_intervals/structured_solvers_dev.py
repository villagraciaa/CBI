"""Stage 41 opt-in structured solvers; all proof results are uncertified DEV.

Real finite intervals, fixed common dyadic grid. No dense Gram matrix or inverse.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from operator import index
from .core import Interval
from .sparse_solvers_dev import (RealIntervalCSR, SparseSolverDEVResult, _iv,
    _vec, _mag, _mig, _weights, _point_candidate, solve_sparse_linear_dev)


@dataclass(frozen=True, slots=True)
class RealRectangularIntervalCSR:
    """Real m-by-n interval CSR; omitted entries are exactly zero."""
    indptr: tuple[int, ...]
    indices: tuple[int, ...]
    data: tuple[Interval, ...]
    ncols: int
    bits: int = 128

    def __post_init__(self):
        n, bits = index(self.ncols), index(self.bits)
        Interval.point(0, bits)
        p, j = tuple(map(index, self.indptr)), tuple(map(index, self.indices))
        a = tuple(_iv(v, bits) for v in self.data)
        if n < 1 or len(p) < 2 or p[0] != 0 or p[-1] != len(j) or len(j) != len(a):
            raise ValueError('invalid rectangular CSR')
        for s, t in zip(p, p[1:]):
            if not 0 <= s <= t <= len(j):
                raise ValueError('invalid CSR row pointers')
            prev = -1
            for k in range(s, t):
                if not prev < j[k] < n:
                    raise ValueError('columns must be sorted, unique and in range')
                prev = j[k]
        for name, val in (('ncols',n),('bits',bits),('indptr',p),('indices',j),('data',a)):
            object.__setattr__(self,name,val)

    @property
    def nrows(self):
        return len(self.indptr)-1

    def row(self,i):
        return range(self.indptr[i],self.indptr[i+1])


def _settings(rtol,maxiter):
    if not isfinite(rtol) or not 0 < rtol < 1 or index(maxiter) < 1:
        raise ValueError('invalid iteration settings')


def _midpoint_csr(A,b,shape):
    import numpy as np
    from scipy.sparse import csr_matrix
    data = np.fromiter((float(v.midpoint) for v in A.data),dtype=np.float64,count=len(A.data))
    rhs = np.fromiter((float(v.midpoint) for v in b),dtype=np.float64,count=len(b))
    if not np.isfinite(data).all() or not np.isfinite(rhs).all():
        raise ArithmeticError('nonfinite midpoint; supply an explicit dyadic candidate')
    return csr_matrix((data,A.indices,A.indptr),shape=shape),rhs


def solve_minres_dev(A: RealIntervalCSR, rhs, *, candidate=None, weights=None,
                     rtol=1e-12,maxiter=1000):
    """Symmetric FP64 MINRES candidate + independent Stage40 proof.

    Indefinite matrices are allowed; no SPD assertion. Weighted dominance
    remains necessary for this particular proof, not for MINRES itself.
    Explicit candidate bypasses SciPy and symmetry check (proof is general).
    """
    if not isinstance(A,RealIntervalCSR):
        raise TypeError('A must be RealIntervalCSR')
    _settings(rtol,maxiter)
    b = _vec(rhs,A.n,A.bits)
    if candidate is None:
        import numpy as np
        from scipy.sparse.linalg import minres
        from scipy.sparse import diags
        mat,br = _midpoint_csr(A,b,(A.n,A.n))
        if (mat != mat.T).nnz:
            raise ValueError('MINRES requires a symmetric midpoint matrix')
        d = np.abs(mat.diagonal())
        with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
            inv = 1.0/d
        M = diags(inv) if np.isfinite(inv).all() and (inv>0).all() else None
        x,info = minres(mat,br,rtol=rtol,maxiter=index(maxiter),M=M)
        if not np.isfinite(x).all():
            raise ArithmeticError(f'nonfinite MINRES candidate; info={info}')
        candidate = tuple(map(float,x))
    return solve_sparse_linear_dev(A,b,candidate=candidate,weights=weights,
                                   rtol=rtol,maxiter=maxiter)


def solve_sparse_least_squares_dev(A: RealRectangularIntervalCSR,rhs,*,
        candidate=None,method='lsmr',weights=None,rtol=1e-12,maxiter=1000):
    """Enclose every unique unregularized real least-squares minimizer.

    Weighted dominance of A.T A bounded without forming it. Input m>=n;
    failure to prove full column rank returns inconclusive. Exact integer
    residual products accumulate on S**2, A.T residual on S**3.
    """
    if not isinstance(A,RealRectangularIntervalCSR):
        raise TypeError('A must be RealRectangularIntervalCSR')
    if method not in ('lsqr','lsmr','zero'):
        raise ValueError('unknown least-squares candidate method')
    _settings(rtol,maxiter)
    m,n,bits = A.nrows,A.ncols,A.bits
    if m<n:
        return SparseSolverDEVResult(None,'DEV_PROOF_INCONCLUSIVE','gram_row_bound')
    b,w = _vec(rhs,m,bits),_weights(weights,n)
    S=1<<bits
    # Every margin is on S**2; no pairwise column products or fill-in.
    margins=[0]*n
    for i in range(m):
        q=sum(_mag(A.data[k])*w[A.indices[k]] for k in A.row(i))
        for k in A.row(i):
            j,a=A.indices[k],A.data[k]
            v=_mag(a)
            margins[j]+=_mig(a)**2*w[j]-v*(q-v*w[j])
    if any(d<=0 for d in margins):
        return SparseSolverDEVResult(None,'DEV_PROOF_INCONCLUSIVE','gram_row_bound')
    if candidate is None:
        if method=='zero':
            candidate=(0,)*n
        else:
            import numpy as np
            from scipy.sparse.linalg import lsqr,lsmr
            mat,br=_midpoint_csr(A,b,(m,n))
            if method=='lsqr':
                x=lsqr(mat,br,atol=rtol,btol=rtol,iter_lim=index(maxiter),damp=0.0)[0]
            else:
                x=lsmr(mat,br,atol=rtol,btol=rtol,maxiter=index(maxiter),damp=0.0)[0]
            if not np.isfinite(x).all():
                raise ArithmeticError('nonfinite least-squares candidate')
            candidate=tuple(map(float,x))
    x=_point_candidate(candidate,n,bits)
    g_lo,g_hi=[0]*n,[0]*n
    for i in range(m):
        lo=hi=0
        for k in A.row(i):
            a,v=A.data[k],x[A.indices[k]]
            p,q=a.lo*v,a.hi*v
            lo+=min(p,q); hi+=max(p,q)
        rlo,rhi=b[i].lo*S-hi,b[i].hi*S-lo
        for k in A.row(i):
            j,a=A.indices[k],A.data[k]
            p=(a.lo*rlo,a.lo*rhi,a.hi*rlo,a.hi*rhi)
            g_lo[j]+=min(p); g_hi[j]+=max(p)
    radius=Fraction(0); gmax=0
    for lo,hi,d in zip(g_lo,g_hi,margins):
        v=max(abs(lo),abs(hi)); gmax=max(gmax,v)
        radius=max(radius,Fraction(v,S*d))
    out=tuple(Interval.bounds(Fraction(v,S)-wi*radius,
                              Fraction(v,S)+wi*radius,bits) for v,wi in zip(x,w))
    return SparseSolverDEVResult(out,'DEV_CPU_PROOF_PENDING','gram_row_bound',
                                 Fraction(gmax,S**3),radius)


def solve_banded_linear_dev(rows,rhs,*,lower_bandwidth,upper_bandwidth,bits=128):
    """Compact interval banded LU without pivoting, one RHS.

    Row i contains exactly columns max(0,i-l)..min(n-1,i+u) in order.
    Each pivot must exclude zero. No dense storage or band fill beyond l,u.
    Returns pending enclosure or inconclusive; no claim of certification.
    """
    l,u=index(lower_bandwidth),index(upper_bandwidth)
    data=[list(_iv(a,bits) for a in row) for row in rows]
    n=len(data)
    if n<1 or not 0<=l<n or not 0<=u<n:
        raise ValueError('invalid band dimensions')
    start=[max(0,i-l) for i in range(n)]
    end=[min(n,i+u+1) for i in range(n)]
    if any(len(row)!=e-s for row,s,e in zip(data,start,end)):
        raise ValueError('incorrect compact row width')
    b=list(_vec(rhs,n,bits))
    for k in range(n):
        row=data[k]; s=start[k]; pivot=row[k-s]
        if _mig(pivot)==0:
            return SparseSolverDEVResult(None,'DEV_PROOF_INCONCLUSIVE','interval_banded_lu')
        for i in range(k+1,min(n,k+l+1)):
            ri,si=data[i],start[i]
            a=ri[k-si]
            if a.lo==a.hi==0:
                continue
            f=a/pivot
            for j in range(k+1,end[k]):
                ri[j-si]=ri[j-si]-f*row[j-s]
            b[i]=b[i]-f*b[k]
    # Reuse RHS array for backward substitution; subdiagonal storage ignored.
    for i in range(n-1,-1,-1):
        row,s=data[i],start[i]
        v=b[i]
        for j in range(i+1,end[i]):
            v=v-row[j-s]*b[j]
        b[i]=v/row[i-s]
    return SparseSolverDEVResult(tuple(b),'DEV_CPU_PROOF_PENDING','interval_banded_lu')
