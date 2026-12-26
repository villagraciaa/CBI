"""Independent native dense DEV factorizations, no external LAPACK calls.
The custom C ABI is not LAPACK's ABI. Numerical runtime validation is deferred.
"""
from __future__ import annotations
import ctypes as ct
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from importlib import resources
from pathlib import Path
import math
import os
import subprocess
import sys
import tempfile
from .linalg import Matrix
from .native_blas_dev import NativeBLASDEV


def build_native_lapack_dev(output, *, compiler='c++'):
    """Explicit POSIX build; no automatic compilation or installation."""
    if os.name != 'posix':
        raise RuntimeError('native DEV build supports POSIX only')
    dest = Path(output).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = resources.files('certified_intervals').joinpath('native','lapack_dev.cpp')
    with resources.as_file(src) as path, tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        target = Path(tmp)/dest.name
        cmd = [compiler, '-std=c++17', '-O3', '-fPIC', '-dynamiclib' if sys.platform=='darwin' else '-shared']
        subprocess.run(cmd+[str(path),'-o',str(target)],check=True)
        os.replace(target,dest)
    return dest


@lru_cache(maxsize=8)
def _load(path):
    lib=ct.CDLL(path)
    lib.cbi_lapack_dev_abi.argtypes=[];lib.cbi_lapack_dev_abi.restype=ct.c_int
    if lib.cbi_lapack_dev_abi()!=1:raise RuntimeError('native LAPACK DEV ABI mismatch')
    i,p,f=ct.c_int64,ct.c_void_p,ct.c_double
    for pre in ('d','z'):
        for name,args in [('getrf',[i,p,p,p]),('getrs',[i,i,p,p,p,p]),('potrf',[i,p,p,p]),('ldl',[i,p,p,p]),('geqrf',[i,i,p,p,p])]:
            fn=getattr(lib,'cbi_'+pre+name);fn.argtypes=args;fn.restype=ct.c_int
    lib.cbi_dsyev.argtypes=[i,p,p,p,f,i];lib.cbi_dsyev.restype=ct.c_int
    lib.cbi_dgesvd.argtypes=[i,i,p,p,p,p,f,i];lib.cbi_dgesvd.restype=ct.c_int
    return lib


@dataclass(frozen=True)
class NativeLUDEV:
    """Packed unit-lower/upper factors and sequential zero-based row swaps."""
    packed: object
    pivots: object
    certified: bool=False
    status: str='DEV_NATIVE_LAPACK_PENDING'


@dataclass(frozen=True)
class NativeDenseSolveProofDEVResult:
    contraction_upper: Fraction
    residual_inf_upper: Fraction
    column_error_radii: tuple | None
    enclosure: Matrix | None
    status: str='DEV_NATIVE_LAPACK_PROOF_PENDING'
    certified: bool=False


class NativeLAPACKDEV:
    """CPU FP64/complex128 dense subset with explicit native library path.
    Conservative principal numeric payload cap excludes caller-owned arrays,
    Python/allocator overhead and finite-check/reordering temporary buffers.
    Never auto-selected; no LAPACK ABI or runtime certificate implied.
    """
    certified=False
    status='DEV_NATIVE_LAPACK_PENDING'
    def __init__(self, *, library, blas=None, max_payload_bytes=256*1024**2):
        import numpy as np
        self.np=np;self.lib=_load(str(Path(library).expanduser().resolve()))
        self.cap=int(max_payload_bytes)
        if self.cap<=0:raise ValueError('positive payload cap required')
        if blas is not None and (not isinstance(blas,NativeBLASDEV) or blas.backend!='cpu'):
            raise TypeError('optional Stage61 native CPU BLAS instance required')
        self.blas=blas
    def _cap(self,nbytes):
        if nbytes>self.cap:raise MemoryError('native LAPACK principal payload cap')
    def _matrix(self,x,*,square=False,hermitian=False,real=False):
        np=self.np;a=np.asarray(x)
        if a.ndim!=2 or min(a.shape)<1 or max(a.shape)>2147483647 or a.dtype.kind not in 'biufc':raise ValueError('nonempty numeric matrix required')
        if real and a.dtype.kind=='c':raise TypeError('real matrix required for this spectral routine')
        if (square or hermitian) and a.shape[0]!=a.shape[1]:raise ValueError('square matrix required')
        dtype=np.complex128 if a.dtype.kind=='c' else np.float64
        self._cap(a.size*np.dtype(dtype).itemsize)
        a=np.ascontiguousarray(a,dtype=dtype)
        if not bool(np.all(np.isfinite(a))):raise ValueError('nonfinite input')
        if hermitian and not bool(np.array_equal(a,a.conj().T)):raise ValueError('exact Hermitian symmetry of promoted input required')
        return a
    @staticmethod
    def _ptr(a):return ct.c_void_p(a.ctypes.data)
    def _fn(self,a,name):return getattr(self.lib,'cbi_'+('z' if a.dtype.kind=='c' else 'd')+name)
    @staticmethod
    def _check(code):
        if code>0:raise ArithmeticError(f'numerical pivot failure at 1-based index {code}')
        if code==-4:raise ArithmeticError('Jacobi sweep cap reached without convergence')
        if code:raise ArithmeticError(f'native LAPACK kernel failure code {code}')
    def lu(self,A):
        np=self.np;a=self._matrix(A,square=True);n=a.shape[0]
        self._cap(3*a.nbytes+8*n)
        f=np.empty_like(a);p=np.empty(n,dtype=np.int64)
        self._check(self._fn(a,'getrf')(n,self._ptr(a),self._ptr(f),self._ptr(p)))
        f.flags.writeable=False;p.flags.writeable=False
        return NativeLUDEV(f,p)
    def unpack_lu(self,factor):
        """Return row permutation indices, L, U such that A[perm,:] ≈ L U."""
        f,p=self._factor(factor);np=self.np;n=f.shape[0]
        self._cap(4*f.nbytes+16*n)
        perm=np.arange(n,dtype=np.int64)
        for k,j in enumerate(p):perm[k],perm[j]=perm[j],perm[k]
        l=np.tril(f,-1);np.fill_diagonal(l,1)
        return perm,l,np.triu(f)
    def _factor(self,factor):
        np=self.np
        if not isinstance(factor,NativeLUDEV):raise TypeError('NativeLUDEV required')
        f=self._matrix(factor.packed,square=True);p=np.asarray(factor.pivots)
        n=f.shape[0]
        if p.dtype.kind not in 'iu' or p.shape!=(n,) or any(int(j)<k or int(j)>=n for k,j in enumerate(p)):
            raise ValueError('invalid LU pivot indices')
        return f,np.ascontiguousarray(p,dtype=np.int64)
    def lu_solve(self,factor,b):
        np=self.np;f,p=self._factor(factor);n=f.shape[0];raw=np.asarray(b);vector=raw.ndim==1
        if vector:raw=raw[:,None]
        a=self._matrix(raw)
        if a.shape[0]!=n:raise ValueError('rhs row mismatch')
        dtype=np.complex128 if f.dtype.kind=='c' or a.dtype.kind=='c' else np.float64
        item=np.dtype(dtype).itemsize;self._cap((2*f.size+3*a.size)*item+8*n)
        f=np.ascontiguousarray(f,dtype=dtype);a=np.ascontiguousarray(a,dtype=dtype);x=np.empty_like(a)
        self._check(self._fn(f,'getrs')(n,a.shape[1],self._ptr(f),self._ptr(p),self._ptr(a),self._ptr(x)))
        return x[:,0] if vector else x
    def solve(self,A,b,*,refinement_steps=0):
        """Optional same-precision residual refinement using Stage61 native GEMM.
        Accept only a strictly improved maximum component magnitude residual.
        No conditioning or forward-accuracy claim from this numerical test.
        """
        np=self.np;steps=int(refinement_steps)
        if steps<0 or steps>100:raise ValueError('refinement_steps must be 0..100')
        if steps and self.blas is None:raise ValueError('refinement requires explicit native BLAS instance')
        a=self._matrix(A,square=True);factor=self.lu(a);x=self.lu_solve(factor,b)
        if not steps:return x
        vector=x.ndim==1;xx=x[:,None] if vector else x;bb=np.asarray(b).reshape(xx.shape).astype(xx.dtype,copy=False)
        self._cap(4*a.size*xx.dtype.itemsize+8*xx.nbytes+8*a.shape[0])
        r=bb-self.blas.gemm(a,xx)
        for _ in range(steps):
            if not bool(np.all(np.isfinite(r))):raise ArithmeticError('nonfinite refinement residual')
            y=xx+self.lu_solve(factor,r)
            rr=bb-self.blas.gemm(a,y)
            if not bool(np.all(np.isfinite(rr))) or float(np.max(np.abs(rr)))>=float(np.max(np.abs(r))):break
            xx,r=y,rr
        return xx[:,0] if vector else xx
    def inverse(self,A):
        a=self._matrix(A,square=True);self._cap(6*a.nbytes+8*a.shape[0])
        return self.solve(a,self.np.eye(a.shape[0],dtype=a.dtype))
    def cholesky(self,A):
        """Lower factor A≈L L^H; rejects nonpositive computed pivots."""
        return self._chol(A,False)[0]
    def ldlt(self,A):
        """Unpivoted 1x1 LDL^H; not a Bunch-Kaufman indefinite solver."""
        return self._chol(A,True)
    def _chol(self,A,ldl):
        np=self.np;a=self._matrix(A,hermitian=True);n=a.shape[0]
        self._cap(4*a.nbytes+8*n);l=np.empty_like(a);d=np.empty(n,dtype=np.float64)
        self._check(self._fn(a,'ldl' if ldl else 'potrf')(n,self._ptr(a),self._ptr(l),self._ptr(d)))
        return l,d
    def qr(self,A):
        """Economy Householder QR for m>=n (including rank-deficient input)."""
        np=self.np;a=self._matrix(A);m,n=a.shape
        if m<n:raise ValueError('economy QR currently requires m>=n')
        self._cap(4*a.nbytes+2*n*n*a.itemsize+8*n)
        q=np.empty_like(a);r=np.empty((n,n),dtype=a.dtype)
        self._check(self._fn(a,'geqrf')(m,n,self._ptr(a),self._ptr(q),self._ptr(r)))
        return q,r
    @staticmethod
    def _spectral_controls(tol,max_sweeps):
        tol=float(tol);s=int(max_sweeps)
        if not math.isfinite(tol) or not 0<tol<1 or not 1<=s<=100000:raise ValueError('invalid spectral convergence controls')
        return tol,s
    def eigh(self,A,*,tol=1e-14,max_sweeps=100):
        """Real symmetric cyclic Jacobi; sorted ascending eigenvalues."""
        np=self.np;a=self._matrix(A,hermitian=True,real=True);n=a.shape[0];tol,s=self._spectral_controls(tol,max_sweeps)
        self._cap(4*a.nbytes+16*n);w=np.empty(n);v=np.empty_like(a)
        self._check(self.lib.cbi_dsyev(n,self._ptr(a),self._ptr(w),self._ptr(v),tol,s))
        ix=np.argsort(w,kind='stable');return w[ix],v[:,ix]
    def svd(self,A,*,tol=1e-13,max_sweeps=100):
        """Real thin SVD using one-sided Jacobi without forming A^T A.
        Wide inputs use the transpose route. Zero computed singular directions
        are completed by two-pass MGS; tiny nonzero directions remain numerical.
        """
        np=self.np;a=self._matrix(A,real=True);m,n=a.shape;tol,sweeps=self._spectral_controls(tol,max_sweeps)
        wide=m<n
        if wide:a=np.ascontiguousarray(a.T);m,n=a.shape
        self._cap(5*a.nbytes+3*n*n*8+24*n+16*m)
        u=np.empty_like(a);s=np.empty(n);v=np.empty((n,n))
        self._check(self.lib.cbi_dgesvd(m,n,self._ptr(a),self._ptr(u),self._ptr(s),self._ptr(v),tol,sweeps))
        ix=np.argsort(-s,kind='stable');u,s,v=u[:,ix],s[ix],v[:,ix]
        for j in range(n):
            if s[j]!=0:continue
            # A zero direction contributes nothing to reconstruction. Complete
            # its left basis independently, avoiding an explicit m x m identity.
            for i in range(m):
                t=np.zeros(m);t[i]=1
                for _ in range(2):
                    for k in range(j):t-=float(np.sum(u[:,k]*t))*u[:,k]
                norm=math.sqrt(float(np.sum(t*t)))
                if norm>0.1:u[:,j]=t/norm;break
            else:raise ArithmeticError('zero singular-vector completion failed')
        return (v,s,u.T) if wide else (u,s,v.T)


def verify_native_dense_solve_dev(A: Matrix,B: Matrix,candidate,approx_inverse,*,max_entries=65536):
    """Independent interval contraction proof for real/complex dense solves.
    R and X0 are interpreted as their supplied finite FP values (outward
    enclosures on A.bits). Uniform bound for every admissible A and B.
    No production certification flag; inconclusive if contraction >=1.
    """
    from .core import Interval
    from .complex import ComplexBall
    if not isinstance(A,Matrix) or not isinstance(B,Matrix):raise TypeError('interval A and B required')
    n=A.nrows
    if A.ncols!=n or B.nrows!=n or B.bits!=A.bits or B.is_complex!=A.is_complex:raise ValueError('matrix mismatch')
    if max(n*n,n*B.ncols)>int(max_entries):raise MemoryError('dense proof entry cap')
    def point(v):
        if hasattr(v,'item'):v=v.item()
        if A.is_complex:
            z=complex(v)
            if not (math.isfinite(z.real) and math.isfinite(z.imag)):raise ValueError('nonfinite proof input')
            return ComplexBall.point(Fraction.from_float(z.real),Fraction.from_float(z.imag),A.bits)
        if isinstance(v,complex):raise TypeError('real proof input required')
        return Interval.point(Fraction(v),A.bits)
    def mat(x,shape):
        rr=[list(row) for row in x]
        if len(rr)!=shape[0] or any(len(row)!=shape[1] for row in rr):raise ValueError('candidate matrix shape mismatch')
        return Matrix([[point(v) for v in row] for row in rr],bits=A.bits,complex_=A.is_complex)
    R=mat(approx_inverse,(n,n));X=mat(candidate,B.shape)
    I=Matrix.identity(n,bits=A.bits,complex_=A.is_complex)
    E=I-R@A;q=E.norm_inf_upper();res=B-A@X;resnorm=res.norm_inf_upper()
    if q>=1:return NativeDenseSolveProofDEVResult(q,resnorm,None,None,status='DEV_NATIVE_LAPACK_PROOF_INCONCLUSIVE')
    defect=R@res
    def mag(v):
        return v.abs().upper if A.is_complex else max(abs(v.lower),abs(v.upper))
    radii=tuple(max(mag(defect[i,j]) for i in range(n))/(1-q) for j in range(B.ncols))
    def widen(v,r):
        if A.is_complex:return ComplexBall(Interval.bounds(v.real.lower-r,v.real.upper+r,A.bits),Interval.bounds(v.imag.lower-r,v.imag.upper+r,A.bits))
        return Interval.bounds(v.lower-r,v.upper+r,A.bits)
    enclosure=Matrix([[widen(X[i,j],radii[j]) for j in range(B.ncols)] for i in range(n)],bits=A.bits,complex_=A.is_complex)
    return NativeDenseSolveProofDEVResult(q,resnorm,radii,enclosure)
