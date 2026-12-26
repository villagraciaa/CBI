"""Independent FP64 BLAS-like DEV subset, never auto-selected or certified.
CPU compiled C++ via explicit build; GPU native tiled GEMM and CuPy primitives.
Row-major arrays, no legacy Fortran/CBLAS ABI. Optional NumPy/CuPy dependencies.
"""
from __future__ import annotations
import ctypes as ct
from functools import lru_cache
from importlib import resources
from pathlib import Path
import os, subprocess, tempfile, sys
from dataclasses import dataclass
from .linalg import Matrix


def build_native_blas_dev(output, *, compiler='c++', openmp=False):
    """Explicit build on POSIX (Linux/macOS); no install or implicit compilation."""
    if os.name != 'posix':
        raise RuntimeError('native DEV build supports POSIX hosts only')
    dest=Path(output).expanduser().resolve()
    dest.parent.mkdir(parents=True,exist_ok=True)
    src=resources.files('certified_intervals').joinpath('native','blas_dev.cpp')
    with resources.as_file(src) as path, tempfile.TemporaryDirectory(dir=dest.parent) as work:
        target=Path(work)/dest.name
        cmd=[compiler,'-std=c++17','-O3','-fPIC', '-dynamiclib' if sys.platform=='darwin' else '-shared']
        if openmp: cmd.append('-fopenmp')
        subprocess.run(cmd+[str(path),'-o',str(target)],check=True)
        os.replace(target,dest)
    return dest


@lru_cache(maxsize=8)
def _load(path):
    lib=ct.CDLL(path)
    lib.cbi_blas_dev_abi.argtypes=[];lib.cbi_blas_dev_abi.restype=ct.c_int
    if lib.cbi_blas_dev_abi()!=1: raise RuntimeError('native BLAS DEV ABI mismatch')
    i,p=ct.c_int64,ct.c_void_p
    for pre in ('d','z'):
        for name,args,ret in [('gemm',[i,i,i,p,p,p],None),('gemv',[i,i,p,p,p],None),('axpy',[i,p,p,p,p],None),('dot',[i,p,p,p,ct.c_int],None),('nrm2',[i,p],ct.c_double)]:
            fn=getattr(lib,'cbi_'+pre+name);fn.argtypes=args;fn.restype=ret
    return lib


@lru_cache(maxsize=16)
def _cuda_module(device):
    import cupy as cp
    with cp.cuda.Device(device):
        src=resources.files('certified_intervals').joinpath('gpu','blas_fp64_dev.cu').read_text()
        return cp.RawModule(code=src,options=('--std=c++11',))


class NativeBLASDEV:
    """Explicit backend. Inputs promoted to float64/complex128, output newly allocated.
    Output cap applies to primary result only, not staging, inputs or temporary arrays.
    GPU context is selected on each call. Finite input/output required.
    """
    certified=False
    status='DEV_NATIVE_BLAS_PENDING'
    def __init__(self, *, backend='cpu', library=None, gpu_device=None, max_output_bytes=256*1024**2):
        import numpy as np
        self.np=np;self.backend=backend;self.cap=int(max_output_bytes)
        if self.cap<=0:raise ValueError('positive output cap required')
        if backend=='cpu':
            if library is None:raise ValueError('explicit compiled native library path required')
            self.lib=_load(str(Path(library).expanduser().resolve()));self.xp=np;self.device=None
        elif backend=='gpu':
            import cupy as cp
            self.xp=cp;self.device=cp.cuda.Device().id if gpu_device is None else int(gpu_device)
        else:raise ValueError('backend must be cpu or gpu')
    def _context(self):
        from contextlib import nullcontext
        return nullcontext() if self.backend=='cpu' else self.xp.cuda.Device(self.device)
    def _arrays(self,*xs):
        xp=self.xp
        raw=[xp.asarray(x) for x in xs]
        if any(a.dtype.kind not in 'biufc' for a in raw):raise TypeError('numeric array required')
        dtype=xp.complex128 if any(a.dtype.kind=='c' for a in raw) else xp.float64
        out=[xp.ascontiguousarray(a,dtype=dtype) for a in raw]
        if any(not bool(xp.all(xp.isfinite(a))) for a in out):raise ValueError('nonfinite input')
        return out
    def _empty(self,shape,dtype):
        from math import prod
        if prod(shape)*self.np.dtype(dtype).itemsize>self.cap:raise MemoryError('native BLAS output cap')
        return self.xp.empty(shape,dtype=dtype)
    def _check(self,a):
        if not bool(self.xp.all(self.xp.isfinite(a))):raise ArithmeticError('nonfinite result')
        return a
    def _fn(self,a,name):return getattr(self.lib,'cbi_'+('z' if a.dtype.kind=='c' else 'd')+name)
    @staticmethod
    def _ptr(a):return ct.c_void_p(a.ctypes.data)
    def _op(self,a,trans):
        if a.ndim!=2:raise ValueError('matrix required')
        if trans=='N':return a
        if trans=='T':return self.xp.ascontiguousarray(a.T)
        if trans=='C':return self.xp.ascontiguousarray(a.conj().T)
        raise ValueError('transpose must be N/T/C')
    def _product(self,a,b):
        m,k=a.shape;kb,n=b.shape
        if k!=kb:raise ValueError('incompatible matrices')
        c=self._empty((m,n),a.dtype)
        if not m or not n:return c
        if self.backend=='cpu':self._fn(a,'gemm')(m,n,k,self._ptr(a),self._ptr(b),self._ptr(c))
        else:
            if (m+15)//16>65535:raise ValueError('CUDA grid y limit; split output rows')
            if (n+15)//16>2147483647:raise ValueError('CUDA grid x limit')
            fn=_cuda_module(self.device).get_function('cbi_'+('z' if a.dtype.kind=='c' else 'd')+'gemm_cuda')
            fn(((n+15)//16,(m+15)//16),(16,16),(self.np.int64(m),self.np.int64(n),self.np.int64(k),a,b,c))
        return c
    def gemm(self,A,B,*,alpha=1,beta=0,C=None,trans_a='N',trans_b='N'):
        """Return alpha*op(A)*op(B)+beta*C. C is never overwritten."""
        with self._context():
            xp=self.xp;args=self._arrays(A,B,alpha,beta,*(() if C is None else (C,)))
            a,b,al,be=args[:4];a=self._op(a,trans_a);b=self._op(b,trans_b)
            if al.size!=1 or be.size!=1:raise ValueError('scalar coefficients required')
            al=al.item();be=be.item()
            if a.shape[1]!=b.shape[0]:raise ValueError('incompatible matrices')
            shape=(a.shape[0],b.shape[1]);c0=args[4] if C is not None else None
            if c0 is not None and c0.shape!=shape:raise ValueError('C shape mismatch')
            if c0 is None and be!=0:raise ValueError('nonzero beta requires C')
            if al==0:
                c=self._empty(shape,a.dtype);c.fill(0)
            else:
                c=self._product(a,b);c*=al
            if be!=0:c+=be*c0
            return self._check(c)
    def gemv(self,A,x,*,alpha=1,beta=0,y=None,trans='N'):
        with self._context():
            a,v,al,be,*rest=self._arrays(A,x,alpha,beta,*(() if y is None else (y,)))
            a=self._op(a,trans)
            if v.ndim!=1 or a.shape[1]!=v.size or al.size!=1 or be.size!=1:raise ValueError('incompatible GEMV arguments')
            al=al.item();be=be.item();old=rest[0] if rest else None
            if old is not None and old.shape!=(a.shape[0],):raise ValueError('y shape mismatch')
            if old is None and be!=0:raise ValueError('nonzero beta requires y')
            if al==0:out=self._empty((a.shape[0],),a.dtype);out.fill(0)
            elif self.backend=='cpu':
                out=self._empty((a.shape[0],),a.dtype);self._fn(a,'gemv')(*a.shape,self._ptr(a),self._ptr(v),self._ptr(out));out*=al
            else:out=self._product(a,v.reshape(-1,1)).reshape(-1);out*=al
            if be!=0:out+=be*old
            return self._check(out)
    def axpy(self,alpha,x,y):
        with self._context():
            a,u,v=self._arrays(alpha,x,y)
            if a.size!=1 or u.ndim!=1 or u.shape!=v.shape:raise ValueError('incompatible AXPY arguments')
            z=self._empty(u.shape,u.dtype)
            if self.backend=='cpu':self._fn(u,'axpy')(u.size,self._ptr(a),self._ptr(u),self._ptr(v),self._ptr(z))
            else:z[:]=a.item()*u+v
            return self._check(z)
    def dot(self,x,y,*,conjugate=True):
        with self._context():
            u,v=self._arrays(x,y)
            if u.ndim!=1 or u.shape!=v.shape:raise ValueError('incompatible DOT arguments')
            if self.backend=='cpu':
                out=self._empty((1,),u.dtype);self._fn(u,'dot')(u.size,self._ptr(u),self._ptr(v),self._ptr(out),int(bool(conjugate)))
                return self._check(out).item()
            return self._check(self.xp.sum((u.conj() if conjugate else u)*v)).item()
    def nrm2(self,x):
        with self._context():
            xp=self.xp;u,=self._arrays(x)
            if u.ndim!=1:raise ValueError('vector required')
            if not u.size:return 0.0
            if self.backend=='cpu':r=self._fn(u,'nrm2')(u.size,self._ptr(u))
            else:
                # Scale components, not complex modulus, to avoid premature overflow.
                scale=max(float(xp.max(xp.abs(u.real))),float(xp.max(xp.abs(u.imag))))
                r=0.0 if scale==0 else scale*float(xp.sqrt(xp.sum((u.real/scale)**2+(u.imag/scale)**2)))
            import math
            if not math.isfinite(r):raise ArithmeticError('nonfinite norm')
            return r


@dataclass(frozen=True)
class NativeBLASProofDEVResult:
    enclosure: Matrix
    max_abs_error: object
    status: str='DEV_NATIVE_BLAS_PROOF_PENDING'
    certified: bool=False


def verify_native_gemm_dev(A: Matrix,B: Matrix,candidate,*,alpha=1,beta=0,C=None):
    """Independent existing interval GEMM, enclose maximum componentwise error.
    Inputs and candidate are interpreted as exact or outward-enclosed values on A.bits.
    Not a runtime certificate for the new native kernels; never sets certified=True.
    """
    from .core import Interval
    from .complex import ComplexBall
    from fractions import Fraction
    if not isinstance(A,Matrix) or not isinstance(B,Matrix):raise TypeError('interval matrices required')
    def scalar(v):
        if A.is_complex:
            if isinstance(v,ComplexBall):return v
            if isinstance(v,complex):return ComplexBall.point(v.real,v.imag,A.bits)
            return ComplexBall.point(v,0,A.bits)
        return v if isinstance(v,Interval) else Interval.point(v,A.bits)
    alpha=scalar(alpha);beta=scalar(beta)
    if alpha.bits!=A.bits or beta.bits!=A.bits:raise ValueError('scalar precision mismatch')
    product=A@B
    if C is not None:
        if not isinstance(C,Matrix) or C.shape!=product.shape or C.bits!=A.bits or C.is_complex!=A.is_complex:raise ValueError('C mismatch')
    else:
        parts=(beta.real,beta.imag) if A.is_complex else (beta,)
        if any(t.lo or t.hi for t in parts):raise ValueError('nonzero beta requires C')
    rows=[[product[i,j]*alpha+(C[i,j]*beta if C is not None else scalar(0)) for j in range(product.ncols)] for i in range(product.nrows)]
    enclosure=Matrix(rows,bits=A.bits,complex_=A.is_complex)
    vals=list(map(list,candidate))
    if len(vals)!=enclosure.nrows or any(len(r)!=enclosure.ncols for r in vals):raise ValueError('candidate shape mismatch')
    err=Fraction(0)
    for i,row in enumerate(vals):
        for j,v in enumerate(row):
            if hasattr(v,'item'):v=v.item()
            e=enclosure[i,j]-scalar(v)
            parts=(e.real,e.imag) if A.is_complex else (e,)
            err=max(err,*(max(abs(t.lower),abs(t.upper)) for t in parts))
    return NativeBLASProofDEVResult(enclosure,err)
