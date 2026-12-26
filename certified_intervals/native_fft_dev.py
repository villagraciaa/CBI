"""Reuse-first native FFT candidates and inherited interval verification; no auto dispatch."""
from __future__ import annotations
import ctypes as ct
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from importlib import resources
from pathlib import Path
from math import prod
from threading import RLock
import os, subprocess, sys, tempfile, operator
from .complex import ComplexBall
from .core import Interval
from .fft import fft, ifft
from .transforms import dft, idft


def build_native_fft_dev(output, *, compiler='c++'):
    if os.name != 'posix': raise RuntimeError('POSIX native build only')
    dest=Path(output).expanduser().resolve();dest.parent.mkdir(parents=True,exist_ok=True)
    src=resources.files('certified_intervals').joinpath('native','fft_dev.cpp')
    with resources.as_file(src) as path, tempfile.TemporaryDirectory(dir=dest.parent) as work:
        target=Path(work)/dest.name
        subprocess.run([compiler,'-std=c++17','-O3','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared',str(path),'-o',str(target)],check=True)
        os.replace(target,dest)
    return dest


@lru_cache(maxsize=8)
def _load(path):
    lib=ct.CDLL(path);p=ct.c_void_p;i=ct.c_int64
    lib.cbi_fft_dev_abi.argtypes=[];lib.cbi_fft_dev_abi.restype=ct.c_int
    if lib.cbi_fft_dev_abi()!=1:raise RuntimeError('native FFT ABI mismatch')
    lib.cbi_fft_plan.argtypes=[i];lib.cbi_fft_plan.restype=p
    lib.cbi_fft_destroy.argtypes=[p];lib.cbi_fft_destroy.restype=None
    lib.cbi_fft_execute.argtypes=[p,i,p,p,ct.c_int];lib.cbi_fft_execute.restype=ct.c_int
    return lib


def _length(n):
    n=operator.index(n)
    if not 1<=n<=2**30:raise ValueError('FFT length outside 1..2**30')
    return n


def _sizes(n):
    blue=bool(n&(n-1));m=1<<(2*n-2).bit_length() if blue else n
    return 16*(m//2+(n+m if blue else 0)),16*m


class NativeFFTPlanDEV:
    """Reusable complex plans for selected axes; real transforms use the last axis.

    FFTW-style unnormalized forward/backward via norm='none'; NumPy normalization
    via backward/forward/ortho. Out-of-place, promoted complex128, host arrays.
    Cap estimates plan tables, one native workspace and four full complex-array equivalents;
    not process RSS, and excludes caller input, Python/allocator overhead.
    """
    certified=False
    status='DEV_NATIVE_FFT_PENDING'
    def __init__(self,shape,*,library,axes=None,norm='backward',max_payload_bytes=256*1024**2):
        import numpy as np
        self.np=np;self.shape=tuple(_length(n) for n in shape)
        if not self.shape:raise ValueError('nonempty shape required')
        ndim=len(self.shape)
        raw=tuple(range(ndim)) if axes is None else tuple(operator.index(a) for a in axes)
        if not raw or any(a < -ndim or a>=ndim for a in raw):raise ValueError('invalid transform axes')
        self.axes=tuple(a%ndim for a in raw)
        if len(set(self.axes))!=len(self.axes):raise ValueError('duplicate axes')
        if norm not in ('none','backward','forward','ortho'):raise ValueError('invalid norm')
        self.norm=norm;self.cap=operator.index(max_payload_bytes);self._lock=RLock();self._plans={};self._closed=False
        lengths=set(self.shape[a] for a in self.axes)
        self.payload_bytes=sum(_sizes(n)[0] for n in lengths)+max(_sizes(n)[1] for n in lengths)+64*prod(self.shape)
        if self.payload_bytes>self.cap:raise MemoryError('FFT payload cap')
        self.lib=_load(str(Path(library).expanduser().resolve()))
        try:
            for n in sorted(lengths):
                p=self.lib.cbi_fft_plan(n)
                if not p:raise MemoryError('native FFT plan allocation failed')
                self._plans[n]=p
        except BaseException:
            self.close();raise
    def close(self):
        with self._lock:
            if not self._closed:
                for p in self._plans.values():self.lib.cbi_fft_destroy(p)
                self._plans.clear();self._closed=True
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def __del__(self):
        if hasattr(self,'lib'):
            try:self.close()
            except Exception:pass
    def _scale(self,a,inverse):
        size=prod(self.shape[i] for i in self.axes)
        if self.norm=='ortho':a/=size**0.5
        elif (self.norm=='backward' and inverse) or (self.norm=='forward' and not inverse):a/=size
        return a
    def execute(self,values,*,inverse=False):
        np=self.np
        with self._lock:
            if self._closed:raise RuntimeError('FFT plan closed')
            a=np.asarray(values)
            if a.shape!=self.shape or a.dtype.kind not in 'biufc':raise ValueError('numeric array of planned shape required')
            if not np.all(np.isfinite(a)):raise ValueError('nonfinite FFT input')
            for axis in self.axes:
                n=self.shape[axis];src=np.ascontiguousarray(np.moveaxis(a,axis,-1),dtype=np.complex128)
                # Drop previous owned array before allocating the next output.
                a=None
                out=np.empty_like(src)
                rc=self.lib.cbi_fft_execute(self._plans[n],src.size//n,ct.c_void_p(src.ctypes.data),ct.c_void_p(out.ctypes.data),int(bool(inverse)))
                if rc:raise ArithmeticError('native FFT execution failed: '+str(rc))
                del src
                a=np.moveaxis(out,-1,axis);del out
                if not np.all(np.isfinite(a)):raise ArithmeticError('nonfinite FFT output')
            return self._scale(a,inverse)
    def rfft(self,values):
        np=self.np;a=np.asarray(values)
        if self.axes!=(len(self.shape)-1,) or a.dtype.kind not in 'biuf':raise ValueError('real last-axis transform only')
        out=self.execute(a)[...,:self.shape[-1]//2+1].copy()
        out[...,0]=out[...,0].real
        if self.shape[-1]%2==0:out[...,-1]=out[...,-1].real
        return out
    def irfft(self,values):
        np=self.np;a=np.asarray(values);n=self.shape[-1]
        if self.axes!=(len(self.shape)-1,) or a.shape!=self.shape[:-1]+(n//2+1,) or a.dtype.kind not in 'biufc':raise ValueError('last-axis half spectrum of planned shape required')
        if not np.all(np.isfinite(a)):raise ValueError('nonfinite spectrum')
        if np.any(a[...,0].imag!=0) or (n%2==0 and np.any(a[...,-1].imag!=0)):raise ValueError('DC and even Nyquist must be real')
        full=np.empty(self.shape,dtype=np.complex128);full[...,:n//2+1]=a
        full[...,n//2+1:]=np.conj(a[...,1:(n+1)//2][...,::-1])
        return self.execute(full,inverse=True).real.copy()


@dataclass(frozen=True)
class NativeFFTProofDEVResult:
    enclosure: tuple
    max_component_error: Fraction
    bits: int
    status: str='DEV_NATIVE_FFT_PROOF_PENDING'
    verification_certified: bool=False


def verify_native_fft_dev(values,candidate,*,bits=128,inverse=False,norm='backward',max_work=1000000):
    """Independent 1D enclosure via frozen FFT/DFT. Norm='ortho' not supported."""
    import math
    xs=tuple(values);ys=tuple(candidate);n=len(xs)
    if not n or len(ys)!=n:raise ValueError('equal nonempty vectors required')
    if norm not in ('none','backward','forward'):raise ValueError('proof norm unsupported')
    power=not (n&(n-1));work=n*max(1,n.bit_length()-1) if power else n*n
    if work>max_work:raise MemoryError('interval transform work cap')
    bits=operator.index(bits)
    if bits<=0:raise ValueError('positive bits required')
    def box(v):
        if isinstance(v,ComplexBall):return v.rescale(bits)
        if isinstance(v,Interval):return ComplexBall(v.rescale(bits),Interval.point(0,bits))
        # Only exact rational and binary64-compatible scalar values; do not silently
        # round Decimal or extended precision to binary64 inside a proof.
        if type(v).__module__.startswith("numpy") and hasattr(v,"item"):
            v=v.item()
        if isinstance(v,(int,Fraction)):return ComplexBall.point(v,0,bits)
        if type(v) not in (float,complex):raise TypeError("expected rational, binary64, or interval scalar")
        z=complex(v)
        if not math.isfinite(z.real) or not math.isfinite(z.imag):raise ValueError('nonfinite transform input')
        return ComplexBall.point(Fraction.from_float(z.real),Fraction.from_float(z.imag),bits)
    src=[box(v) for v in xs]
    out=(ifft(src,bits=bits) if inverse else fft(src,bits=bits)) if power else (idft(src,bits=bits) if inverse else dft(src,bits=bits))
    if inverse and norm!='backward':out=[v*n for v in out]
    if not inverse and norm=='forward':out=[v/n for v in out]
    error=0
    for a,b in zip(out,ys):
        z=a-box(b);error=max(error,abs(z.real.lo),abs(z.real.hi),abs(z.imag.lo),abs(z.imag.hi))
    return NativeFFTProofDEVResult(tuple(out),Fraction(error,1<<bits),bits)
