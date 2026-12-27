"""Reuse-first native FFT candidates and inherited interval verification; no auto dispatch."""
from __future__ import annotations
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
    """Retired compatibility entry point; CPU execution needs no library."""
    raise NotImplementedError("CBI C++ builder retired; construct the Python backend without a library")




def _length(n):
    n=operator.index(n)
    if not 1<=n<=2**30:raise ValueError('FFT length outside 1..2**30')
    return n


def _sizes(n):
    blue=bool(n&(n-1));m=1<<(2*n-2).bit_length() if blue else n
    return 32*m+16*n,128*m


class NativeFFTPlanDEV:
    """Reusable complex plans for selected axes; real transforms use the last axis.

    FFTW-style unnormalized forward/backward via norm='none'; NumPy normalization
    via backward/forward/ortho. Out-of-place, promoted complex128, host arrays.
    Cap estimates plan tables, one native workspace and four full complex-array equivalents;
    not process RSS, and excludes caller input, Python/allocator overhead.
    """
    certified=False
    status='DEV_NATIVE_FFT_PENDING'
    def __init__(self,shape,*,library=None,axes=None,norm='backward',max_payload_bytes=256*1024**2):
        import numpy as np
        from .python_fft import shared_plan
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
        try:
            for n in sorted(lengths):self._plans[n]=shared_plan(n)
        except BaseException:
            self.close();raise
    def close(self):
        with self._lock:
            if not self._closed:
                self._plans.clear();self._closed=True
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def __del__(self):
        if hasattr(self,'_lock'):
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
                out=self._plans[n].execute(src,inverse=bool(inverse))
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
