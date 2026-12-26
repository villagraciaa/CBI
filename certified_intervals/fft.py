"""Rigorous radix-2 FFT over ComplexBall values."""
from __future__ import annotations
from functools import lru_cache
from .complex import ComplexBall
from .core import pi_interval, Interval


def _coerce(values,bits):
    out=[]
    for v in values:
        if isinstance(v,ComplexBall):
            if v.bits!=bits: v=v.rescale(bits)
            out.append(v)
        elif isinstance(v,complex): out.append(ComplexBall.point(v.real,v.imag,bits))
        else: out.append(ComplexBall.point(v,0,bits))
    return out


@lru_cache(maxsize=128)
def _stage_twiddles(length,bits):
    """Certified twiddle powers for one radix-2 stage.

    The historical kernel rebuilt the same powers independently for every block.
    Precomputing once per stage preserves identical recurrence arithmetic while
    reducing twiddle multiplications from O(n log n) to O(n) per new transform
    size, and cached transforms reuse them at zero certification cost.
    """
    p=pi_interval(bits); angle=-(2*p/length)
    wlen=ComplexBall(angle.cos(),angle.sin())
    half=length//2; w=ComplexBall.point(1,0,bits); out=[]
    for _ in range(half):
        out.append(w); w=w*wlen
    return tuple(out)


def fft(values, *, bits=None):
    """Certified O(n log n) radix-2 FFT; n must be a power of two."""
    vals=list(values)
    n=len(vals)
    if n==0 or n&(n-1): raise ValueError('FFT length must be a positive power of two')
    if bits is None:
        bits=next((v.bits for v in vals if isinstance(v,ComplexBall)),128)
    a=_coerce(vals,bits)
    # bit-reversal permutation
    j=0
    for i in range(1,n):
        bit=n>>1
        while j&bit: j^=bit; bit>>=1
        j^=bit
        if i<j: a[i],a[j]=a[j],a[i]
    length=2
    while length<=n:
        tw=_stage_twiddles(length,bits); half=length//2
        for i in range(0,n,length):
            for k,w in enumerate(tw):
                u=a[i+k]; v=a[i+k+half]*w
                a[i+k]=u+v; a[i+k+half]=u-v
        length*=2
    return a


def ifft(values, *, bits=None):
    vals=list(values)
    if bits is None: bits=next((v.bits for v in vals if isinstance(v,ComplexBall)),128)
    conj=[(v.conjugate() if isinstance(v,ComplexBall) else ComplexBall.point(v.real,-v.imag,bits) if isinstance(v,complex) else ComplexBall.point(v,0,bits)) for v in vals]
    out=fft(conj,bits=bits)
    return [z.conjugate()/len(out) for z in out]

__all__=['fft','ifft']
