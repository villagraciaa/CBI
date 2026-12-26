"""Certified discrete Fourier transforms over rectangular complex balls."""
from __future__ import annotations

from fractions import Fraction

from .core import pi_interval
from .complex import ComplexBall


def _coerce_values(values, bits):
    out = []
    for x in values:
        if isinstance(x, ComplexBall):
            if x.bits != bits:
                raise ValueError('DFT precision mismatch')
            out.append(x)
        elif isinstance(x, complex):
            out.append(ComplexBall.point(x.real, x.imag, bits))
        else:
            out.append(ComplexBall.point(x, 0, bits))
    return out


def dft(values, bits=None, inverse=False):
    """Rigorous O(n^2) DFT.

    The transform convention is exp(-2*pi*i*j*k/n) for the forward transform
    and exp(+2*pi*i*j*k/n)/n for the inverse transform.
    """
    vals = list(values)
    if not vals:
        return []
    if bits is None:
        bits = next((x.bits for x in vals if isinstance(x, ComplexBall)), 128)
    vals = _coerce_values(vals, bits)
    n = len(vals)
    pi = pi_interval(bits)
    sign = 1 if inverse else -1
    out = []
    zero = ComplexBall.point(0, 0, bits)
    for k in range(n):
        total = zero
        for j, x in enumerate(vals):
            angle = pi * Fraction(2*j*k*sign, n)
            w = ComplexBall(angle.cos(), angle.sin())
            total = total + x*w
        if inverse:
            total = total / n
        out.append(total)
    return out


def idft(values, bits=None):
    return dft(values, bits=bits, inverse=True)


def cyclic_convolution(a, b, bits=None):
    """Certified cyclic convolution using direct O(n^2) arithmetic."""
    a, b = list(a), list(b)
    if len(a) != len(b) or not a:
        raise ValueError('cyclic convolution requires equal nonzero lengths')
    if bits is None:
        bits = next((x.bits for x in a+b if isinstance(x, ComplexBall)), 128)
    aa, bb = _coerce_values(a, bits), _coerce_values(b, bits)
    n = len(aa)
    out = []
    zero = ComplexBall.point(0, 0, bits)
    for k in range(n):
        s = zero
        for j in range(n):
            s = s + aa[j]*bb[(k-j) % n]
        out.append(s)
    return out
