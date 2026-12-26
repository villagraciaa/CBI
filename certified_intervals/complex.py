"""Certified rectangular complex ball arithmetic built from real intervals.

The representation follows the inclusion semantics of Arb/acb: a complex box is
X + iY with independently certified real intervals X and Y.  Operations return
rectangular supersets of the pointwise image.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .core import (Interval, Ball, _atan_bounds, _pi_bounds, _floor_scaled, _ceil_scaled,
                   _new_interval, _mul_bounds_raw, _square_bounds_raw)


def _same_bits(a: Interval, b: Interval) -> int:
    if a.bits != b.bits:
        raise ValueError('precision mismatch; use rescale(bits) explicitly')
    return a.bits


def _half(x: Interval) -> Interval:
    return x / 2


def _nonnegative_hull(x: Interval) -> Interval:
    """Intersect a mathematically nonnegative enclosure with [0,+inf)."""
    if x.hi < 0:
        raise ArithmeticError('internal nonnegative quantity has negative enclosure')
    return _new_interval(max(0, x.lo), x.hi, x.bits)


def _atan2_point_bounds(y: Fraction, x: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    """Certified principal atan2(y,x) bounds for a nonzero rational point."""
    if x == 0 and y == 0:
        raise ValueError('argument is undefined at zero')
    plo, phi = _pi_bounds(bits + 28)
    if x > 0:
        return _atan_bounds(y / x, bits + 16)
    if x < 0:
        alo, ahi = _atan_bounds(y / x, bits + 16)
        if y >= 0:
            return alo + plo, ahi + phi
        return alo - phi, ahi - plo
    # x == 0
    if y > 0:
        return plo / 2, phi / 2
    return -phi / 2, -plo / 2


def argument_interval(real: Interval, imag: Interval) -> Interval:
    """Certified enclosure of the principal argument of a complex rectangle.

    If the rectangle crosses the negative-real branch cut, the principal image
    wraps near -pi and +pi.  A single real interval cannot represent that union,
    so this routine deliberately returns [-pi, pi].
    """
    bits = _same_bits(real, imag)
    if real.lo <= 0 <= real.hi and imag.lo <= 0 <= imag.hi:
        raise ValueError('complex rectangle contains zero; argument is undefined')

    # Crossing the negative real branch cut creates a wrapped argument image.
    if real.hi < 0 and imag.lo <= 0 <= imag.hi:
        plo, phi = _pi_bounds(bits + 24)
        s = 1 << bits
        return Interval(_floor_scaled(-phi, s), _ceil_scaled(phi, s), bits)

    xs = [real.lower, real.upper]
    ys = [imag.lower, imag.upper]
    candidates: list[tuple[Fraction, Fraction]] = []
    for x in xs:
        for y in ys:
            if x == 0 and y == 0:
                continue
            candidates.append(_atan2_point_bounds(y, x, bits + 20))

    # Axis crossings can be extrema when the box crosses x=0 in one half-plane.
    if real.lo <= 0 <= real.hi:
        if imag.lo > 0:
            candidates.append(_atan2_point_bounds(Fraction(1), Fraction(0), bits + 20))
        elif imag.hi < 0:
            candidates.append(_atan2_point_bounds(Fraction(-1), Fraction(0), bits + 20))
    if imag.lo <= 0 <= imag.hi and real.lo > 0:
        candidates.append((Fraction(0), Fraction(0)))

    lo = min(v[0] for v in candidates)
    hi = max(v[1] for v in candidates)
    s = 1 << bits
    return Interval(_floor_scaled(lo, s), _ceil_scaled(hi, s), bits)


def _new_complex(real: Interval, imag: Interval):
    """Construct an internal ComplexBall from same-precision Interval parts.

    Public construction still validates representation and precision. Arithmetic
    kernels call this only after operating on components known to share bits.
    """
    obj = object.__new__(ComplexBall)
    object.__setattr__(obj, 'real', real)
    object.__setattr__(obj, 'imag', imag)
    return obj


@dataclass(frozen=True, slots=True)
class ComplexBall:
    """Rectangular complex enclosure ``real + i*imag``.

    This is an Arb/acb-style *semantic* complex ball.  Internally each component
    is an inf-sup fixed-point Interval rather than Arb's optimized midpoint/mag
    representation.
    """
    real: Interval
    imag: Interval

    def __post_init__(self):
        if not isinstance(self.real, Interval) or not isinstance(self.imag, Interval):
            raise TypeError('real and imag must be Interval instances')
        _same_bits(self.real, self.imag)

    @classmethod
    def point(cls, real=0, imag=0, bits=128):
        return cls(Interval.point(real, bits), Interval.point(imag, bits))

    @classmethod
    def bounds(cls, real_lower, real_upper, imag_lower, imag_upper, bits=128):
        return cls(
            Interval.bounds(real_lower, real_upper, bits),
            Interval.bounds(imag_lower, imag_upper, bits),
        )

    @property
    def bits(self):
        return self.real.bits

    @property
    def real_ball(self):
        return Ball(self.real)

    @property
    def imag_ball(self):
        return Ball(self.imag)

    def rescale(self, bits):
        return _new_complex(self.real.rescale(bits), self.imag.rescale(bits))

    def contains(self, value, imag=None):
        if imag is not None:
            return self.real.contains(value) and self.imag.contains(imag)
        if isinstance(value, complex):
            return self.real.contains(value.real) and self.imag.contains(value.imag)
        if isinstance(value, tuple) and len(value) == 2:
            return self.real.contains(value[0]) and self.imag.contains(value[1])
        return self.real.contains(value) and self.imag.contains(0)

    def contains_zero(self):
        return self.real.lo <= 0 <= self.real.hi and self.imag.lo <= 0 <= self.imag.hi

    def _other(self, other):
        if isinstance(other, ComplexBall):
            if other.bits != self.bits:
                raise ValueError('precision mismatch; use rescale(bits) explicitly')
            return other
        if isinstance(other, complex):
            return ComplexBall.point(other.real, other.imag, self.bits)
        return ComplexBall.point(other, 0, self.bits)

    def __neg__(self):
        b=self.bits
        return _new_complex(_new_interval(-self.real.hi,-self.real.lo,b),_new_interval(-self.imag.hi,-self.imag.lo,b))

    def conjugate(self):
        b=self.bits
        return _new_complex(self.real,_new_interval(-self.imag.hi,-self.imag.lo,b))

    def __add__(self, other):
        z=self._other(other); bits=self.bits
        return _new_complex(
            _new_interval(self.real.lo+z.real.lo,self.real.hi+z.real.hi,bits),
            _new_interval(self.imag.lo+z.imag.lo,self.imag.hi+z.imag.hi,bits),
        )

    __radd__ = __add__

    def __sub__(self, other):
        z=self._other(other); bits=self.bits
        return _new_complex(
            _new_interval(self.real.lo-z.real.hi,self.real.hi-z.real.lo,bits),
            _new_interval(self.imag.lo-z.imag.hi,self.imag.hi-z.imag.lo,bits),
        )

    def __rsub__(self, other):
        return self._other(other) - self

    def __mul__(self, other):
        z = self._other(other)
        ar,ai,br,bi=self.real,self.imag,z.real,z.imag
        bits=self.bits
        r1l,r1h=_mul_bounds_raw(ar.lo,ar.hi,br.lo,br.hi,bits)
        r2l,r2h=_mul_bounds_raw(ai.lo,ai.hi,bi.lo,bi.hi,bits)
        i1l,i1h=_mul_bounds_raw(ar.lo,ar.hi,bi.lo,bi.hi,bits)
        i2l,i2h=_mul_bounds_raw(ai.lo,ai.hi,br.lo,br.hi,bits)
        return _new_complex(
            _new_interval(r1l-r2h,r1h-r2l,bits),
            _new_interval(i1l+i2l,i1h+i2h,bits),
        )

    __rmul__ = __mul__

    def abs_square(self):
        bits=self.bits
        rl,rh=_square_bounds_raw(self.real.lo,self.real.hi,bits)
        il,ih=_square_bounds_raw(self.imag.lo,self.imag.hi,bits)
        return _new_interval(rl+il,rh+ih,bits)

    def abs(self):
        return self.abs_square().sqrt()

    def reciprocal(self):
        if self.contains_zero():
            raise ZeroDivisionError('complex rectangle contains zero')
        d = self.abs_square()
        return _new_complex(self.real / d, -self.imag / d)

    def __truediv__(self, other):
        return self * self._other(other).reciprocal()

    def __rtruediv__(self, other):
        return self._other(other) / self

    def __pow__(self, exponent):
        if isinstance(exponent, bool) or not isinstance(exponent, int):
            # General complex powers use principal logarithm.
            return (self.log() * self._other(exponent)).exp()
        n = exponent
        if n == 0:
            return ComplexBall.point(1, 0, self.bits)
        if n < 0:
            return (self ** (-n)).reciprocal()
        result = ComplexBall.point(1, 0, self.bits)
        base = self
        while n:
            if n & 1:
                result = result * base
            n >>= 1
            if n:
                base = base * base
        return result

    def exp(self):
        ex = self.real.exp()
        return _new_complex(ex * self.imag.cos(), ex * self.imag.sin())

    def sin(self):
        return ComplexBall(
            self.real.sin() * self.imag.cosh(),
            self.real.cos() * self.imag.sinh(),
        )

    def cos(self):
        return ComplexBall(
            self.real.cos() * self.imag.cosh(),
            -(self.real.sin() * self.imag.sinh()),
        )

    def tan(self):
        return self.sin() / self.cos()

    def sinh(self):
        return ComplexBall(
            self.real.sinh() * self.imag.cos(),
            self.real.cosh() * self.imag.sin(),
        )

    def cosh(self):
        return ComplexBall(
            self.real.cosh() * self.imag.cos(),
            self.real.sinh() * self.imag.sin(),
        )

    def tanh(self):
        return self.sinh() / self.cosh()

    def sqrt(self):
        """Principal square-root enclosure using the algebraic modulus formula."""
        r = self.abs()
        u2 = _nonnegative_hull(_half(r + self.real))
        v2 = _nonnegative_hull(_half(r - self.real))
        u = u2.sqrt()
        vm = v2.sqrt()
        if self.imag.lo >= 0:
            v = vm
        elif self.imag.hi <= 0:
            v = -vm
        else:
            # The principal square root jumps in sign across the negative-real
            # cut.  A single rectangle must contain both limiting branches.
            v = Interval(-vm.hi, vm.hi, self.bits)
        return _new_complex(u, v)

    def arg(self):
        return argument_interval(self.real, self.imag)

    def log(self):
        if self.contains_zero():
            raise ValueError('principal log is undefined on a rectangle containing zero')
        real = self.abs_square().log() / 2
        return _new_complex(real, self.arg())

    def asin(self):
        """Principal complex arcsine enclosure."""
        i = ComplexBall.point(0, 1, self.bits)
        one = ComplexBall.point(1, 0, self.bits)
        return -i * (i*self + (one - self*self).sqrt()).log()

    def acos(self):
        """Principal complex arccosine enclosure."""
        p = _pi_bounds(self.bits + 24)
        half_pi = ComplexBall(Interval.bounds(p[0]/2, p[1]/2, self.bits), Interval.point(0, self.bits))
        return half_pi - self.asin()

    def atan(self):
        """Principal complex arctangent enclosure."""
        i = ComplexBall.point(0, 1, self.bits)
        one = ComplexBall.point(1, 0, self.bits)
        return (i/2) * ((one - i*self).log() - (one + i*self).log())

    def asinh(self):
        one = ComplexBall.point(1, 0, self.bits)
        return (self + (self*self + one).sqrt()).log()

    def acosh(self):
        one = ComplexBall.point(1, 0, self.bits)
        return (self + (self-one).sqrt()*(self+one).sqrt()).log()

    def atanh(self):
        one = ComplexBall.point(1, 0, self.bits)
        return ((one+self).log() - (one-self).log())/2

    def intersect(self, other):
        z = self._other(other)
        r = self.real.intersect(z.real)
        i = self.imag.intersect(z.imag)
        if r is None or i is None:
            return None
        return _new_complex(r, i)

    def __repr__(self):
        return f'ComplexBall({self.real!r}, {self.imag!r})'
