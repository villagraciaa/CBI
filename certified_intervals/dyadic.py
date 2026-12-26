"""Normalized dyadic arithmetic with certified outward rounding.

This module is an independent backend for certified-binary-intervals.  The
legacy :class:`certified_intervals.core.Interval` backend stores endpoints on
one absolute fixed-point grid ``integer / 2**bits``.  Here, every finite
endpoint is stored as a normalized dyadic number

    mantissa * 2**exponent

and ``bits`` denotes a target number of significant binary digits for rounded
operations.  The exponent itself is an unbounded Python integer.  Consequently
large and tiny magnitudes do not force endpoint mantissas to grow merely to
encode scale.

The backend is intentionally finite-only.  Division by an interval containing
zero raises ``ZeroDivisionError``.  The existing ``ExtendedInterval`` type
remains the package mechanism for disconnected or infinite results.

All basic arithmetic rounds outward.  The implementation uses exact integer
arithmetic for dyadic operations and exact integer ratios for non-dyadic
quotients.  No Python binary float is used internally unless a caller provides
one as input, in which case ``Fraction(float)`` captures that binary float
exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isqrt
from numbers import Integral
from typing import Literal

from .core import _bits, _fraction, _ceildiv, _iroot_floor, log2_interval, pi_interval

RoundMode = Literal["down", "up"]


def _trailing_zeros(n: int) -> int:
    n = abs(n)
    if n == 0:
        return 0
    return (n & -n).bit_length() - 1


@dataclass(frozen=True, slots=True)
class Dyadic:
    """Exact finite dyadic number ``mantissa * 2**exponent``.

    Nonzero values are normalized so that the stored mantissa is odd.  The
    representation itself is exact and has no precision parameter.
    """

    mantissa: int
    exponent: int = 0

    def __post_init__(self):
        if isinstance(self.mantissa, bool) or not isinstance(self.mantissa, Integral):
            raise TypeError("mantissa must be an integer")
        if isinstance(self.exponent, bool) or not isinstance(self.exponent, Integral):
            raise TypeError("exponent must be an integer")
        m = int(self.mantissa)
        e = int(self.exponent)
        if m == 0:
            object.__setattr__(self, "mantissa", 0)
            object.__setattr__(self, "exponent", 0)
            return
        z = _trailing_zeros(m)
        if z:
            m >>= z
            e += z
        object.__setattr__(self, "mantissa", m)
        object.__setattr__(self, "exponent", e)

    @property
    def sign(self) -> int:
        return (self.mantissa > 0) - (self.mantissa < 0)

    @property
    def bit_length(self) -> int:
        return abs(self.mantissa).bit_length()

    @property
    def floor_log2_abs(self) -> int:
        if self.mantissa == 0:
            raise ValueError("log2 magnitude is undefined for zero")
        return self.bit_length - 1 + self.exponent

    def to_fraction(self) -> Fraction:
        if self.exponent >= 0:
            return Fraction(self.mantissa << self.exponent, 1)
        return Fraction(self.mantissa, 1 << (-self.exponent))

    def __neg__(self) -> "Dyadic":
        return Dyadic(-self.mantissa, self.exponent)

    def __abs__(self) -> "Dyadic":
        return Dyadic(abs(self.mantissa), self.exponent)

    def __bool__(self) -> bool:
        return self.mantissa != 0

    def __repr__(self) -> str:
        return f"Dyadic({self.mantissa}, {self.exponent})"


def _compare_positive(a: Dyadic, b: Dyadic) -> int:
    """Compare two strictly positive dyadics without huge exponent alignment."""
    ha = a.floor_log2_abs
    hb = b.floor_log2_abs
    if ha != hb:
        return 1 if ha > hb else -1
    # Equal leading exponent implies the exponent difference is bounded by the
    # mantissa bit-length difference, so this alignment is small.
    if a.exponent >= b.exponent:
        left = a.mantissa << (a.exponent - b.exponent)
        right = b.mantissa
    else:
        left = a.mantissa
        right = b.mantissa << (b.exponent - a.exponent)
    return (left > right) - (left < right)


def compare_dyadic(a: Dyadic, b: Dyadic) -> int:
    """Return -1, 0, or +1 according to the exact dyadic ordering."""
    sa, sb = a.sign, b.sign
    if sa != sb:
        return (sa > sb) - (sa < sb)
    if sa == 0:
        return 0
    if sa > 0:
        return _compare_positive(a, b)
    return -_compare_positive(-a, -b)


def _min_dyadic(values) -> Dyadic:
    it = iter(values)
    out = next(it)
    for value in it:
        if compare_dyadic(value, out) < 0:
            out = value
    return out


def _max_dyadic(values) -> Dyadic:
    it = iter(values)
    out = next(it)
    for value in it:
        if compare_dyadic(value, out) > 0:
            out = value
    return out


def _floor_log2_ratio(n: int, d: int) -> int:
    """Exact floor(log2(n/d)) for positive integers n,d."""
    if n <= 0 or d <= 0:
        raise ValueError("ratio arguments must be positive")
    k = n.bit_length() - d.bit_length()
    if k >= 0:
        if n < (d << k):
            k -= 1
    else:
        if (n << (-k)) < d:
            k -= 1
    return k


def _round_dyadic(value: Dyadic, bits: int, mode: RoundMode) -> Dyadic:
    """Round an exact dyadic to at most ``bits`` significant bits."""
    bits = _bits(bits)
    if mode not in ("down", "up"):
        raise ValueError("mode must be 'down' or 'up'")
    m = value.mantissa
    if m == 0 or abs(m).bit_length() <= bits:
        return value
    shift = abs(m).bit_length() - bits
    divisor = 1 << shift
    q = m // divisor if mode == "down" else _ceildiv(m, divisor)
    return Dyadic(q, value.exponent + shift)


def _round_ratio_power(n: int, d: int, exponent: int, bits: int, mode: RoundMode) -> Dyadic:
    """Round ``(n/d) * 2**exponent`` to ``bits`` significant bits.

    The scale used for the quotient is chosen from the exact binary exponent,
    so the intermediate shift is independent of the potentially huge external
    exponent.  This is the key operation that makes reciprocal and division
    scale with precision rather than with absolute magnitude.
    """
    bits = _bits(bits)
    if mode not in ("down", "up"):
        raise ValueError("mode must be 'down' or 'up'")
    if d == 0:
        raise ZeroDivisionError
    if d < 0:
        n, d = -n, -d
    if n == 0:
        return Dyadic(0, 0)

    sign = -1 if n < 0 else 1
    an = abs(n)
    h = _floor_log2_ratio(an, d) + int(exponent)
    quantum_exp = h - bits + 1

    # x / 2**quantum_exp = (n/d) * 2**shift.  Because h already includes
    # ``exponent``, the giant external scale cancels from ``shift``.
    shift = int(exponent) - quantum_exp
    if shift >= 0:
        num = n << shift
        den = d
    else:
        num = n
        den = d << (-shift)

    q = num // den if mode == "down" else _ceildiv(num, den)
    # q can gain one leading bit after upward rounding.  Dyadic normalization
    # automatically absorbs any resulting power of two.
    out = Dyadic(q, quantum_exp)
    if sign > 0:
        return out
    return out


def _round_fraction(value: Fraction, bits: int, mode: RoundMode) -> Dyadic:
    return _round_ratio_power(value.numerator, value.denominator, 0, bits, mode)


def _coerce_exact(value) -> Dyadic | Fraction:
    if isinstance(value, Dyadic):
        return value
    return _fraction(value)


def _round_value(value, bits: int, mode: RoundMode) -> Dyadic:
    exact = _coerce_exact(value)
    if isinstance(exact, Dyadic):
        return _round_dyadic(exact, bits, mode)
    return _round_fraction(exact, bits, mode)


def _add_exact(a: Dyadic, b: Dyadic) -> Dyadic:
    """Exact dyadic addition.  Caller should ensure alignment is moderate."""
    if not a:
        return b
    if not b:
        return a
    e = min(a.exponent, b.exponent)
    ma = a.mantissa << (a.exponent - e)
    mb = b.mantissa << (b.exponent - e)
    return Dyadic(ma + mb, e)


def _add_round(a: Dyadic, b: Dyadic, bits: int, mode: RoundMode) -> Dyadic:
    """Certified rounded dyadic addition with a huge-exponent-gap fast path."""
    bits = _bits(bits)
    if not a:
        return _round_dyadic(b, bits, mode)
    if not b:
        return _round_dyadic(a, bits, mode)

    ha, hb = a.floor_log2_abs, b.floor_log2_abs
    if abs(ha - hb) <= bits + 8:
        return _round_dyadic(_add_exact(a, b), bits, mode)

    # One operand is far below one p-bit ulp of the other.  Avoid aligning by a
    # huge exponent difference.  Widen the dominant operand by one full ulp at
    # its binade.  Since max(|small|) < 2**(H-bits-7), this is conservative by
    # a wide margin and remains rigorous for either sign of the small operand.
    dominant = a if ha > hb else b
    H = max(ha, hb)
    ulp = Dyadic(1, H - bits + 1)
    bound = _add_exact(dominant, -ulp if mode == "down" else ulp)
    return _round_dyadic(bound, bits, mode)


def _mul_exact(a: Dyadic, b: Dyadic) -> Dyadic:
    return Dyadic(a.mantissa * b.mantissa, a.exponent + b.exponent)


def _mul_round(a: Dyadic, b: Dyadic, bits: int, mode: RoundMode) -> Dyadic:
    return _round_dyadic(_mul_exact(a, b), bits, mode)


def _div_round(a: Dyadic, b: Dyadic, bits: int, mode: RoundMode) -> Dyadic:
    if not b:
        raise ZeroDivisionError
    return _round_ratio_power(
        a.mantissa,
        b.mantissa,
        a.exponent - b.exponent,
        bits,
        mode,
    )


def _sqrt_round(x: Dyadic, bits: int, mode: RoundMode) -> Dyadic:
    bits = _bits(bits)
    if x.mantissa < 0:
        raise ValueError("sqrt requires a nonnegative dyadic")
    if not x:
        return x
    H = x.floor_log2_abs
    out_h = H // 2
    quantum_exp = out_h - bits + 1
    shift = x.exponent - 2 * quantum_exp
    m = x.mantissa
    if shift >= 0:
        rad = m << shift
        y = isqrt(rad)
        exact = y * y == rad
    else:
        den_shift = -shift
        floor_rad = m >> den_shift
        y = isqrt(floor_rad)
        exact = (y * y << den_shift) == m
    if mode == "up" and not exact:
        y += 1
    return Dyadic(y, quantum_exp)


def _root_round_positive(x: Dyadic, degree: int, bits: int, mode: RoundMode) -> Dyadic:
    bits = _bits(bits)
    if x.mantissa < 0:
        raise ValueError("positive root helper received a negative value")
    if not x:
        return x
    H = x.floor_log2_abs
    out_h = H // degree
    quantum_exp = out_h - bits + 1
    shift = x.exponent - degree * quantum_exp
    m = x.mantissa
    if shift >= 0:
        rad = m << shift
        y = _iroot_floor(rad, degree)
        exact = y ** degree == rad
    else:
        den_shift = -shift
        floor_rad = m >> den_shift
        y = _iroot_floor(floor_rad, degree)
        exact = ((y ** degree) << den_shift) == m
    if mode == "up" and not exact:
        y += 1
    return Dyadic(y, quantum_exp)


def _root_round(x: Dyadic, degree: int, bits: int, mode: RoundMode) -> Dyadic:
    if degree < 1:
        raise ValueError("degree must be positive")
    if x.mantissa >= 0:
        return _root_round_positive(x, degree, bits, mode)
    if degree % 2 == 0:
        raise ValueError("even root of a negative value")
    # Odd root is monotone and odd.  Directed rounding reverses under negation.
    other_mode: RoundMode = "up" if mode == "down" else "down"
    return -_root_round_positive(-x, degree, bits, other_mode)


def _fraction_compare_dyadic(x: Fraction, y: Dyadic) -> int:
    """Compare exact Fraction x with exact Dyadic y."""
    # This is used only at API boundaries and tests.  It may materialize a
    # power of two proportional to |y.exponent|, unlike core arithmetic.
    yf = y.to_fraction()
    return (x > yf) - (x < yf)


@dataclass(frozen=True, slots=True)
class DyadicInterval:
    """Closed interval with normalized dyadic endpoints and p-bit operations.

    ``bits`` is significant precision, unlike ``Interval.bits`` in the legacy
    fixed-grid backend where it is an absolute fractional-bit count.
    """

    lo: Dyadic
    hi: Dyadic
    bits: int = 128

    def __post_init__(self):
        bits = _bits(self.bits)
        if not isinstance(self.lo, Dyadic) or not isinstance(self.hi, Dyadic):
            raise TypeError("DyadicInterval endpoints must be Dyadic values")
        lo = _round_dyadic(self.lo, bits, "down")
        hi = _round_dyadic(self.hi, bits, "up")
        if compare_dyadic(lo, hi) > 0:
            raise ValueError("lower endpoint exceeds upper endpoint")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)
        object.__setattr__(self, "bits", bits)

    @classmethod
    def point(cls, value, bits: int = 128) -> "DyadicInterval":
        bits = _bits(bits)
        return cls(_round_value(value, bits, "down"), _round_value(value, bits, "up"), bits)

    @classmethod
    def bounds(cls, lower, upper, bits: int = 128) -> "DyadicInterval":
        bits = _bits(bits)
        lo = _round_value(lower, bits, "down")
        hi = _round_value(upper, bits, "up")
        if compare_dyadic(lo, hi) > 0:
            raise ValueError("lower bound exceeds upper bound")
        return cls(lo, hi, bits)

    @classmethod
    def from_fixed(cls, interval, bits: int | None = None) -> "DyadicInterval":
        from .core import Interval
        if not isinstance(interval, Interval):
            raise TypeError("from_fixed expects Interval")
        bits = interval.bits if bits is None else _bits(bits)
        return cls.bounds(interval.lower, interval.upper, bits)

    @property
    def lower(self) -> Fraction:
        return self.lo.to_fraction()

    @property
    def upper(self) -> Fraction:
        return self.hi.to_fraction()

    @property
    def width(self) -> Fraction:
        return self.upper - self.lower

    @property
    def midpoint(self) -> Fraction:
        return (self.lower + self.upper) / 2

    @property
    def magnitude(self) -> Fraction:
        return max(abs(self.lower), abs(self.upper))

    @property
    def mignitude(self) -> Fraction:
        if compare_dyadic(self.lo, Dyadic(0)) <= 0 <= compare_dyadic(self.hi, Dyadic(0)):
            return Fraction(0)
        return min(abs(self.lower), abs(self.upper))

    @property
    def relative_diameter(self):
        m = self.mignitude
        return None if m == 0 else self.width / m

    def to_fixed(self, bits: int | None = None):
        """Convert to the legacy fixed-grid reference backend, outwardly."""
        from .core import Interval
        bits = self.bits if bits is None else _bits(bits)
        return Interval.bounds(self.lower, self.upper, bits)

    def with_precision(self, bits: int) -> "DyadicInterval":
        """Change working precision without claiming lost information back."""
        return DyadicInterval(self.lo, self.hi, _bits(bits))

    rescale = with_precision

    def scale_power_of_two(self, exponent):
        """Multiply the full interval exactly by ``2**exponent``."""
        if isinstance(exponent, bool) or not isinstance(exponent, Integral):
            raise TypeError("power-of-two exponent must be an integer")
        e = int(exponent)
        return DyadicInterval(
            Dyadic(self.lo.mantissa, self.lo.exponent + e),
            Dyadic(self.hi.mantissa, self.hi.exponent + e),
            self.bits,
        )

    def increase(self, amount):
        """Expand both sides by a certified nonnegative scalar amount."""
        a = DyadicInterval.point(amount, self.bits)
        zero = Dyadic(0)
        if compare_dyadic(a.lo, zero) < 0:
            raise ValueError("increase amount must be nonnegative")
        # Use the outward upper endpoint of the amount on both sides.
        return DyadicInterval(
            _add_round(self.lo, -a.hi, self.bits, "down"),
            _add_round(self.hi, a.hi, self.bits, "up"),
            self.bits,
        )

    def blow(self, factor):
        """MPFI-style radius inflation by ``1 + abs(factor)``."""
        f = abs(_fraction(factor))
        m = self.midpoint
        r = self.width / 2
        nr = r * (1 + f)
        return DyadicInterval.bounds(m - nr, m + nr, self.bits)

    def contains(self, value) -> bool:
        if isinstance(value, Dyadic):
            return compare_dyadic(self.lo, value) <= 0 and compare_dyadic(value, self.hi) <= 0
        x = _fraction(value)
        return _fraction_compare_dyadic(x, self.lo) >= 0 and _fraction_compare_dyadic(x, self.hi) <= 0

    def contains_interval(self, other) -> bool:
        y = self._other(other)
        return compare_dyadic(self.lo, y.lo) <= 0 and compare_dyadic(y.hi, self.hi) <= 0

    def strictly_contains_interval(self, other) -> bool:
        y = self._other(other)
        return compare_dyadic(self.lo, y.lo) < 0 and compare_dyadic(y.hi, self.hi) < 0

    def hull(self, other) -> "DyadicInterval":
        y = self._other(other)
        return DyadicInterval(_min_dyadic((self.lo, y.lo)), _max_dyadic((self.hi, y.hi)), self.bits)

    union = hull

    def intersect(self, other):
        y = self._other(other)
        lo = _max_dyadic((self.lo, y.lo))
        hi = _min_dyadic((self.hi, y.hi))
        if compare_dyadic(lo, hi) > 0:
            return None
        return DyadicInterval(lo, hi, self.bits)

    def _other(self, other) -> "DyadicInterval":
        if not isinstance(other, DyadicInterval):
            return DyadicInterval.point(other, self.bits)
        if other.bits != self.bits:
            raise ValueError("precision mismatch; use with_precision(bits) explicitly")
        return other

    def __neg__(self):
        return DyadicInterval(-self.hi, -self.lo, self.bits)

    def __abs__(self):
        zero = Dyadic(0)
        if compare_dyadic(self.lo, zero) <= 0 and compare_dyadic(zero, self.hi) <= 0:
            return DyadicInterval(zero, _max_dyadic((-self.lo, self.hi)), self.bits)
        if compare_dyadic(self.hi, zero) < 0:
            return -self
        return self

    def __add__(self, other):
        y = self._other(other)
        return DyadicInterval(
            _add_round(self.lo, y.lo, self.bits, "down"),
            _add_round(self.hi, y.hi, self.bits, "up"),
            self.bits,
        )

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-self._other(other))

    def __rsub__(self, other):
        return self._other(other) - self

    def __mul__(self, other):
        y = self._other(other)
        products = (
            _mul_exact(self.lo, y.lo),
            _mul_exact(self.lo, y.hi),
            _mul_exact(self.hi, y.lo),
            _mul_exact(self.hi, y.hi),
        )
        exact_lo = _min_dyadic(products)
        exact_hi = _max_dyadic(products)
        return DyadicInterval(
            _round_dyadic(exact_lo, self.bits, "down"),
            _round_dyadic(exact_hi, self.bits, "up"),
            self.bits,
        )

    __rmul__ = __mul__

    def reciprocal(self):
        zero = Dyadic(0)
        if compare_dyadic(self.lo, zero) <= 0 and compare_dyadic(zero, self.hi) <= 0:
            raise ZeroDivisionError("interval contains zero")
        one = Dyadic(1)
        return DyadicInterval(
            _div_round(one, self.hi, self.bits, "down"),
            _div_round(one, self.lo, self.bits, "up"),
            self.bits,
        )

    def __truediv__(self, other):
        y = self._other(other)
        zero = Dyadic(0)
        if compare_dyadic(y.lo, zero) <= 0 and compare_dyadic(zero, y.hi) <= 0:
            raise ZeroDivisionError("interval contains zero")
        quotients_lo = []
        quotients_hi = []
        for a in (self.lo, self.hi):
            for b in (y.lo, y.hi):
                quotients_lo.append(_div_round(a, b, self.bits, "down"))
                quotients_hi.append(_div_round(a, b, self.bits, "up"))
        return DyadicInterval(_min_dyadic(quotients_lo), _max_dyadic(quotients_hi), self.bits)

    def __rtruediv__(self, other):
        return self._other(other) / self

    def square(self):
        zero = Dyadic(0)
        if compare_dyadic(self.lo, zero) <= 0 and compare_dyadic(zero, self.hi) <= 0:
            exact_lo = zero
        else:
            exact_lo = _min_dyadic((_mul_exact(self.lo, self.lo), _mul_exact(self.hi, self.hi)))
        exact_hi = _max_dyadic((_mul_exact(self.lo, self.lo), _mul_exact(self.hi, self.hi)))
        return DyadicInterval(
            _round_dyadic(exact_lo, self.bits, "down"),
            _round_dyadic(exact_hi, self.bits, "up"),
            self.bits,
        )

    def sqrt(self):
        if self.lo.sign < 0:
            raise ValueError("sqrt interval includes negative values")
        return DyadicInterval(
            _sqrt_round(self.lo, self.bits, "down"),
            _sqrt_round(self.hi, self.bits, "up"),
            self.bits,
        )

    def root(self, degree):
        if isinstance(degree, bool) or not isinstance(degree, Integral) or degree < 1:
            raise ValueError("root degree must be a positive integer")
        degree = int(degree)
        if degree % 2 == 0 and self.lo.sign < 0:
            raise ValueError("even root interval includes negative values")
        return DyadicInterval(
            _root_round(self.lo, degree, self.bits, "down"),
            _root_round(self.hi, degree, self.bits, "up"),
            self.bits,
        )

    def cbrt(self):
        return self.root(3)

    def __pow__(self, exponent):
        if isinstance(exponent, bool) or not isinstance(exponent, Integral):
            raise TypeError("interval exponent must be an integer")
        n = int(exponent)
        if n == 0:
            return DyadicInterval.point(1, self.bits)
        if n < 0:
            return (self ** (-n)).reciprocal()
        if n == 1:
            return self
        if n == 2:
            return self.square()
        result = DyadicInterval.point(1, self.bits)
        base = self
        while n:
            if n & 1:
                result = result * base
            n >>= 1
            if n:
                base = base.square()
        return result

    def _fixed_safe(self, exponent_limit=16384):
        """Whether conversion to the fixed-grid reference is reasonably sized."""
        vals=[v for v in (self.lo,self.hi) if v.mantissa]
        return not vals or max(abs(v.floor_log2_abs) for v in vals) <= exponent_limit

    @staticmethod
    def _log_endpoint(value: Dyadic, bits: int, mode: RoundMode) -> Dyadic:
        if value.sign <= 0:
            raise ValueError('log requires positive arguments')
        work=min(1_000_000, bits + 48 + abs(value.exponent).bit_length())
        # log(m*2^e)=log(m)+e*log(2); m has at most working-significand size.
        from .core import Interval
        v=Interval.point(value.mantissa,work).log() + value.exponent*log2_interval(work)
        exact_bound=v.lower if mode=='down' else v.upper
        return _round_fraction(exact_bound,bits,mode)

    def log(self):
        """Certified natural logarithm on the normalized backend."""
        if self.lo.sign <= 0:
            raise ValueError('log requires a strictly positive interval')
        return DyadicInterval(
            self._log_endpoint(self.lo,self.bits,'down'),
            self._log_endpoint(self.hi,self.bits,'up'),self.bits)

    @staticmethod
    def _exp_endpoint(value: Dyadic, bits: int, mode: RoundMode) -> Dyadic:
        """Certified exp of a dyadic point.

        Moderate arguments use the mature fixed-grid series.  Huge arguments
        use a power-of-two enclosure from a certified log(2) interval, avoiding
        repeated squaring proportional to the result exponent.  The huge path
        can be coarse, but it remains finite, scale-safe and rigorous.
        """
        from .core import Interval
        if not value:
            return Dyadic(1)
        H=value.floor_log2_abs
        if H <= 14:  # |x| below roughly 32768
            work=min(1_000_000,bits+48+max(0,H))
            x=value.to_fraction()
            v=Interval.point(x,work).exp()
            bound=v.lower if mode=='down' else v.upper
            return _round_fraction(bound,bits,mode)
        if value.sign < 0:
            other='up' if mode=='down' else 'down'
            pos=DyadicInterval._exp_endpoint(-value,bits,other)
            return _div_round(Dyadic(1),pos,bits,mode)
        # Positive huge value.  q=x/log(2), exp(x)=2**q.
        guard=min(4096,max(bits+64,256))
        l2=log2_interval(guard)
        x=value.to_fraction()
        if mode=='down':
            # q >= x / upper(log2); floor gives a valid lower power.
            q=x/l2.upper
            n=q.numerator//q.denominator
            return Dyadic(1,int(n))
        q=x/l2.lower
        n=_ceildiv(q.numerator,q.denominator)
        return Dyadic(1,int(n))

    def exp(self):
        """Certified exponential with normalized huge-magnitude fallback."""
        return DyadicInterval(
            self._exp_endpoint(self.lo,self.bits,'down'),
            self._exp_endpoint(self.hi,self.bits,'up'),self.bits)

    def sin(self):
        """Certified sine. Tight for manageable argument reduction, [-1,1] otherwise."""
        if self._fixed_safe(8192):
            return DyadicInterval.from_fixed(self.to_fixed(self.bits+24).sin(),self.bits)
        return DyadicInterval.bounds(-1,1,self.bits)

    def cos(self):
        """Certified cosine. Tight for manageable argument reduction, [-1,1] otherwise."""
        if self._fixed_safe(8192):
            return DyadicInterval.from_fixed(self.to_fixed(self.bits+24).cos(),self.bits)
        return DyadicInterval.bounds(-1,1,self.bits)

    def tan(self):
        if not self._fixed_safe(8192):
            raise ValueError('tan of huge arguments requires certified pole-resolving argument reduction')
        return DyadicInterval.from_fixed(self.to_fixed(self.bits+24).tan(),self.bits)

    @staticmethod
    def _atan_endpoint(value: Dyadic,bits:int,mode:RoundMode)->Dyadic:
        from .core import Interval
        if not value: return Dyadic(0)
        sign=value.sign
        a=abs(value)
        if a.floor_log2_abs <= 12:
            v=Interval.point(value.to_fraction(),bits+48).atan()
            return _round_fraction(v.lower if mode=='down' else v.upper,bits,mode)
        # atan(x)=sgn(x)*(pi/2-atan(1/|x|)); reciprocal is tiny and safe.
        inv=_div_round(Dyadic(1),a,bits+48,'up')
        small=Interval.point(inv.to_fraction(),bits+48).atan()
        p=pi_interval(bits+48)/2
        if sign>0:
            lo=p.lower-small.upper; hi=p.upper-small.lower
        else:
            lo=-p.upper+small.lower; hi=-p.lower+small.upper
        return _round_fraction(lo if mode=='down' else hi,bits,mode)

    def atan(self):
        return DyadicInterval(self._atan_endpoint(self.lo,self.bits,'down'),self._atan_endpoint(self.hi,self.bits,'up'),self.bits)

    def sinh(self):
        return (self.exp()-(-self).exp())/2

    def cosh(self):
        return (self.exp()+(-self).exp())/2

    def tanh(self):
        return self.sinh()/self.cosh()

    def asinh(self):
        zero=Dyadic(0)
        if compare_dyadic(self.hi,zero)<=0:
            return -((-self).asinh())
        if compare_dyadic(self.lo,zero)<0:
            a=DyadicInterval(self.lo,zero,self.bits).asinh()
            b=DyadicInterval(zero,self.hi,self.bits).asinh()
            return a.hull(b)
        return (self+(self.square()+1).sqrt()).log()

    def acosh(self):
        if compare_dyadic(self.lo,Dyadic(1))<0:
            raise ValueError('acosh requires x>=1')
        return (self+(self-1).sqrt()*(self+1).sqrt()).log()

    def atanh(self):
        if compare_dyadic(self.lo,Dyadic(-1))<=0 or compare_dyadic(self.hi,Dyadic(1))>=0:
            raise ValueError('atanh requires interval strictly inside (-1,1)')
        return ((1+self).log()-(1-self).log())/2

    def pow_real(self, exponent):
        """Certified positive-base real power using exp(exponent*log(self))."""
        if self.lo.sign<=0: raise ValueError('real power requires positive base')
        e=self._other(exponent)
        return (e*self.log()).exp()

    def bisect(self):
        # Exact dyadic midpoint does not require Fraction materialization.
        mid = _mul_exact(_add_round(self.lo, self.hi, self.bits + 2, "down"), Dyadic(1, -1))
        return (
            DyadicInterval(self.lo, _round_dyadic(mid, self.bits, "up"), self.bits),
            DyadicInterval(_round_dyadic(mid, self.bits, "down"), self.hi, self.bits),
        )

    def __repr__(self) -> str:
        return f"DyadicInterval({self.lo!r}, {self.hi!r}, bits={self.bits})"


@dataclass(frozen=True, slots=True)
class DyadicBall:
    """Midpoint-radius view backed by a ``DyadicInterval`` enclosure."""

    enclosure: DyadicInterval

    def __post_init__(self):
        if not isinstance(self.enclosure, DyadicInterval):
            raise TypeError("DyadicBall enclosure must be a DyadicInterval")

    @classmethod
    def point(cls, value, bits=128):
        return cls(DyadicInterval.point(value, bits))

    @classmethod
    def bounds(cls, lower, upper, bits=128):
        return cls(DyadicInterval.bounds(lower, upper, bits))

    @property
    def bits(self):
        return self.enclosure.bits

    @property
    def lower(self):
        return self.enclosure.lower

    @property
    def upper(self):
        return self.enclosure.upper

    @property
    def midpoint(self):
        return self.enclosure.midpoint

    @property
    def radius(self):
        return self.enclosure.width / 2

    def _other(self, other):
        return other.enclosure if isinstance(other, DyadicBall) else other

    def __neg__(self):
        return DyadicBall(-self.enclosure)

    def __abs__(self):
        return DyadicBall(abs(self.enclosure))

    def __add__(self, other):
        return DyadicBall(self.enclosure + self._other(other))

    __radd__ = __add__

    def __sub__(self, other):
        return DyadicBall(self.enclosure - self._other(other))

    def __rsub__(self, other):
        return DyadicBall(self.enclosure.__rsub__(self._other(other)))

    def __mul__(self, other):
        return DyadicBall(self.enclosure * self._other(other))

    __rmul__ = __mul__

    def __truediv__(self, other):
        return DyadicBall(self.enclosure / self._other(other))

    def __rtruediv__(self, other):
        return DyadicBall(self.enclosure.__rtruediv__(self._other(other)))

    def __pow__(self, exponent):
        return DyadicBall(self.enclosure ** exponent)

    def square(self):
        return DyadicBall(self.enclosure.square())

    def sqrt(self):
        return DyadicBall(self.enclosure.sqrt())

    def root(self, degree):
        return DyadicBall(self.enclosure.root(degree))

    def cbrt(self):
        return DyadicBall(self.enclosure.cbrt())

    def log(self): return DyadicBall(self.enclosure.log())
    def exp(self): return DyadicBall(self.enclosure.exp())
    def sin(self): return DyadicBall(self.enclosure.sin())
    def cos(self): return DyadicBall(self.enclosure.cos())
    def tan(self): return DyadicBall(self.enclosure.tan())
    def atan(self): return DyadicBall(self.enclosure.atan())
    def sinh(self): return DyadicBall(self.enclosure.sinh())
    def cosh(self): return DyadicBall(self.enclosure.cosh())
    def tanh(self): return DyadicBall(self.enclosure.tanh())
    def asinh(self): return DyadicBall(self.enclosure.asinh())
    def acosh(self): return DyadicBall(self.enclosure.acosh())
    def atanh(self): return DyadicBall(self.enclosure.atanh())
    def pow_real(self, exponent): return DyadicBall(self.enclosure.pow_real(self._other(exponent)))

    def __repr__(self):
        return f"DyadicBall({self.enclosure!r})"


__all__ = [
    "Dyadic",
    "DyadicInterval",
    "DyadicBall",
    "compare_dyadic",
]
