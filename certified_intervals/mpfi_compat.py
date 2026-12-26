"""MPFI-inspired convenience surface and extended-division semantics.

This is a Pythonic compatibility layer, not ABI/API compatibility with the C
library.  It maps the mathematical operations exposed by MPFI 1.5.4 onto the
pure-Python certified core where finite fixed-point intervals suffice.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .core import Interval, pi_interval, log2_interval
from .complex import argument_interval
from .special import euler_gamma_interval, catalan_interval


@dataclass(frozen=True, slots=True)
class ExtendedInterval:
    """Closed interval allowing infinite endpoints.

    ``lower=None`` means -infinity. ``upper=None`` means +infinity.
    """
    lower: Fraction | None
    upper: Fraction | None

    def __post_init__(self):
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError('lower endpoint exceeds upper endpoint')

    @classmethod
    def whole(cls): return cls(None, None)

    def contains(self, x):
        x = Fraction(x)
        return (self.lower is None or self.lower <= x) and (self.upper is None or x <= self.upper)

    @property
    def is_bounded(self): return self.lower is not None and self.upper is not None


def atan2_interval(y: Interval, x: Interval) -> Interval:
    if not isinstance(x, Interval) or not isinstance(y, Interval) or x.bits != y.bits:
        raise TypeError('atan2_interval expects same-precision Interval arguments')
    return argument_interval(x, y)


def extended_division(numer: Interval, denom: Interval):
    """Set-valued real division with denominator-zero handling.

    Returns one or two ExtendedInterval components. Undefined 0/0 points are
    ignored set-theoretically; the result encloses all defined quotients x/y.
    """
    if not isinstance(numer, Interval) or not isinstance(denom, Interval) or numer.bits != denom.bits:
        raise TypeError('extended_division expects same-precision Interval arguments')
    a,b = numer.lower, numer.upper
    c,d = denom.lower, denom.upper
    if not (c <= 0 <= d):
        q = numer/denom
        return (ExtendedInterval(q.lower, q.upper),)
    if c == 0 and d == 0:
        if a == 0 and b == 0:
            return (ExtendedInterval(Fraction(0), Fraction(0)),)
        return (ExtendedInterval.whole(),)
    if a <= 0 <= b:
        if a == 0 and b == 0:
            return (ExtendedInterval(Fraction(0), Fraction(0)),)
        return (ExtendedInterval.whole(),)
    # Strictly positive numerator.
    if a > 0:
        if c < 0 < d:
            return (ExtendedInterval(None, a/c), ExtendedInterval(a/d, None))
        if c == 0:  # denominator [0,d]
            return (ExtendedInterval(a/d, None),)
        # denominator [c,0]
        return (ExtendedInterval(None, a/c),)
    # Strictly negative numerator: b < 0.
    if c < 0 < d:
        return (ExtendedInterval(None, b/d), ExtendedInterval(b/c, None))
    if c == 0:  # denominator [0,d]
        return (ExtendedInterval(None, b/d),)
    return (ExtendedInterval(b/c, None),)


def mpfi_constants(bits=128):
    """Return MPFI's four named mathematical constants as certified intervals."""
    return {
        'log2': log2_interval(bits),
        'pi': pi_interval(bits),
        'euler': euler_gamma_interval(bits),
        'catalan': catalan_interval(bits),
    }


def reciprocal_extended(x: Interval):
    return extended_division(Interval.point(1, x.bits), x)

# ---- Additional Pythonic equivalents of MPFI 1.5.4 utility/state routines ----

def mpfi_has_zero(x):
    if isinstance(x, Interval):
        return x.lo <= 0 <= x.hi
    if isinstance(x, ExtendedInterval):
        return x.contains(0)
    return False


def mpfi_nan_p(x):
    """Python implementation has no NaN interval payload; always False."""
    return False


def mpfi_inf_p(x):
    return isinstance(x, ExtendedInterval) and not x.is_bounded


def mpfi_bounded_p(x):
    return isinstance(x, Interval) or (isinstance(x, ExtendedInterval) and x.is_bounded)


def mpfi_is_empty(x):
    """Empty intersections are represented by None in the Python API."""
    return x is None


def mpfi_put(interval: Interval, value):
    """Return the hull of ``interval`` and a scalar or interval value."""
    if not isinstance(interval, Interval):
        raise TypeError('interval must be Interval')
    other = value if isinstance(value, Interval) else Interval.point(value, interval.bits)
    if other.bits != interval.bits:
        other = other.rescale(interval.bits)
    return interval.hull(other)


def mpfi_random_point(interval: Interval, rng=None):
    """Uniformly sample one dyadic grid point from a finite Interval.

    This is a convenience analogue of MPFI random-point routines, not a
    certification operation.  The returned Fraction is guaranteed to lie in
    the interval and is exactly representable on the interval's fixed grid.
    """
    if not isinstance(interval, Interval):
        raise TypeError('interval must be Interval')
    import random
    rng = random if rng is None else rng
    n = rng.randrange(interval.lo, interval.hi + 1)
    return Fraction(n, 1 << interval.bits)


from contextvars import ContextVar
_mpfi_error_state = ContextVar('certified_intervals_mpfi_error_state', default=0)


def mpfi_reset_error():
    _mpfi_error_state.set(0)


def mpfi_set_error(code: int):
    if isinstance(code, bool) or not isinstance(code, int):
        raise TypeError('error code must be an integer')
    _mpfi_error_state.set(code)


def mpfi_is_error():
    return _mpfi_error_state.get()
