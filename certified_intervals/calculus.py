"""Validated one-dimensional calculus, automatic differentiation, and roots."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .core import Interval


@dataclass(frozen=True, slots=True)
class DualInterval:
    """Forward-mode automatic differentiation over certified intervals."""
    value: Interval
    derivative: Interval

    @classmethod
    def variable(cls, enclosure: Interval):
        return cls(enclosure, Interval.point(1, enclosure.bits))

    @classmethod
    def constant(cls, value, bits=128):
        return cls(Interval.point(value, bits), Interval.point(0, bits))

    @property
    def bits(self):
        return self.value.bits

    def _other(self, other):
        if isinstance(other, DualInterval):
            if other.bits != self.bits:
                raise ValueError('precision mismatch')
            return other
        return DualInterval.constant(other, self.bits)

    def __neg__(self):
        return DualInterval(-self.value, -self.derivative)

    def __add__(self, other):
        y = self._other(other)
        return DualInterval(self.value+y.value, self.derivative+y.derivative)
    __radd__ = __add__

    def __sub__(self, other):
        return self + (-self._other(other))
    def __rsub__(self, other):
        return self._other(other) - self

    def __mul__(self, other):
        y = self._other(other)
        return DualInterval(self.value*y.value, self.derivative*y.value + self.value*y.derivative)
    __rmul__ = __mul__

    def __truediv__(self, other):
        y = self._other(other)
        return DualInterval(self.value/y.value, (self.derivative*y.value-self.value*y.derivative)/y.value.square())
    def __rtruediv__(self, other):
        return self._other(other)/self

    def __pow__(self, n):
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError('DualInterval power currently requires integer exponent')
        if n == 0:
            return DualInterval.constant(1, self.bits)
        return DualInterval(self.value**n, n*(self.value**(n-1))*self.derivative)

    def sqrt(self):
        v = self.value.sqrt()
        return DualInterval(v, self.derivative/(2*v))

    def exp(self):
        v = self.value.exp()
        return DualInterval(v, v*self.derivative)

    def log(self):
        return DualInterval(self.value.log(), self.derivative/self.value)

    def sin(self):
        return DualInterval(self.value.sin(), self.value.cos()*self.derivative)

    def cos(self):
        return DualInterval(self.value.cos(), -self.value.sin()*self.derivative)

    def tan(self):
        v = self.value.tan()
        return DualInterval(v, self.derivative/self.value.cos().square())

    def sinh(self):
        return DualInterval(self.value.sinh(), self.value.cosh()*self.derivative)

    def cosh(self):
        return DualInterval(self.value.cosh(), self.value.sinh()*self.derivative)

    def tanh(self):
        v = self.value.tanh()
        return DualInterval(v, self.derivative/self.value.cosh().square())

    def asin(self):
        return DualInterval(self.value.asin(), self.derivative/(1-self.value.square()).sqrt())

    def acos(self):
        return DualInterval(self.value.acos(), -self.derivative/(1-self.value.square()).sqrt())

    def atan(self):
        return DualInterval(self.value.atan(), self.derivative/(1+self.value.square()))

    def asinh(self):
        return DualInterval(self.value.asinh(), self.derivative/(1+self.value.square()).sqrt())

    def acosh(self):
        return DualInterval(self.value.acosh(), self.derivative/((self.value-1).sqrt()*(self.value+1).sqrt()))

    def atanh(self):
        return DualInterval(self.value.atanh(), self.derivative/(1-self.value.square()))


def derivative_enclosure(func, x: Interval) -> tuple[Interval, Interval]:
    """Evaluate a DualInterval-compatible function and return (value, derivative)."""
    y = func(DualInterval.variable(x))
    if not isinstance(y, DualInterval):
        raise TypeError('function must return DualInterval when given DualInterval')
    return y.value, y.derivative


@dataclass(frozen=True, slots=True)
class IntegralResult:
    enclosure: Interval
    subintervals: int
    max_depth_reached: bool


def integrate(func, a, b, bits=128, tolerance_bits=None, max_depth=24) -> IntegralResult:
    """Rigorous adaptive interval Riemann integration.

    Contract: ``func(I)`` must enclose ``f(x)`` for every x in interval I and f
    must be Riemann integrable.  No quadrature formula is trusted: on each cell
    [u,v], (v-u)*func([u,v]) directly encloses the integral on that cell.
    """
    a, b = Fraction(a), Fraction(b)
    if a == b:
        return IntegralResult(Interval.point(0, bits), 0, False)
    sign = 1
    if a > b:
        a, b, sign = b, a, -1
    if tolerance_bits is None:
        tolerance_bits = max(8, bits // 2)
    target = Fraction(1, 1 << tolerance_bits)
    total = Interval.point(0, bits)
    count = 0
    hit = False
    stack = [(a, b, 0)]
    while stack:
        lo, hi, depth = stack.pop()
        cell = Interval.bounds(lo, hi, bits)
        fx = func(cell)
        if not isinstance(fx, Interval) or fx.bits != bits:
            raise TypeError('integrand must return an Interval at the requested precision')
        width = Interval.point(hi-lo, bits)
        contribution = width*fx
        # The uncertainty contributed by range variation is width*range width.
        # Subdivide until that is small enough or depth is exhausted.
        uncertainty = (hi-lo) * fx.width
        if uncertainty <= target or depth >= max_depth:
            total = total + contribution
            count += 1
            hit = hit or depth >= max_depth
        else:
            mid = (lo+hi)/2
            stack.append((mid, hi, depth+1))
            stack.append((lo, mid, depth+1))
    if sign < 0:
        total = -total
    return IntegralResult(total, count, hit)


@dataclass(frozen=True, slots=True)
class NewtonResult:
    enclosure: Interval | None
    unique: bool
    iterations: int
    reason: str


def interval_newton(func, dfunc, x: Interval, max_iterations=16) -> NewtonResult:
    """Validated scalar interval Newton contraction.

    ``func`` and ``dfunc`` must be inclusion functions for f and f'.  If an
    interval Newton image is strictly contained in X and f' excludes zero, the
    returned root enclosure is certified unique under the usual differentiability
    assumptions of the interval Newton theorem.
    """
    current = x
    unique_certified = False
    for it in range(1, max_iterations+1):
        d = dfunc(current)
        if d.lo <= 0 <= d.hi:
            return NewtonResult(current, unique_certified, it-1, 'derivative enclosure contains zero')
        m = (current.lower + current.upper)/2
        fm = func(Interval.point(m, current.bits))
        nimg = Interval.point(m, current.bits) - fm/d
        nxt = current.intersect(nimg)
        if nxt is None:
            return NewtonResult(None, False, it, 'interval Newton image is disjoint: no root in enclosure')
        strict = nxt.lower > current.lower and nxt.upper < current.upper
        unique_certified = unique_certified or strict
        if nxt.lo == current.lo and nxt.hi == current.hi:
            return NewtonResult(nxt, unique_certified, it, 'no further contraction')
        current = nxt
        if unique_certified and current.width <= Fraction(1, 1 << current.bits):
            return NewtonResult(current, True, it, 'strict interval Newton inclusion')
    d = dfunc(current)
    return NewtonResult(current, unique_certified, max_iterations, 'maximum iterations reached')


def interval_newton_ad(func, x: Interval, max_iterations=16) -> NewtonResult:
    """Interval Newton using DualInterval automatic differentiation."""
    def f(v):
        if isinstance(v, Interval):
            y = func(DualInterval(v, Interval.point(0, v.bits)))
            if isinstance(y, DualInterval):
                return y.value
            raise TypeError('function must be DualInterval-compatible')
        raise TypeError
    def df(v):
        return derivative_enclosure(func, v)[1]
    return interval_newton(f, df, x, max_iterations=max_iterations)
