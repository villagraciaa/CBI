"""Selected rigorously enclosed special functions implemented in pure Python.

This module intentionally implements functions only where a simple, auditable
remainder/tail proof is available.  It does not claim the enormous special-
function breadth of native Arb/FLINT.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import factorial
from functools import lru_cache

from .core import Interval, pi_interval
from .calculus import integrate


def factorial_interval(n, bits=128):
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError('factorial requires a nonnegative integer')
    return Interval.point(factorial(n), bits)


def gamma_integer(n, bits=128):
    """Certified Gamma(n) for positive integer n."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError('gamma_integer requires a positive integer')
    return Interval.point(factorial(n-1), bits)


def gamma_half_integer(k, bits=128):
    """Certified Gamma(k+1/2) for integer k >= 0."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError('k must be a nonnegative integer')
    # Gamma(k+1/2) = (2k)! / (4^k k!) * sqrt(pi).
    rational = Fraction(factorial(2*k), (4**k)*factorial(k))
    return Interval.point(rational, bits) * pi_interval(bits).sqrt()


def erf_point(x, bits=128, tolerance_bits=None, max_depth=28):
    """Certified erf(x) for a rational point using its defining integral."""
    x = Fraction(x)
    if x == 0:
        return Interval.point(0, bits)
    sign = 1
    if x < 0:
        x, sign = -x, -1

    # erf(x) = 2/sqrt(pi) * integral_0^x exp(-t^2) dt.
    def f(t: Interval):
        return (-t.square()).exp()

    integ = integrate(f, Fraction(0), x, bits=bits,
                      tolerance_bits=tolerance_bits or max(12, bits//2),
                      max_depth=max_depth).enclosure
    out = Interval.point(2, bits) * integ / pi_interval(bits).sqrt()
    return -out if sign < 0 else out


def erf(x: Interval, tolerance_bits=None, max_depth=28):
    """Certified interval extension of erf using monotonicity."""
    if not isinstance(x, Interval):
        raise TypeError('erf expects an Interval')
    lo = erf_point(x.lower, x.bits, tolerance_bits, max_depth)
    hi = erf_point(x.upper, x.bits, tolerance_bits, max_depth)
    return Interval.bounds(lo.lower, hi.upper, x.bits)


def erfc(x: Interval, tolerance_bits=None, max_depth=28):
    if not isinstance(x, Interval):
        raise TypeError('erfc expects an Interval')
    return Interval.point(1, x.bits) - erf(x, tolerance_bits, max_depth)


@dataclass(frozen=True, slots=True)
class ZetaResult:
    enclosure: Interval
    terms: int
    tail: Interval


def _positive_power_point(base: int, exponent: Fraction, bits: int) -> Interval:
    return Interval.point(base, bits).pow_real(Interval.point(exponent, bits))


def zeta(s: Interval, tolerance_bits=None, max_terms=200000) -> ZetaResult:
    """Certified Riemann zeta(s) for real intervals strictly above 1.

    Uses the positive Dirichlet series and the integral-test tail bounds

        (N+1)^(1-s)/(s-1) <= sum_{n>N} n^(-s) <= N^(1-s)/(s-1)

    pointwise.  Monotonicity in s gives interval endpoint bounds.  This method
    is intentionally simple and becomes slow as s approaches 1.
    """
    if not isinstance(s, Interval):
        raise TypeError('zeta expects an Interval')
    if s.lower <= 1:
        raise ValueError('this certified zeta implementation requires s > 1')
    if tolerance_bits is None:
        tolerance_bits = max(12, min(64, s.bits//2))
    target = Fraction(1, 1 << tolerance_bits)
    total = Interval.point(1, s.bits)  # n = 1
    N = 1
    one = Interval.point(1, s.bits)

    # Add blocks and stop when the provable tail interval is narrow enough.
    while N < max_terms:
        N += 1
        term = (-(s * Interval.point(N, s.bits).log())).exp()
        total = total + term

        # Recompute tail periodically, then on every iteration near convergence.
        if N < 16 or (N & (N-1)) != 0:
            continue
        a, b = s.lower, s.upper
        # Lower tail bound at the largest exponent b.
        low_num = _positive_power_point(N+1, 1-b, s.bits)
        low_den = Interval.point(b-1, s.bits)
        tail_low_iv = low_num / low_den
        # Upper tail bound at the smallest exponent a.
        high_num = _positive_power_point(N, 1-a, s.bits)
        high_den = Interval.point(a-1, s.bits)
        tail_high_iv = high_num / high_den
        tail = Interval.bounds(tail_low_iv.lower, tail_high_iv.upper, s.bits)
        if tail.width <= target and tail.upper <= target*8:
            return ZetaResult(total + tail, N, tail)

    # Final rigorous enclosure even when requested tolerance was not reached.
    a, b = s.lower, s.upper
    low_num = _positive_power_point(N+1, 1-b, s.bits)
    high_num = _positive_power_point(N, 1-a, s.bits)
    tail = Interval.bounds(
        (low_num / Interval.point(b-1, s.bits)).lower,
        (high_num / Interval.point(a-1, s.bits)).upper,
        s.bits,
    )
    return ZetaResult(total + tail, N, tail)


def lambertw0_nonnegative(x: Interval, max_iterations=24):
    """Certified principal Lambert W on real intervals contained in [0,+inf).

    Uses monotonic endpoint evaluation and validated interval Newton for
    w*exp(w)=x.  The bracket [0,x] is valid because W(x) <= x for x >= 0.
    """
    if not isinstance(x, Interval):
        raise TypeError('lambertw0_nonnegative expects an Interval')
    if x.lo < 0:
        raise ValueError('this implementation currently requires x >= 0')
    from .calculus import interval_newton

    def point(v):
        v = Fraction(v)
        if v == 0:
            return Interval.point(0, x.bits)
        work = min(1_000_000, x.bits + 32)
        X = Interval.bounds(0, v, work)
        target = Interval.point(v, work)
        def f(w):
            return w*w.exp() - target
        def df(w):
            ew = w.exp()
            return ew*(w+1)
        res = interval_newton(f, df, X, max_iterations=max_iterations)
        if res.enclosure is None:
            raise ArithmeticError('Lambert W interval Newton unexpectedly excluded the root')
        # A monotone equation with f(0)<=0<=f(v) and f'>0 guarantees the root
        # exists uniquely, even if rounding prevents a final strict Newton flag.
        return res.enclosure.rescale(x.bits)

    lo = point(x.lower)
    hi = point(x.upper)
    return Interval.bounds(lo.lower, hi.upper, x.bits)

@dataclass(frozen=True, slots=True)
class GammaResult:
    enclosure: Interval
    shift: int
    near_zero_bound: Interval
    tail_bound: Interval
    subintervals: int


def gamma_positive(x: Interval, tolerance_bits=None, max_depth=24) -> GammaResult:
    """Certified Gamma(x) for real intervals strictly contained in (0,+inf).

    The argument is shifted to y=x+m with y>=2, then Euler's integral is split
    into [0,delta], [delta,T], and [T,infinity].  The middle interval is enclosed
    by validated interval integration.  The endpoint pieces use independent
    analytic inequalities:

      integral_0^delta t^(y-1)e^-t dt <= delta^a/a,

    where a=inf(y), and for T>=2(b-1), b=sup(y),

      integral_T^inf t^(y-1)e^-t dt <= 2*T^(b-1)*e^-T.
    """
    if not isinstance(x, Interval):
        raise TypeError('gamma_positive expects an Interval')
    if x.lo <= 0:
        raise ValueError('gamma_positive requires a strictly positive interval')
    if tolerance_bits is None:
        tolerance_bits = max(10, min(48, x.bits//2))
    m = max(0, 2 - (x.lower.numerator // x.lower.denominator))
    while x.lower + m < 2:
        m += 1
    y = x + m
    a, b = y.lower, y.upper
    target = Fraction(1, 1 << tolerance_bits)

    # Choose a dyadic delta so the omitted near-zero mass is small.
    q = max(4, (tolerance_bits + a.numerator//a.denominator + 1) // max(1, a.numerator//a.denominator))
    delta = Fraction(1, 1 << q)
    while True:
        near_iv = Interval.point(delta, x.bits).pow_real(Interval.point(a, x.bits)) / Interval.point(a, x.bits)
        if near_iv.upper <= target or q >= tolerance_bits + 16:
            break
        q += 2
        delta = Fraction(1, 1 << q)
    near = Interval.bounds(0, near_iv.upper, x.bits)

    # Choose T so the exponential tail is certifiably small.
    T = max(8, 2*((b.numerator + b.denominator - 1)//b.denominator + 1))
    while True:
        tp = Interval.point(T, x.bits)
        tail_u = 2 * tp.pow_real(Interval.point(b-1, x.bits)) * Interval.point(-T, x.bits).exp()
        if tail_u.upper <= target or T > max(64, 8*tolerance_bits + 64):
            break
        T += max(2, T//8)
    tail = Interval.bounds(0, tail_u.upper, x.bits)

    def integrand(t: Interval):
        return t.pow_real(y - 1) * (-t).exp()

    middle = integrate(integrand, delta, Fraction(T), bits=x.bits,
                       tolerance_bits=tolerance_bits, max_depth=max_depth)
    gy = middle.enclosure + near + tail

    denom = Interval.point(1, x.bits)
    for k in range(m):
        denom = denom * (x + k)
    result = gy / denom
    return GammaResult(result, m, near, tail, middle.subintervals)


def beta_positive(a: Interval, b: Interval, tolerance_bits=None, max_depth=24) -> Interval:
    """Certified beta(a,b) for strictly positive real intervals via Gamma."""
    if not isinstance(a, Interval) or not isinstance(b, Interval) or a.bits != b.bits:
        raise TypeError('beta_positive expects same-precision Interval arguments')
    ga = gamma_positive(a, tolerance_bits, max_depth).enclosure
    gb = gamma_positive(b, tolerance_bits, max_depth).enclosure
    gab = gamma_positive(a+b, tolerance_bits, max_depth).enclosure
    return ga*gb/gab


def bessel_j_integer(n: int, x: Interval, tolerance_bits=None, max_depth=24) -> Interval:
    """Certified Bessel J_n(x) for integer n and real interval x.

    Uses the finite Schlaefli integral for integer order after scaling to [0,1]:

      J_n(x) = integral_0^1 cos(n*pi*u - x*sin(pi*u)) du.
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError('Bessel order must be an integer')
    if not isinstance(x, Interval):
        raise TypeError('x must be an Interval')
    sign = 1
    if n < 0:
        if (-n) % 2:
            sign = -1
        n = -n
    p = pi_interval(x.bits)

    def integrand(u: Interval):
        t = p*u
        return (n*t - x*t.sin()).cos()

    res = integrate(integrand, 0, 1, bits=x.bits,
                    tolerance_bits=tolerance_bits or max(10, min(40, x.bits//2)),
                    max_depth=max_depth).enclosure
    return -res if sign < 0 else res


def _bernoulli_numbers(n: int):
    """Exact Bernoulli numbers B_0..B_n (Akiyama-Tanigawa convention)."""
    A = [Fraction(0) for _ in range(n+1)]
    B = []
    for m in range(n+1):
        A[m] = Fraction(1, m+1)
        for j in range(m, 0, -1):
            A[j-1] = j*(A[j-1]-A[j])
        B.append(A[0])
    return B


@lru_cache(maxsize=128)
def euler_gamma_interval(bits=128) -> Interval:
    """Certified Euler-Mascheroni constant using Euler-Maclaurin bounds.

    For harmonic number H_n,
      gamma = H_n - log(n) - 1/(2n)
              + sum_{k=1}^m B_{2k}/(2k n^(2k)) + R,
    where the remainder has the sign of the first omitted Bernoulli term and
    magnitude smaller than that term.  n is chosen proportional to precision.
    """
    if isinstance(bits, bool) or not isinstance(bits, int) or bits < 1:
        raise ValueError('bits must be a positive integer')
    work = bits + 24
    n = max(8, work//2)
    H = sum((Fraction(1,k) for k in range(1,n+1)), Fraction(0))
    # Precompute enough Bernoulli numbers; empirically m << n for this choice.
    B = _bernoulli_numbers(2*(n+2))
    target = Fraction(1, 1 << (bits+16))
    correction = Fraction(0)
    m = 0
    next_term = None
    for k in range(1, n+1):
        correction += B[2*k] / (2*k * n**(2*k))
        nk = k+1
        next_term = B[2*nk] / (2*nk * n**(2*nk))
        m = k
        if abs(next_term) <= target:
            break
    if next_term is None:
        raise ArithmeticError('failed to construct Euler constant remainder bound')
    base = Interval.point(H - Fraction(1,2*n) + correction, work) - Interval.point(n, work).log()
    if next_term > 0:
        out = Interval.bounds(base.lower, base.upper + next_term, work)
    else:
        out = Interval.bounds(base.lower + next_term, base.upper, work)
    return out.rescale(bits)


@lru_cache(maxsize=128)
def catalan_interval(bits=128) -> Interval:
    """Certified Catalan constant from a rapidly convergent alternating series."""
    from math import comb
    if isinstance(bits, bool) or not isinstance(bits, int) or bits < 1:
        raise ValueError('bits must be a positive integer')
    target = Fraction(1, 1 << (bits+16))
    total = Fraction(0)
    k = 0
    while True:
        term = Fraction(((-8)**k)*(3*k+2), 2*(2*k+1)**3 * comb(2*k,k)**3)
        total += term
        j = k+1
        nxt = Fraction(((-8)**j)*(3*j+2), 2*(2*j+1)**3 * comb(2*j,j)**3)
        if abs(nxt) <= target:
            lo, hi = (total+nxt, total) if nxt < 0 else (total, total+nxt)
            return Interval.bounds(lo, hi, bits)
        k += 1
