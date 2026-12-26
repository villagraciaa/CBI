"""Independent validators for the elementary real-function layer.

This module intentionally avoids the primary trigonometric remainder formulas.

Independent constructions:

* atan(x): integral identity atan(x)=integral_0^x dt/(1+t^2), with a finite
  geometric identity and an integrated exact rational remainder bound.
* pi: 4*(atan(1/2)+atan(1/3)), using atan addition rather than Machin's
  primary identity 16*atan(1/5)-4*atan(1/239).
* sin/cos: unreduced Taylor-Lagrange polynomials with |f^(n)(xi)| <= 1.
  The primary code instead performs certified pi/2 reduction and uses
  alternating reduced-series remainder bounds.
* hyperbolic functions: algebraic combinations of the independently certified
  exp certificates from validation.py.

All numerical certificate arithmetic uses int and Fraction only.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal
from functools import lru_cache

from .validation import ExpCertificate, exp_certificate, verify_exp_certificate


@dataclass(frozen=True, slots=True)
class AtanIntegralCertificate:
    x: Fraction
    order: int
    polynomial: Fraction
    remainder_bound: Fraction
    lower: Fraction
    upper: Fraction


@dataclass(frozen=True, slots=True)
class PiIntegralCertificate:
    atan_half: AtanIntegralCertificate
    atan_third: AtanIntegralCertificate
    lower: Fraction
    upper: Fraction


@dataclass(frozen=True, slots=True)
class TaylorLagrangeCertificate:
    kind: Literal['sin_lagrange', 'cos_lagrange']
    x: Fraction
    terms: int
    polynomial: Fraction
    remainder_bound: Fraction
    lower: Fraction
    upper: Fraction


def _target(bits: int, guard: int) -> Fraction:
    if bits < 1 or guard < 0:
        raise ValueError('invalid precision')
    return Fraction(1, 1 << (bits + guard))


def _atan_integral_positive_at_order(x: Fraction, order: int) -> AtanIntegralCertificate:
    """Finite integral identity certificate for 0 <= x <= 1.

    1/(1+t^2) = sum_{j=0}^m (-1)^j t^(2j)
                + (-1)^(m+1) t^(2m+2)/(1+t^2).

    The integrated remainder has known sign and magnitude at most
    x^(2m+3)/(2m+3), since 1/(1+t^2) <= 1.
    """
    x = Fraction(x)
    if not 0 <= x <= 1:
        raise ValueError('atan integral base certificate requires 0 <= x <= 1')
    if order < 0:
        raise ValueError('order must be nonnegative')
    poly = Fraction(0)
    x2 = x*x
    power = x
    sign = 1
    for j in range(order + 1):
        poly += sign * power / (2*j + 1)
        power *= x2
        sign = -sign
    err = x ** (2*order + 3) / (2*order + 3)
    if (order + 1) % 2 == 0:  # remainder sign (+1)
        lo, hi = poly, poly + err
    else:
        lo, hi = poly - err, poly
    return AtanIntegralCertificate(x, order, poly, err, lo, hi)


def _atan_integral_unit(x: Fraction, bits: int, guard: int) -> AtanIntegralCertificate:
    x = Fraction(x)
    if x < 0:
        cert = _atan_integral_unit(-x, bits, guard)
        return AtanIntegralCertificate(x, cert.order, -cert.polynomial, cert.remainder_bound, -cert.upper, -cert.lower)
    if x > 1:
        raise ValueError('unit atan validator requires |x| <= 1')
    tgt = _target(bits, guard)
    order = 0
    while True:
        cert = _atan_integral_positive_at_order(x, order)
        if cert.upper - cert.lower <= tgt:
            return cert
        order += 1
        if order > max(16384, bits * 16 + 1024):
            raise ArithmeticError('atan integral validator failed to converge')


@lru_cache(maxsize=128)
def pi_integral_certificate(bits: int = 128, guard: int = 20) -> PiIntegralCertificate:
    """Independent pi enclosure from pi=4*(atan(1/2)+atan(1/3))."""
    a = _atan_integral_unit(Fraction(1, 2), bits + 4, guard)
    b = _atan_integral_unit(Fraction(1, 3), bits + 4, guard)
    return PiIntegralCertificate(a, b, 4*(a.lower+b.lower), 4*(a.upper+b.upper))


def verify_atan_integral_certificate(cert: AtanIntegralCertificate) -> bool:
    try:
        if cert.x < 0:
            pos = _atan_integral_positive_at_order(-cert.x, cert.order)
            expected = AtanIntegralCertificate(cert.x, pos.order, -pos.polynomial, pos.remainder_bound, -pos.upper, -pos.lower)
        else:
            expected = _atan_integral_positive_at_order(cert.x, cert.order)
    except (ValueError, ZeroDivisionError):
        return False
    return cert == expected


def verify_pi_integral_certificate(cert: PiIntegralCertificate) -> bool:
    if cert.atan_half.x != Fraction(1,2) or cert.atan_third.x != Fraction(1,3):
        return False
    if not verify_atan_integral_certificate(cert.atan_half) or not verify_atan_integral_certificate(cert.atan_third):
        return False
    return (
        cert.lower == 4*(cert.atan_half.lower + cert.atan_third.lower)
        and cert.upper == 4*(cert.atan_half.upper + cert.atan_third.upper)
        and cert.lower <= cert.upper
    )


@lru_cache(maxsize=512)
def atan_integral_certificate(x: Fraction | int, bits: int = 128, guard: int = 20) -> tuple[Fraction, Fraction]:
    """Independent atan enclosure for any rational x.

    The direct integral certificate is used only for |x|<=1/2, where its
    finite geometric remainder contracts rapidly. Larger arguments are reduced
    by atan addition/reciprocal identities and the independent pi certificate.
    """
    x = Fraction(x)
    if x < 0:
        lo, hi = atan_integral_certificate(-x, bits, guard)
        return -hi, -lo
    if x <= Fraction(1, 2):
        c = _atan_integral_unit(x, bits, guard)
        return c.lower, c.upper

    p = pi_integral_certificate(bits + 8, guard)
    if x <= 1:
        # atan(x) = pi/4 + atan((x-1)/(x+1)); transformed |t| <= 1/3.
        t = (x - 1) / (x + 1)
        tlo, thi = atan_integral_certificate(t, bits + 8, guard)
        return p.lower/4 + tlo, p.upper/4 + thi

    alo, ahi = atan_integral_certificate(1/x, bits + 8, guard)
    return p.lower/2 - ahi, p.upper/2 - alo


def _sin_lagrange_at_terms(x: Fraction, terms: int) -> TaylorLagrangeCertificate:
    """Unreduced Taylor-Lagrange enclosure for sin(x)."""
    x = Fraction(x)
    if terms < 1:
        raise ValueError('terms must be positive')
    term = x
    poly = term
    for j in range(1, terms):
        term = -term*x*x / ((2*j)*(2*j+1))
        poly += term
    # Treat the polynomial as the Taylor polynomial through degree 2*terms.
    # The even coefficient at degree 2*terms is zero. Lagrange remainder:
    # |R| <= |x|^(2*terms+1)/(2*terms+1)!.
    degree_plus_one = 2*terms + 1
    fact = 1
    for n in range(2, degree_plus_one + 1):
        fact *= n
    err = abs(x) ** degree_plus_one / fact
    return TaylorLagrangeCertificate('sin_lagrange', x, terms, poly, err, poly-err, poly+err)


@lru_cache(maxsize=512)
def sin_lagrange_certificate(x: Fraction | int, bits: int = 128, guard: int = 20) -> TaylorLagrangeCertificate:
    x = Fraction(x)
    tgt = _target(bits, guard)
    terms = 1
    while True:
        cert = _sin_lagrange_at_terms(x, terms)
        if 2*cert.remainder_bound <= tgt:
            return cert
        terms += 1
        if terms > max(32768, bits * 16 + 4096 + 4*abs(x.numerator // x.denominator)):
            raise ArithmeticError('sin Lagrange validator failed to converge')


def _cos_lagrange_at_terms(x: Fraction, terms: int) -> TaylorLagrangeCertificate:
    """Unreduced Taylor-Lagrange enclosure for cos(x)."""
    x = Fraction(x)
    if terms < 1:
        raise ValueError('terms must be positive')
    term = Fraction(1)
    poly = term
    for j in range(1, terms):
        term = -term*x*x / ((2*j-1)*(2*j))
        poly += term
    # Polynomial includes degree 2*(terms-1); include the zero odd coefficient
    # at degree 2*terms-1, so Lagrange remainder starts at degree 2*terms.
    degree_plus_one = 2*terms
    fact = 1
    for n in range(2, degree_plus_one + 1):
        fact *= n
    err = abs(x) ** degree_plus_one / fact
    return TaylorLagrangeCertificate('cos_lagrange', x, terms, poly, err, poly-err, poly+err)


@lru_cache(maxsize=512)
def cos_lagrange_certificate(x: Fraction | int, bits: int = 128, guard: int = 20) -> TaylorLagrangeCertificate:
    x = Fraction(x)
    tgt = _target(bits, guard)
    terms = 1
    while True:
        cert = _cos_lagrange_at_terms(x, terms)
        if 2*cert.remainder_bound <= tgt:
            return cert
        terms += 1
        if terms > max(32768, bits * 16 + 4096 + 4*abs(x.numerator // x.denominator)):
            raise ArithmeticError('cos Lagrange validator failed to converge')


def verify_taylor_lagrange_certificate(cert: TaylorLagrangeCertificate) -> bool:
    try:
        if cert.kind == 'sin_lagrange':
            return cert == _sin_lagrange_at_terms(cert.x, cert.terms)
        if cert.kind == 'cos_lagrange':
            return cert == _cos_lagrange_at_terms(cert.x, cert.terms)
    except (ValueError, ZeroDivisionError):
        return False
    return False


def validate_primary_pi(bits: int = 128, guard: int = 24):
    from .core import pi_interval
    primary = pi_interval(bits)
    cert = pi_integral_certificate(bits, guard)
    ok = verify_pi_integral_certificate(cert) and primary.lower <= cert.lower and cert.upper <= primary.upper
    return ok, cert


def validate_primary_sin_point(x: Fraction | int, bits: int = 128, guard: int = 24):
    from .core import Interval
    x = Fraction(x)
    primary = Interval.point(x, bits).sin()
    cert = sin_lagrange_certificate(x, bits, guard)
    ok = verify_taylor_lagrange_certificate(cert) and primary.lower <= cert.lower and cert.upper <= primary.upper
    return ok, cert


def validate_primary_cos_point(x: Fraction | int, bits: int = 128, guard: int = 24):
    from .core import Interval
    x = Fraction(x)
    primary = Interval.point(x, bits).cos()
    cert = cos_lagrange_certificate(x, bits, guard)
    ok = verify_taylor_lagrange_certificate(cert) and primary.lower <= cert.lower and cert.upper <= primary.upper
    return ok, cert


def validate_primary_atan_point(x: Fraction | int, bits: int = 128, guard: int = 24):
    from .core import Interval
    x = Fraction(x)
    primary = Interval.point(x, bits).atan()
    lo, hi = atan_integral_certificate(x, bits, guard)
    return primary.lower <= lo and hi <= primary.upper, (lo, hi)


def _independent_exp_pair(x: Fraction, bits: int, guard: int) -> tuple[ExpCertificate, ExpCertificate]:
    p = exp_certificate(x, bits, guard)
    m = exp_certificate(-x, bits, guard)
    if not verify_exp_certificate(p) or not verify_exp_certificate(m):
        raise AssertionError('independent exp certificate failed verification')
    return p, m


def validate_primary_sinh_point(x: Fraction | int, bits: int = 128, guard: int = 24):
    from .core import Interval
    x = Fraction(x)
    p, m = _independent_exp_pair(x, bits + 8, guard)
    lo, hi = (p.lower-m.upper)/2, (p.upper-m.lower)/2
    primary = Interval.point(x, bits).sinh()
    return primary.lower <= lo and hi <= primary.upper, (lo, hi)


def validate_primary_cosh_point(x: Fraction | int, bits: int = 128, guard: int = 24):
    from .core import Interval
    x = Fraction(x)
    p, m = _independent_exp_pair(x, bits + 8, guard)
    lo, hi = (p.lower+m.lower)/2, (p.upper+m.upper)/2
    primary = Interval.point(x, bits).cosh()
    return primary.lower <= lo and hi <= primary.upper, (lo, hi)


def validate_primary_tanh_point(x: Fraction | int, bits: int = 128, guard: int = 24):
    from .core import Interval
    x = Fraction(x)
    e = exp_certificate(2*x, bits + 8, guard)
    if not verify_exp_certificate(e):
        return False, (Fraction(0), Fraction(0))
    lo = (e.lower-1)/(e.lower+1)
    hi = (e.upper-1)/(e.upper+1)
    primary = Interval.point(x, bits).tanh()
    return primary.lower <= lo and hi <= primary.upper, (lo, hi)


__all__ = [
    'AtanIntegralCertificate', 'PiIntegralCertificate', 'TaylorLagrangeCertificate',
    'pi_integral_certificate', 'verify_pi_integral_certificate',
    'atan_integral_certificate',
    'sin_lagrange_certificate', 'cos_lagrange_certificate',
    'verify_taylor_lagrange_certificate',
    'validate_primary_pi', 'validate_primary_sin_point', 'validate_primary_cos_point',
    'validate_primary_atan_point', 'validate_primary_sinh_point',
    'validate_primary_cosh_point', 'validate_primary_tanh_point',
]
