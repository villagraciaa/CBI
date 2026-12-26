"""Independent exact-rational validators for transcendental enclosures.

This module deliberately does *not* use the primary exp/log remainder formulas
from :mod:`certified_intervals.core`.

Independent methods used here:

* exp(x): Taylor polynomial after binary argument reduction, with a
  Taylor-Lagrange remainder bounded by exp(|t|) <= 1/(1-|t|) for |t| < 1.
  The reduced enclosure is then propagated by exact repeated squaring.
* log(x): exact-rational Taylor-model quadrature of integral_1^x dt/t.
  Each segment integrates the finite geometric expansion of 1/(c+u) exactly
  and bounds the rational remainder over the whole segment.
* atanh(x): the identity 0.5 * (log(1+x) - log(1-x)), using the independent
  log integrator above.

All arithmetic in this module uses Python int and fractions.Fraction only.
No binary floating point, MPFR, FLINT, Arb, or the primary transcendental
implementations are used to construct the validation bounds.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any
from functools import lru_cache
import json


def _pow2(k: int) -> Fraction:
    if k >= 0:
        return Fraction(1 << k, 1)
    return Fraction(1, 1 << (-k))


def _target_width(bits: int, guard: int = 12) -> Fraction:
    if bits < 1:
        raise ValueError("bits must be positive")
    return Fraction(1, 1 << (bits + guard))


def _mul_interval_scalar(lo: Fraction, hi: Fraction, k: int) -> tuple[Fraction, Fraction]:
    if k >= 0:
        return k * lo, k * hi
    return k * hi, k * lo


@dataclass(frozen=True, slots=True)
class ExpCertificate:
    x: Fraction
    reduced: Fraction
    squarings: int
    order: int
    polynomial: Fraction
    remainder_bound: Fraction
    reduced_lower: Fraction
    reduced_upper: Fraction
    lower: Fraction
    upper: Fraction

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": "exp_lagrange",
            "x": _frac_pair(self.x),
            "reduced": _frac_pair(self.reduced),
            "squarings": self.squarings,
            "order": self.order,
            "polynomial": _frac_pair(self.polynomial),
            "remainder_bound": _frac_pair(self.remainder_bound),
            "reduced_lower": _frac_pair(self.reduced_lower),
            "reduced_upper": _frac_pair(self.reduced_upper),
            "lower": _frac_pair(self.lower),
            "upper": _frac_pair(self.upper),
        }


@dataclass(frozen=True, slots=True)
class ReciprocalIntegralSegment:
    a: Fraction
    b: Fraction
    center: Fraction
    radius: Fraction
    order: int
    polynomial_integral: Fraction
    remainder_bound: Fraction
    lower: Fraction
    upper: Fraction

    def as_dict(self) -> dict[str, Any]:
        return {
            "a": _frac_pair(self.a),
            "b": _frac_pair(self.b),
            "center": _frac_pair(self.center),
            "radius": _frac_pair(self.radius),
            "order": self.order,
            "polynomial_integral": _frac_pair(self.polynomial_integral),
            "remainder_bound": _frac_pair(self.remainder_bound),
            "lower": _frac_pair(self.lower),
            "upper": _frac_pair(self.upper),
        }


@dataclass(frozen=True, slots=True)
class LogCertificate:
    x: Fraction
    exponent2: int
    mantissa: Fraction
    ln2_segment: ReciprocalIntegralSegment
    mantissa_segment: ReciprocalIntegralSegment | None
    lower: Fraction
    upper: Fraction

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": "log_integral_taylor_model",
            "x": _frac_pair(self.x),
            "exponent2": self.exponent2,
            "mantissa": _frac_pair(self.mantissa),
            "ln2_segment": self.ln2_segment.as_dict(),
            "mantissa_segment": None if self.mantissa_segment is None else self.mantissa_segment.as_dict(),
            "lower": _frac_pair(self.lower),
            "upper": _frac_pair(self.upper),
        }


@dataclass(frozen=True, slots=True)
class AtanhCertificate:
    x: Fraction
    log_plus: LogCertificate
    log_minus: LogCertificate
    lower: Fraction
    upper: Fraction

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": "atanh_via_integral_logs",
            "x": _frac_pair(self.x),
            "log_plus": self.log_plus.as_dict(),
            "log_minus": self.log_minus.as_dict(),
            "lower": _frac_pair(self.lower),
            "upper": _frac_pair(self.upper),
        }


def _frac_pair(x: Fraction) -> tuple[int, int]:
    return x.numerator, x.denominator


def _exp_reduced_certificate(t: Fraction, order: int) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Return polynomial, error, lower, upper for exp(t), |t| < 1.

    Taylor-Lagrange theorem gives
        R_n = exp(xi) * t**(n+1)/(n+1)!
    for xi between 0 and t.  Since exp(xi) <= exp(|t|) and, for
    0 <= u < 1, exp(u) <= sum_{j>=0} u**j = 1/(1-u),
        |R_n| <= |t|**(n+1) / ((n+1)! * (1-|t|)).

    The sign of R_n is the sign of t**(n+1), because exp(xi) > 0.
    """
    if order < 0:
        raise ValueError("order must be nonnegative")
    u = abs(t)
    if u >= 1:
        raise ValueError("reduced argument must satisfy |t| < 1")

    term = Fraction(1)
    poly = Fraction(1)
    for j in range(1, order + 1):
        term = term * t / j
        poly += term

    next_power_over_fact = abs(term * t / (order + 1)) if order >= 0 else u
    error = next_power_over_fact / (1 - u)

    # Lagrange remainder is one-sided because exp(xi)>0.
    if t >= 0 or (order + 1) % 2 == 0:
        lo, hi = poly, poly + error
    else:
        lo, hi = poly - error, poly
    return poly, error, lo, hi


def exp_certificate(x: Fraction | int, bits: int = 128, guard: int = 16) -> ExpCertificate:
    """Construct an independent exact-rational enclosure certificate for exp(x)."""
    x = Fraction(x)
    if bits < 1:
        raise ValueError("bits must be positive")

    # Keep |t| <= 1/8.  This gives rapid convergence and a simple derivative bound.
    k = 0
    t = x
    while abs(t) > Fraction(1, 8):
        t /= 2
        k += 1

    target = _target_width(bits, guard)
    order = 0
    while True:
        poly, err, lo, hi = _exp_reduced_certificate(t, order)
        flo, fhi = lo, hi
        for _ in range(k):
            # exp(t) > 0.  A negative lower bound at very low order is harmless
            # for correctness, but clamp to zero before squaring to preserve a
            # valid monotone square enclosure.
            if flo < 0:
                flo = Fraction(0)
            flo, fhi = flo * flo, fhi * fhi
        if fhi - flo <= target:
            return ExpCertificate(x, t, k, order, poly, err, lo, hi, flo, fhi)
        order += 1
        if order > max(4096, bits * 8 + 256):
            raise ArithmeticError("exp validator failed to converge")


def verify_exp_certificate(cert: ExpCertificate) -> bool:
    if cert.squarings < 0 or cert.order < 0:
        return False
    if cert.reduced != cert.x / (1 << cert.squarings):
        return False
    if abs(cert.reduced) > Fraction(1, 8):
        return False
    poly, err, lo, hi = _exp_reduced_certificate(cert.reduced, cert.order)
    if (poly, err, lo, hi) != (
        cert.polynomial,
        cert.remainder_bound,
        cert.reduced_lower,
        cert.reduced_upper,
    ):
        return False
    flo, fhi = lo, hi
    for _ in range(cert.squarings):
        if flo < 0:
            flo = Fraction(0)
        flo, fhi = flo * flo, fhi * fhi
    return flo == cert.lower and fhi == cert.upper and flo <= fhi


def _reciprocal_segment_at_order(a: Fraction, b: Fraction, order: int) -> ReciprocalIntegralSegment:
    """Enclose integral_a^b dt/t for 0 < a <= b with a Taylor model.

    Set t = c + u, |u| <= h.  The finite identity

      1/(c+u) = sum_{j=0}^m (-u)^j/c^(j+1)
                + (-u)^(m+1)/(c^(m+1)(c+u))

    is exact.  The polynomial part is integrated exactly.  Since c-h=a>0,

      |R(u)| <= |u|^(m+1)/(c^(m+1)(c-h)),

    and integrating that bound over [-h,h] yields an exact rational error.
    """
    a, b = Fraction(a), Fraction(b)
    if not (0 < a <= b):
        raise ValueError("segment requires 0 < a <= b")
    if order < 0:
        raise ValueError("order must be nonnegative")
    if a == b:
        z = Fraction(0)
        return ReciprocalIntegralSegment(a, b, a, z, order, z, z, z, z)

    c = (a + b) / 2
    h = (b - a) / 2

    q = h / c
    q2 = q * q
    power = q
    poly_int = Fraction(0)
    # Odd powers integrate to zero on [-h,h].  Use a recurrence rather than
    # repeated exponentiation; this is materially faster at high precision.
    for j in range(0, order + 1, 2):
        poly_int += 2 * power / (j + 1)
        power *= q2

    # Exact integral bound for the finite geometric remainder.
    error = 2 * h * q ** (order + 1) / ((order + 2) * (c - h))
    return ReciprocalIntegralSegment(
        a=a,
        b=b,
        center=c,
        radius=h,
        order=order,
        polynomial_integral=poly_int,
        remainder_bound=error,
        lower=poly_int - error,
        upper=poly_int + error,
    )


def reciprocal_integral_segment(
    a: Fraction | int,
    b: Fraction | int,
    bits: int = 128,
    guard: int = 16,
) -> ReciprocalIntegralSegment:
    """Adaptive exact-rational Taylor-model enclosure of integral_a^b dt/t."""
    a, b = Fraction(a), Fraction(b)
    target = _target_width(bits, guard)
    if a == b:
        return _reciprocal_segment_at_order(a, b, 0)

    c = (a + b) / 2
    h = (b - a) / 2
    q = h / c
    q2 = q * q
    order = 0
    qpow = q  # q**(order+1), with order even.
    while True:
        error = 2 * h * qpow / ((order + 2) * (c - h))
        if 2 * error <= target:
            return _reciprocal_segment_at_order(a, b, order)
        order += 2
        qpow *= q2
        if order > max(8192, bits * 8 + 512):
            raise ArithmeticError("log integral validator failed to converge")


def verify_reciprocal_segment(seg: ReciprocalIntegralSegment) -> bool:
    try:
        expected = _reciprocal_segment_at_order(seg.a, seg.b, seg.order)
    except (ValueError, ZeroDivisionError):
        return False
    return expected == seg


def _normalize_binary(x: Fraction) -> tuple[int, Fraction]:
    """Return k,y with x = y*2**k and 1 <= y < 2, using integer arithmetic."""
    if x <= 0:
        raise ValueError("x must be positive")
    k = x.numerator.bit_length() - x.denominator.bit_length()
    y = x / _pow2(k)
    if y < 1:
        k -= 1
        y *= 2
    elif y >= 2:
        k += 1
        y /= 2
    assert 1 <= y < 2
    return k, y


def log_certificate(x: Fraction | int, bits: int = 128, guard: int = 16) -> LogCertificate:
    """Construct an independent exact-rational enclosure certificate for log(x)."""
    x = Fraction(x)
    if x <= 0:
        raise ValueError("log requires x > 0")
    k, y = _normalize_binary(x)

    # The ln(2) error is multiplied by |k|.  Request sufficient extra bits so
    # that this amplification remains below the final target.
    k_guard = abs(k).bit_length() if k else 0
    ln2 = reciprocal_integral_segment(Fraction(1), Fraction(2), bits + k_guard + 4, guard)
    yseg = None if y == 1 else reciprocal_integral_segment(Fraction(1), y, bits + 4, guard)

    klo, khi = _mul_interval_scalar(ln2.lower, ln2.upper, k)
    if yseg is None:
        lo, hi = klo, khi
    else:
        lo, hi = klo + yseg.lower, khi + yseg.upper
    return LogCertificate(x, k, y, ln2, yseg, lo, hi)


def verify_log_certificate(cert: LogCertificate) -> bool:
    if cert.x <= 0:
        return False
    try:
        k, y = _normalize_binary(cert.x)
    except ValueError:
        return False
    if k != cert.exponent2 or y != cert.mantissa:
        return False
    if cert.ln2_segment.a != 1 or cert.ln2_segment.b != 2:
        return False
    if not verify_reciprocal_segment(cert.ln2_segment):
        return False
    if y == 1:
        if cert.mantissa_segment is not None:
            return False
        ylo = yhi = Fraction(0)
    else:
        seg = cert.mantissa_segment
        if seg is None or seg.a != 1 or seg.b != y or not verify_reciprocal_segment(seg):
            return False
        ylo, yhi = seg.lower, seg.upper
    klo, khi = _mul_interval_scalar(cert.ln2_segment.lower, cert.ln2_segment.upper, k)
    return cert.lower == klo + ylo and cert.upper == khi + yhi and cert.lower <= cert.upper


def atanh_certificate(x: Fraction | int, bits: int = 128, guard: int = 16) -> AtanhCertificate:
    """Independent enclosure for atanh(x), |x|<1, via two log integrals."""
    x = Fraction(x)
    if not (-1 < x < 1):
        raise ValueError("atanh requires |x| < 1")
    plus = log_certificate(1 + x, bits + 3, guard)
    minus = log_certificate(1 - x, bits + 3, guard)
    lo = (plus.lower - minus.upper) / 2
    hi = (plus.upper - minus.lower) / 2
    return AtanhCertificate(x, plus, minus, lo, hi)


def verify_atanh_certificate(cert: AtanhCertificate) -> bool:
    if not (-1 < cert.x < 1):
        return False
    if cert.log_plus.x != 1 + cert.x or cert.log_minus.x != 1 - cert.x:
        return False
    if not verify_log_certificate(cert.log_plus) or not verify_log_certificate(cert.log_minus):
        return False
    lo = (cert.log_plus.lower - cert.log_minus.upper) / 2
    hi = (cert.log_plus.upper - cert.log_minus.lower) / 2
    return cert.lower == lo and cert.upper == hi and lo <= hi


def _pair_frac(value) -> Fraction:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("fraction must be [numerator, denominator]")
    n, d = value
    if isinstance(n, bool) or isinstance(d, bool) or not isinstance(n, int) or not isinstance(d, int) or d == 0:
        raise ValueError("invalid rational pair")
    return Fraction(n, d)


def _segment_from_dict(d: dict[str, Any]) -> ReciprocalIntegralSegment:
    return ReciprocalIntegralSegment(
        a=_pair_frac(d["a"]),
        b=_pair_frac(d["b"]),
        center=_pair_frac(d["center"]),
        radius=_pair_frac(d["radius"]),
        order=int(d["order"]),
        polynomial_integral=_pair_frac(d["polynomial_integral"]),
        remainder_bound=_pair_frac(d["remainder_bound"]),
        lower=_pair_frac(d["lower"]),
        upper=_pair_frac(d["upper"]),
    )


def certificate_from_dict(d: dict[str, Any]):
    """Reconstruct a certificate from its JSON-safe dictionary form."""
    kind = d.get("kind")
    if kind == "exp_lagrange":
        return ExpCertificate(
            x=_pair_frac(d["x"]),
            reduced=_pair_frac(d["reduced"]),
            squarings=int(d["squarings"]),
            order=int(d["order"]),
            polynomial=_pair_frac(d["polynomial"]),
            remainder_bound=_pair_frac(d["remainder_bound"]),
            reduced_lower=_pair_frac(d["reduced_lower"]),
            reduced_upper=_pair_frac(d["reduced_upper"]),
            lower=_pair_frac(d["lower"]),
            upper=_pair_frac(d["upper"]),
        )
    if kind == "log_integral_taylor_model":
        ms = d.get("mantissa_segment")
        return LogCertificate(
            x=_pair_frac(d["x"]),
            exponent2=int(d["exponent2"]),
            mantissa=_pair_frac(d["mantissa"]),
            ln2_segment=_segment_from_dict(d["ln2_segment"]),
            mantissa_segment=None if ms is None else _segment_from_dict(ms),
            lower=_pair_frac(d["lower"]),
            upper=_pair_frac(d["upper"]),
        )
    if kind == "atanh_via_integral_logs":
        lp = certificate_from_dict(d["log_plus"])
        lm = certificate_from_dict(d["log_minus"])
        if not isinstance(lp, LogCertificate) or not isinstance(lm, LogCertificate):
            raise ValueError("atanh certificate requires log subcertificates")
        return AtanhCertificate(
            x=_pair_frac(d["x"]),
            log_plus=lp,
            log_minus=lm,
            lower=_pair_frac(d["lower"]),
            upper=_pair_frac(d["upper"]),
        )
    raise ValueError(f"unknown certificate kind: {kind!r}")


def certificate_to_json(cert, *, indent: int | None = 2) -> str:
    return json.dumps(cert.as_dict(), sort_keys=True, indent=indent)


def certificate_from_json(text: str):
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("certificate JSON root must be an object")
    return certificate_from_dict(value)


def verify_certificate(cert) -> bool:
    if isinstance(cert, ExpCertificate):
        return verify_exp_certificate(cert)
    if isinstance(cert, LogCertificate):
        return verify_log_certificate(cert)
    if isinstance(cert, AtanhCertificate):
        return verify_atanh_certificate(cert)
    return False


def validate_primary_exp(interval, guard: int = 20) -> tuple[bool, ExpCertificate, ExpCertificate]:
    """Prove the primary exp enclosure contains the exact monotone endpoint range."""
    primary = interval.exp()
    lo_cert = exp_certificate(interval.lower, interval.bits, guard)
    hi_cert = exp_certificate(interval.upper, interval.bits, guard)
    ok = (
        verify_exp_certificate(lo_cert)
        and verify_exp_certificate(hi_cert)
        and primary.lower <= lo_cert.lower
        and hi_cert.upper <= primary.upper
    )
    return ok, lo_cert, hi_cert


def validate_primary_log(interval, guard: int = 20) -> tuple[bool, LogCertificate, LogCertificate]:
    """Prove the primary log enclosure contains the exact monotone endpoint range."""
    if interval.lower <= 0:
        raise ValueError("log requires a strictly positive interval")
    primary = interval.log()
    lo_cert = log_certificate(interval.lower, interval.bits, guard)
    hi_cert = log_certificate(interval.upper, interval.bits, guard)
    ok = (
        verify_log_certificate(lo_cert)
        and verify_log_certificate(hi_cert)
        and primary.lower <= lo_cert.lower
        and hi_cert.upper <= primary.upper
    )
    return ok, lo_cert, hi_cert


def validate_primary_atanh(x: Fraction | int, bits: int = 128, guard: int = 32) -> tuple[bool, AtanhCertificate]:
    """Validate the primary internal atanh bound with the independent log-integral path.

    This imports the primary helper only for the final containment comparison;
    certificate construction and verification do not call it.
    """
    from .core import _atanh_bounds

    x = Fraction(x)
    if not (0 <= x <= Fraction(1, 3)):
        raise ValueError("primary atanh helper domain is 0 <= x <= 1/3")
    primary_lo, primary_hi = _atanh_bounds(x, bits)
    cert = atanh_certificate(x, bits, guard)
    ok = verify_atanh_certificate(cert) and primary_lo <= cert.lower and cert.upper <= primary_hi
    return ok, cert


__all__ = [
    "ExpCertificate",
    "ReciprocalIntegralSegment",
    "LogCertificate",
    "AtanhCertificate",
    "exp_certificate",
    "verify_exp_certificate",
    "reciprocal_integral_segment",
    "verify_reciprocal_segment",
    "log_certificate",
    "verify_log_certificate",
    "atanh_certificate",
    "verify_atanh_certificate",
    "validate_primary_exp",
    "validate_primary_log",
    "validate_primary_atanh",
    "certificate_from_dict",
    "certificate_to_json",
    "certificate_from_json",
    "verify_certificate",
]
