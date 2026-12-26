"""Certified exact-polynomial root clusters and multiplicities.

The numerical root guesses in this module are *heuristics only*.  Certification
is supplied independently by exact square-free decomposition over Q and a local
Rouche inequality evaluated with the package's complex interval arithmetic.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import cos, sin, tau, factorial

from .complex import ComplexBall
from .polynomial import Polynomial, _qtrim, _qderivative, _qgcd, _qdivmod


def _monic(p):
    p = _qtrim(p)
    if len(p) == 1 and p[0] == 0:
        return p
    lead = p[-1]
    return [c / lead for c in p]


def _is_one(p):
    p = _qtrim(p)
    return len(p) == 1 and p[0] == 1


def _exact_div(a, b):
    q, r = _qdivmod(a, b)
    if any(r):
        raise ArithmeticError("non-exact polynomial division in square-free decomposition")
    return _qtrim(q)


def square_free_decomposition(coeffs):
    """Exact characteristic-zero square-free decomposition over Q.

    Returns ``[(factor_coefficients, multiplicity), ...]``.  Each factor is
    monic, square-free, pairwise coprime with the others, and coefficients are
    exact :class:`fractions.Fraction` objects.  Their product with the reported
    multiplicities equals the monic input polynomial.
    """
    f = _monic(coeffs)
    if len(f) <= 1:
        return []
    fp = _qderivative(f)
    g = _qgcd(f, fp)
    w = _exact_div(f, g)
    i = 1
    out = []
    while not _is_one(w):
        y = _qgcd(w, g)
        z = _exact_div(w, y)
        if not _is_one(z):
            out.append((_monic(z), i))
        w = y
        g = _exact_div(g, y)
        i += 1
    # In characteristic zero no inseparable remainder should remain.
    if not _is_one(g):
        raise ArithmeticError("unexpected inseparable remainder over Q")
    return out


def _poly_eval_float(coeffs, z):
    y = 0j
    for c in reversed(coeffs):
        y = y * z + complex(float(c))
    return y


def _cauchy_radius(coeffs):
    p = _monic(coeffs)
    if len(p) <= 1:
        return 0.0
    return 1.0 + max((abs(float(c)) for c in p[:-1]), default=0.0)


def _durand_kerner(coeffs, max_iter=2000, tol=1e-14):
    """Return floating root guesses.  No correctness claim is attached to them."""
    p = _monic(coeffs)
    n = len(p) - 1
    if n <= 0:
        return []
    if n == 1:
        return [complex(float(-p[0]))]
    R = max(1.0, _cauchy_radius(p))
    roots = [R * complex(cos(tau * (k + 0.37) / n), sin(tau * (k + 0.37) / n)) for k in range(n)]
    for _ in range(max_iter):
        max_delta = 0.0
        new = roots[:]
        for i, zi in enumerate(roots):
            den = 1 + 0j
            for j, zj in enumerate(roots):
                if i != j:
                    den *= zi - zj
            if den == 0:
                zi += complex(1e-12 * (i + 1), -1e-12 * (i + 2))
                den = 1 + 0j
                for j, zj in enumerate(roots):
                    if i != j:
                        den *= zi - zj
            delta = _poly_eval_float(p, zi) / den
            new[i] = zi - delta
            max_delta = max(max_delta, abs(delta))
        roots = new
        if max_delta <= tol:
            break
    return roots


def _frac_float(x: float) -> Fraction:
    # Decimal repr of a Python float is round-trip exact and gives a compact
    # rational candidate.  It is not trusted for proof; interval arithmetic is.
    return Fraction(repr(float(x)))


@dataclass(frozen=True, slots=True)
class RootDiskCertificate:
    center: ComplexBall
    radius: Fraction
    multiplicity: int
    factor_coeffs: tuple[Fraction, ...]
    linear_boundary_lower: Fraction
    taylor_remainder_upper: Fraction

    def contains(self, real, imag=0):
        x = Fraction(real); y = Fraction(imag)
        cx = self.center.real.lower; cy = self.center.imag.lower
        return (x-cx)*(x-cx) + (y-cy)*(y-cy) <= self.radius*self.radius


def certify_simple_root_disk(coeffs, center, radius, *, bits=96, multiplicity=1):
    """Certify exactly one root of a square-free exact polynomial in a disk.

    For ``h=z-c`` on ``|h|=r`` we compare the exact Taylor polynomial with its
    affine part.  If

        |p'(c)| r - |p(c)| > sum_{k>=2} |p^(k)(c)| r^k/k!,

    and the affine zero lies inside the disk, Rouche's theorem proves that the
    polynomial has exactly one zero in the disk.  All displayed quantities are
    enclosed using certified complex interval arithmetic.
    """
    p = _monic(coeffs)
    if len(p) <= 1:
        raise ValueError("constant polynomial has no isolated root")
    r = Fraction(radius)
    if r <= 0:
        raise ValueError("radius must be positive")
    if isinstance(center, ComplexBall):
        C = center.rescale(bits) if center.bits != bits else center
        if C.real.lower != C.real.upper or C.imag.lower != C.imag.upper:
            raise ValueError("center must be a point")
    elif isinstance(center, complex):
        C = ComplexBall.point(_frac_float(center.real), _frac_float(center.imag), bits)
    elif isinstance(center, tuple) and len(center) == 2:
        C = ComplexBall.point(center[0], center[1], bits)
    else:
        C = ComplexBall.point(center, 0, bits)

    P = Polynomial(p, bits=bits, complex_=True)
    f0 = P(C)
    f1 = P.derivative()(C)
    d1_lo = f1.abs().lower
    if d1_lo <= 0:
        raise ArithmeticError("p'(center) is not certifiably nonzero")
    affine_lower = d1_lo * r - f0.abs().upper
    if affine_lower <= 0:
        raise ArithmeticError("affine part is not certified nonzero on disk boundary")
    rem = Fraction(0)
    for k in range(2, P.degree + 1):
        dk = P.derivative(k)(C).abs().upper
        rem += dk * (r ** k) / factorial(k)
    if affine_lower <= rem:
        raise ArithmeticError("Rouche inequality is not certified")
    linear_zero = C - f0 / f1
    if (linear_zero - C).abs().upper >= r:
        raise ArithmeticError("affine zero is not certified inside disk")
    return RootDiskCertificate(C, r, int(multiplicity), tuple(p), affine_lower, rem)


def _disk_disjoint(a: RootDiskCertificate, b: RootDiskCertificate) -> bool:
    ax, ay = a.center.real.lower, a.center.imag.lower
    bx, by = b.center.real.lower, b.center.imag.lower
    dx, dy = ax-bx, ay-by
    return dx*dx + dy*dy > (a.radius+b.radius)**2


def isolate_exact_polynomial_root_clusters(coeffs, *, bits=96, max_iter=2000):
    """Globally certify all roots and algebraic multiplicities of a Q-polynomial.

    Exact square-free decomposition proves multiplicities.  Durand-Kerner is
    used only to propose centers.  Each simple root of each square-free factor
    must then pass an independent local Rouche certificate.  Certification is
    accepted only when the number of pairwise-disjoint disks equals the factor
    degree, which accounts for every root by the fundamental theorem of algebra.
    """
    decomp = square_free_decomposition(coeffs)
    all_certs = []
    for factor, mult in decomp:
        degree = len(factor)-1
        guesses = _durand_kerner(factor, max_iter=max_iter)
        if len(guesses) != degree:
            raise ArithmeticError("heuristic root generator returned wrong count")
        certs = []
        for i, z in enumerate(guesses):
            sep = min((abs(z-w) for j,w in enumerate(guesses) if j != i), default=max(1.0,abs(z)))
            scale = max(1.0, abs(z))
            max_r = max(1e-8*scale, sep/5 if degree > 1 else max(1.0,scale)/4)
            start = min(max_r, 1e-8*scale)
            success = None
            r = start
            for _ in range(36):
                try:
                    success = certify_simple_root_disk(factor, z, Fraction(repr(r)), bits=bits, multiplicity=mult)
                    break
                except ArithmeticError:
                    r *= 2.0
                    if r > max_r:
                        break
            if success is None:
                # Retry from a slightly improved heuristic solve before giving up.
                guesses2 = _durand_kerner(factor, max_iter=max_iter*2, tol=1e-15)
                z2 = guesses2[i]
                sep2 = min((abs(z2-w) for j,w in enumerate(guesses2) if j != i), default=max(1.0,abs(z2)))
                max_r2 = max(1e-8*max(1.0,abs(z2)), sep2/5 if degree > 1 else max(1.0,abs(z2))/4)
                r = min(max_r2, 1e-7*max(1.0,abs(z2)))
                for _ in range(36):
                    try:
                        success = certify_simple_root_disk(factor, z2, Fraction(repr(r)), bits=bits, multiplicity=mult)
                        break
                    except ArithmeticError:
                        r *= 2.0
                        if r > max_r2:
                            break
            if success is None:
                raise ArithmeticError(f"failed to certify root {i} of square-free factor")
            certs.append(success)
        if len(certs) != degree:
            raise ArithmeticError("not all factor roots were certified")
        for i in range(len(certs)):
            for j in range(i):
                if not _disk_disjoint(certs[i], certs[j]):
                    raise ArithmeticError("certified root disks are not pairwise disjoint")
        all_certs.extend(certs)
    # Distinct square-free factors are coprime, but their disks are also required
    # to be disjoint so the returned cluster list is geometrically unambiguous.
    for i in range(len(all_certs)):
        for j in range(i):
            if not _disk_disjoint(all_certs[i], all_certs[j]):
                raise ArithmeticError("root disks from different multiplicity factors overlap")
    return tuple(sorted(all_certs, key=lambda c:(c.center.real.lower,c.center.imag.lower,c.multiplicity)))


__all__ = [
    "square_free_decomposition", "RootDiskCertificate", "certify_simple_root_disk",
    "isolate_exact_polynomial_root_clusters",
]
