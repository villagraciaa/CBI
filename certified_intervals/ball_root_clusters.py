"""Certified root clusters for polynomials with inexact complex-ball coefficients.

The proof has two independent Rouché steps on a disk ``|z-c| = r``.

1. Let Q be the exact Gaussian-rational midpoint polynomial.  Expanding Q at c,
   one Taylor monomial ``b_m (z-c)^m`` must dominate all other Taylor terms.
   This proves that Q has exactly m zeros in the disk.
2. The coefficient-ball perturbation P-Q is bounded uniformly on the same
   circle.  If this perturbation is smaller than the certified lower bound for
   |Q| there, Rouché transfers the count to every polynomial represented by P.

Floating root approximations are used only to propose disk centers.  Every
accepted count is established with exact rational and certified interval bounds.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import factorial

from .core import Interval
from .complex import ComplexBall
from .polynomial import Polynomial
from ._exact_complex import (
    g, gpoly_square_free_decomposition, gpoly_durand_kerner,
)


def _as_complex_coeff(c, bits):
    if isinstance(c, ComplexBall):
        return c if c.bits == bits else c.rescale(bits)
    if isinstance(c, Interval):
        x = c if c.bits == bits else c.rescale(bits)
        return ComplexBall(x, Interval.point(0, bits))
    if isinstance(c, complex):
        return ComplexBall.point(c.real, c.imag, bits)
    return ComplexBall.point(c, 0, bits)


def _midpoint_pair(c):
    if isinstance(c, ComplexBall):
        return c.real.midpoint, c.imag.midpoint
    if isinstance(c, Interval):
        return c.midpoint, Fraction(0)
    if isinstance(c, complex):
        return Fraction(c.real), Fraction(c.imag)
    return Fraction(c), Fraction(0)


def _nearest_dyadic(x: Fraction, bits: int) -> Fraction:
    x = Fraction(x)
    s = 1 << bits
    q = x * s
    n = q.numerator // q.denominator
    rem = q - n
    if rem > Fraction(1, 2):
        n += 1
    return Fraction(n, s)


def _center_point(center, bits):
    """Return an exactly representable dyadic point at the requested precision."""
    if isinstance(center, ComplexBall):
        cr, ci = center.real.midpoint, center.imag.midpoint
    elif isinstance(center, complex):
        cr, ci = Fraction(center.real), Fraction(center.imag)
    elif isinstance(center, tuple) and len(center) == 2:
        cr, ci = Fraction(center[0]), Fraction(center[1])
    else:
        cr, ci = Fraction(center), Fraction(0)
    cr = _nearest_dyadic(cr, bits)
    ci = _nearest_dyadic(ci, bits)
    C = ComplexBall.point(cr, ci, bits)
    if C.real.lower != C.real.upper or C.imag.lower != C.imag.upper:
        raise ArithmeticError("internal dyadic center construction failed")
    return C


def _midpoint_polynomial(poly: Polynomial, bits: int):
    coeffs_g = [_midpoint_pair(c) for c in poly.coeffs]
    coeffs_cb = [ComplexBall.point(a, b, bits) for a, b in coeffs_g]
    if any(c.real.lower != c.real.upper or c.imag.lower != c.imag.upper for c in coeffs_cb):
        # Original fixed-grid midpoints need at most one extra binary digit.
        raise ArithmeticError("work precision is insufficient to represent coefficient midpoints exactly")
    return Polynomial(coeffs_cb, bits=bits, complex_=True), coeffs_g


def _rescaled_complex_polynomial(poly: Polynomial, bits: int):
    return Polynomial([_as_complex_coeff(c, bits) for c in poly.coeffs], bits=bits, complex_=True)


@dataclass(frozen=True, slots=True)
class BallPolynomialClusterCertificate:
    center: ComplexBall
    radius: Fraction
    count: int
    dominant_order: int
    dominant_term_lower: Fraction
    other_taylor_terms_upper: Fraction
    midpoint_boundary_lower: Fraction
    coefficient_perturbation_upper: Fraction
    degree: int

    @property
    def rouche_margin(self):
        return self.midpoint_boundary_lower - self.coefficient_perturbation_upper

    def rectangle(self):
        c = self.center; r = self.radius
        return ComplexBall.bounds(
            c.real.lower-r, c.real.upper+r,
            c.imag.lower-r, c.imag.upper+r,
            c.bits,
        )

    def contains(self, real, imag=0):
        x, y = Fraction(real), Fraction(imag)
        cx, cy = self.center.real.lower, self.center.imag.lower
        return (x-cx)*(x-cx)+(y-cy)*(y-cy) <= self.radius*self.radius


def certify_ball_polynomial_cluster(poly: Polynomial, center, radius, count: int, *, guard_bits=32):
    """Certify exactly ``count`` roots for every polynomial in coefficient balls.

    ``poly`` may have real interval or complex rectangular coefficients.  The
    leading coefficient need not be exact for a local certificate.  The disk
    center is rounded to a dyadic point at a guard precision and returned in the
    certificate, so the proof contour itself is exact.
    """
    if not isinstance(poly, Polynomial):
        raise TypeError("poly must be Polynomial")
    if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= poly.degree:
        raise ValueError("count must be an integer from 0 through degree")
    if count == 0:
        raise ValueError("use a positive root count for a cluster certificate")
    r = Fraction(radius)
    if r <= 0:
        raise ValueError("radius must be positive")
    bits = min(1_000_000, poly.bits + max(8, int(guard_bits)) + 2)
    P = _rescaled_complex_polynomial(poly, bits)
    Q, _ = _midpoint_polynomial(poly, bits)
    C = _center_point(center, bits)

    # Taylor coefficients b_k = Q^(k)(c) / k!.
    dominant_lo = Fraction(0)
    others_hi = Fraction(0)
    for k in range(Q.degree + 1):
        bk = Q.derivative(k)(C) / factorial(k)
        if k == count:
            dominant_lo = bk.abs().lower * (r ** k)
        else:
            others_hi += bk.abs().upper * (r ** k)
    if dominant_lo <= others_hi:
        raise ArithmeticError("midpoint Taylor term does not certify the requested root count")
    q_boundary_lo = dominant_lo - others_hi

    # Uniform coefficient perturbation bound on |z-c|=r using |z|<=|c|+r.
    R = C.abs().upper + r
    perturb = Fraction(0)
    for k, (pc, qc) in enumerate(zip(P.coeffs, Q.coeffs)):
        perturb += (pc - qc).abs().upper * (R ** k)
    if q_boundary_lo <= perturb:
        raise ArithmeticError("coefficient uncertainty is too large for Rouché transfer")

    return BallPolynomialClusterCertificate(
        C, r, count, count, dominant_lo, others_hi, q_boundary_lo, perturb, poly.degree
    )


def _disjoint(a: BallPolynomialClusterCertificate, b: BallPolynomialClusterCertificate):
    ax, ay = a.center.real.lower, a.center.imag.lower
    bx, by = b.center.real.lower, b.center.imag.lower
    dx, dy = ax-bx, ay-by
    return dx*dx + dy*dy > (a.radius+b.radius)**2


def isolate_ball_polynomial_root_clusters(poly: Polynomial, *, guard_bits=32, max_iter=4000):
    """Globally certify all root clusters of an inexact coefficient polynomial.

    The midpoint polynomial is decomposed exactly over Q(i) to obtain algebraic
    multiplicities.  Durand-Kerner gives only candidate centers for each
    square-free factor.  Every candidate then has to pass
    :func:`certify_ball_polynomial_cluster`.  The result is accepted only when
    the disks are pairwise disjoint, their certified counts sum to the degree,
    and the leading coefficient ball excludes zero, so every represented
    polynomial has the same finite degree and all of its roots are accounted for.
    """
    if not isinstance(poly, Polynomial):
        raise TypeError("poly must be Polynomial")
    if poly.degree <= 0:
        return tuple()
    bits = min(1_000_000, poly.bits + max(8, int(guard_bits)) + 2)
    P = _rescaled_complex_polynomial(poly, bits)
    if P.coeffs[-1].contains_zero():
        raise ArithmeticError("leading coefficient ball contains zero; global degree is not fixed")
    midpoint = [_midpoint_pair(c) for c in poly.coeffs]
    decomp = gpoly_square_free_decomposition(midpoint)

    candidates = []
    for factor, mult in decomp:
        roots = gpoly_durand_kerner(factor, max_iter=max_iter)
        if len(roots) != len(factor)-1:
            raise ArithmeticError("heuristic root initializer returned wrong count")
        for z in roots:
            candidates.append((z, int(mult)))
    if sum(m for _, m in candidates) != poly.degree:
        raise ArithmeticError("midpoint square-free decomposition did not account for degree")

    certs = []
    for idx, (z, mult) in enumerate(candidates):
        scale = max(1.0, abs(z))
        sep = min((abs(z-w) for j,(w,_) in enumerate(candidates) if j != idx), default=2.0*scale)
        max_r = max(2.0**-20 * scale, sep / 3.5)
        r = min(max_r, 2.0**-28 * scale)
        success = None
        # Grow the disk. This helps repeated roots and coefficient uncertainty;
        # the separation cap prevents merging with another midpoint cluster.
        for _ in range(52):
            try:
                success = certify_ball_polynomial_cluster(
                    poly, z, Fraction(repr(r)), mult, guard_bits=guard_bits
                )
                break
            except ArithmeticError:
                r *= 2.0
                if r > max_r:
                    break
        if success is None:
            raise ArithmeticError(f"failed to certify inexact root cluster {idx}")
        certs.append(success)

    for i in range(len(certs)):
        for j in range(i):
            if not _disjoint(certs[i], certs[j]):
                raise ArithmeticError("certified inexact root-cluster disks overlap")
    if sum(c.count for c in certs) != poly.degree:
        raise ArithmeticError("certified root counts do not sum to polynomial degree")
    return tuple(sorted(certs, key=lambda c:(c.center.real.lower,c.center.imag.lower,c.count)))


__all__ = [
    "BallPolynomialClusterCertificate",
    "certify_ball_polynomial_cluster",
    "isolate_ball_polynomial_root_clusters",
]


def isolate_ball_polynomial_root_clusters_agglomerated(poly: Polynomial, *, guard_bits=32, max_iter=4000):
    """Certify close/merged root clusters by deterministic agglomeration.

    This is a fallback for cases where one disk per midpoint root is too narrow
    under coefficient uncertainty.  Floating midpoint roots only propose groups.
    Each accepted group is recertified by `certify_ball_polynomial_cluster`, so
    no correctness claim depends on the heuristic clustering.
    """
    if not isinstance(poly,Polynomial):
        raise TypeError('poly must be Polynomial')
    if poly.degree<=0: return tuple()
    bits=min(1_000_000,poly.bits+max(8,int(guard_bits))+2)
    P=_rescaled_complex_polynomial(poly,bits)
    if P.coeffs[-1].contains_zero():
        raise ArithmeticError('leading coefficient ball contains zero; global degree is not fixed')
    midpoint=[_midpoint_pair(c) for c in poly.coeffs]
    decomp=gpoly_square_free_decomposition(midpoint)
    roots=[]
    for factor,mult in decomp:
        rr=gpoly_durand_kerner(factor,max_iter=max_iter)
        if len(rr)!=len(factor)-1:
            raise ArithmeticError('heuristic root initializer returned wrong count')
        roots.extend((z,int(mult)) for z in rr)
    if sum(m for _,m in roots)!=poly.degree:
        raise ArithmeticError('midpoint decomposition did not account for degree')
    groups=[[i] for i in range(len(roots))]

    def group_center(gp):
        w=sum(roots[i][1] for i in gp)
        return sum((roots[i][0]*roots[i][1] for i in gp),0j)/w

    def try_group(gp):
        c=group_center(gp); count=sum(roots[i][1] for i in gp)
        d=max((abs(roots[i][0]-c) for i in gp),default=0.0)
        scale=max(1.0,abs(c),d)
        start=max((2.0**-32)*scale,1.25*d)
        outside=[roots[i][0] for i in range(len(roots)) if i not in gp]
        cap=(0.46*min(abs(w-c) for w in outside)) if outside else max(start*2.0,2.0*scale)
        if cap<=start and outside:
            return None
        r=start
        for _ in range(64):
            if outside and r>=cap: r=cap
            try:
                return certify_ball_polynomial_cluster(poly,c,Fraction(repr(r)),count,guard_bits=guard_bits)
            except ArithmeticError:
                if outside and r>=cap: break
                r*=1.6
                if not outside:
                    cap*=1.6
        return None

    while True:
        certs=[try_group(gp) for gp in groups]
        all_ok=all(c is not None for c in certs)
        disjoint=all_ok and all(_disjoint(certs[i],certs[j]) for i in range(len(certs)) for j in range(i))
        if all_ok and disjoint and sum(c.count for c in certs)==poly.degree:
            return tuple(sorted(certs,key=lambda c:(c.center.real.lower,c.center.imag.lower,c.count)))
        if len(groups)==1:
            raise ArithmeticError('agglomerated root cluster could not be certified')
        # Merge the closest pair, prioritizing any group whose current proof
        # failed or overlaps another accepted disk.
        bad=set(i for i,c in enumerate(certs) if c is None)
        if all_ok and not disjoint:
            for i in range(len(certs)):
                for j in range(i):
                    if not _disjoint(certs[i],certs[j]): bad.update((i,j))
        best=None
        for i in range(len(groups)):
            for j in range(i):
                if bad and i not in bad and j not in bad: continue
                ci=group_center(groups[i]); cj=group_center(groups[j])
                key=(abs(ci-cj),j,i)
                if best is None or key<best[0]: best=(key,j,i)
        if best is None:
            # Should only occur if all proofs succeeded/disjoint, handled above.
            raise ArithmeticError('no agglomeration candidate available')
        _,j,i=best
        merged=sorted(groups[j]+groups[i])
        groups=[g for k,g in enumerate(groups) if k not in (j,i)]
        groups.append(merged)
        groups.sort(key=lambda gp:min(gp))


# Keep the original singleton-first API stable while exposing the stronger
# clustered fallback explicitly.
__all__.append('isolate_ball_polynomial_root_clusters_agglomerated')
