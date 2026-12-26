"""Deterministic certification audit for certified-binary-intervals.

This module checks implementation invariants using exact rational arithmetic.
It is evidence, not a machine-checked formal proof. Run with:

    python -m certified_intervals.certify
    python -m certified_intervals.certify --full
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
from pathlib import Path
import platform
import sys
import subprocess

from .core import Interval
from .elementary_validation import (
    validate_primary_pi, validate_primary_sin_point, validate_primary_cos_point,
    validate_primary_atan_point, validate_primary_sinh_point,
    validate_primary_cosh_point, validate_primary_tanh_point,
)
from .validation import validate_primary_exp, validate_primary_log, validate_primary_atanh


def _exact_grid_audit(full: bool = False) -> int:
    bits_values = range(1, 6) if full else range(1, 5)
    endpoint_limit = 12 if full else 8
    checks = 0
    for bits in bits_values:
        intervals = [
            Interval(lo, hi, bits)
            for lo in range(-endpoint_limit, endpoint_limit + 1)
            for hi in range(lo, endpoint_limit + 1)
        ]
        for a in intervals:
            al, au = a.lower, a.upper
            sq = a.square()
            exact_sq_lo = Fraction(0) if al <= 0 <= au else min(al * al, au * au)
            exact_sq_hi = max(al * al, au * au)
            assert sq.lower <= exact_sq_lo and sq.upper >= exact_sq_hi
            checks += 1

            if a.lo >= 0:
                root = a.sqrt()
                assert root.lower * root.lower <= al
                assert root.upper * root.upper >= au
                checks += 1

            if not (a.lo <= 0 <= a.hi):
                rec = a.reciprocal()
                exact_lo = min(Fraction(1, al), Fraction(1, au))
                exact_hi = max(Fraction(1, al), Fraction(1, au))
                assert rec.lower <= exact_lo and rec.upper >= exact_hi
                checks += 1

            for b in intervals:
                bl, bu = b.lower, b.upper
                c = a + b
                assert c.lower <= al + bl and c.upper >= au + bu
                checks += 1

                c = a - b
                assert c.lower <= al - bu and c.upper >= au - bl
                checks += 1

                products = (al * bl, al * bu, au * bl, au * bu)
                c = a * b
                assert c.lower <= min(products) and c.upper >= max(products)
                checks += 1

                if not (b.lo <= 0 <= b.hi):
                    quotients = (al / bl, al / bu, au / bl, au / bu)
                    c = a / b
                    assert c.lower <= min(quotients) and c.upper >= max(quotients)
                    checks += 1
    return checks


def _transcendental_consistency(full: bool = False) -> int:
    checks = 0
    bits_values = (16, 53, 128, 256) if full else (16, 53, 128)
    xs = [Fraction(n, 8) for n in range(-24, 25)]
    positives = [Fraction(n, 16) for n in range(1, 129)]
    for bits in bits_values:
        one = Interval.point(1, bits)
        zero = Interval.point(0, bits)
        assert zero.exp().contains(1)
        assert one.log().contains(0)
        checks += 2

        for x in xs:
            a = Interval.point(x, bits)
            e = a.exp()
            assert e.lower > 0
            assert e.log().contains(x)
            checks += 2

        for y in positives:
            a = Interval.point(y, bits)
            l = a.log()
            assert l.exp().contains(y)
            checks += 1

        # Independent coarse inequalities with elementary rational bounds.
        e1 = Interval.point(1, bits).exp()
        assert e1.lower > 2 and e1.upper < 3
        em1 = Interval.point(-1, bits).exp()
        assert em1.lower > Fraction(1, 3) and em1.upper < Fraction(1, 2)
        l2 = Interval.point(2, bits).log()
        assert l2.lower > Fraction(2, 3) and l2.upper < Fraction(3, 4)
        checks += 3
    return checks


def _independent_transcendental_audit(full: bool = False) -> int:
    """Cross-certify primary transcendental enclosures by independent formulas."""
    checks = 0
    bits_values = (16, 53, 128, 256) if full else (16, 53, 128)
    exp_step = 8 if full else 4
    log_max = 64 if full else 32
    atanh_den = 96 if full else 48

    for bits in bits_values:
        # Include nonzero-width intervals.  exp is monotone, so independent
        # endpoint certificates prove enclosure of the full interval image.
        for n in range(-3 * exp_step, 3 * exp_step):
            a = Interval.bounds(Fraction(n, exp_step), Fraction(n + 1, exp_step), bits)
            ok, lo_cert, hi_cert = validate_primary_exp(a, guard=28)
            assert ok
            assert lo_cert.lower <= lo_cert.upper and hi_cert.lower <= hi_cert.upper
            checks += 1

        for n in range(1, log_max):
            a = Interval.bounds(Fraction(n, 16), Fraction(n + 1, 16), bits)
            ok, lo_cert, hi_cert = validate_primary_log(a, guard=28)
            assert ok
            assert lo_cert.lower <= lo_cert.upper and hi_cert.lower <= hi_cert.upper
            checks += 1

        # The primary atanh helper is used internally by log on [0,1/3].
        for n in range(0, atanh_den // 3 + 1):
            x = Fraction(n, atanh_den)
            ok, cert = validate_primary_atanh(x, bits, guard=36)
            assert ok and cert.lower <= cert.upper
            checks += 1
    return checks



def _elementary_independent_audit(full: bool = False) -> int:
    """Independent audit of pi, circular trig, atan, and hyperbolic functions."""
    checks = 0
    bits_values = (16, 53, 128, 256) if full else (16, 53, 128)
    trig_den = 8
    for bits in bits_values:
        trig_limit = (8 if bits >= 256 else 16) if full else 16
        hyp_limit = 12
        ok, cert = validate_primary_pi(bits, 28)
        assert ok and cert.lower < cert.upper
        checks += 1
        for n in range(-trig_limit, trig_limit + 1):
            x = Fraction(n, trig_den)
            assert validate_primary_sin_point(x, bits, 28)[0]
            assert validate_primary_cos_point(x, bits, 28)[0]
            assert validate_primary_atan_point(x, bits, 28)[0]
            checks += 3
        for n in range(-hyp_limit, hyp_limit + 1):
            x = Fraction(n, 8)
            assert validate_primary_sinh_point(x, bits, 28)[0]
            assert validate_primary_cosh_point(x, bits, 28)[0]
            assert validate_primary_tanh_point(x, bits, 28)[0]
            checks += 3

        # Validate interval critical-point handling against independent point
        # certificates sampled throughout nonzero-width intervals.
        span = ((6 if bits >= 256 else 12) if full else 12)
        for n in range(-span, span, 3):
            a = Fraction(n, 8)
            b = Fraction(n + 3, 8)
            iv = Interval.bounds(a, b, bits)
            si, co = iv.sin(), iv.cos()
            for j in range(5):
                x = a + (b-a)*Fraction(j, 4)
                _, sc = validate_primary_sin_point(x, bits, 30)
                _, cc = validate_primary_cos_point(x, bits, 30)
                assert si.lower <= sc.lower <= sc.upper <= si.upper
                assert co.lower <= cc.lower <= cc.upper <= co.upper
                checks += 2
    return checks


def _advanced_audit(full: bool = False) -> int:
    """Deterministic checks for complex, polynomial, matrix, calculus and MPFI layers."""
    from math import factorial
    from .complex import ComplexBall
    from .core import pi_interval
    from .polynomial import Polynomial, isolate_real_roots, sturm_root_count
    from .series import Series
    from .linalg import Matrix
    from .calculus import integrate, interval_newton_ad
    from .transforms import dft, idft
    from .special import (
        gamma_integer, gamma_half_integer, erf_point, zeta,
        lambertw0_nonnegative, bessel_j_integer,
        euler_gamma_interval, catalan_interval,
    )
    from .mpfi_compat import extended_division

    checks = 0
    bits_values = (24, 53, 96, 128) if full else (24, 53)
    for bits in bits_values:
        # Integer roots and inverse hyperbolics.
        for n in (3, 5, 7):
            for x in (-17, -2, 0, 2, 19):
                if x < 0 and n % 2 == 0:
                    continue
                r = Interval.point(x, bits).root(n)
                assert r.lower**n <= x <= r.upper**n
                checks += 1
        for j in range(-3, 4):
            x = Fraction(j, 4)
            a = Interval.point(x, bits)
            assert a.asinh().sinh().contains(x)
            if -1 < x < 1:
                assert a.atanh().tanh().contains(x)
            checks += 2 if -1 < x < 1 else 1

        # Complex identities on points away from branch cuts.
        for re, im in ((Fraction(1,5), Fraction(1,7)), (Fraction(-1,4), Fraction(1,6)), (Fraction(2,3), Fraction(-1,8))):
            z = ComplexBall.point(re, im, bits)
            ident = z.sin()*z.sin() + z.cos()*z.cos()
            assert ident.real.contains(1) and ident.imag.contains(0)
            back = z.exp().log()
            assert back.real.contains(re) and back.imag.contains(im)
            sq = z.sqrt(); sq2 = sq*sq
            assert sq2.real.contains(re) and sq2.imag.contains(im)
            checks += 6

        # Formal series identities.
        xser = Series([0,1,0,0,0,0], bits=bits)
        ex = xser.exp()
        for k in range(6):
            assert ex[k].contains(Fraction(1, factorial(k)))
            checks += 1
        ss, cc = xser.sin_cos()
        ident = ss*ss + cc*cc
        for k in range(6):
            assert ident[k].contains(1 if k == 0 else 0)
            checks += 1

        # Matrix algebra and matrix exponential.
        A = Matrix([[2,1],[1,3]], bits=bits)
        rhs = [Interval.point(1,bits), Interval.point(2,bits)]
        sol = A.solve(rhs); back = A @ sol
        assert back[0].contains(1) and back[1].contains(2)
        assert A.determinant().contains(5)
        cp = A.characteristic_polynomial()
        # lambda^2 - 5 lambda + 5
        assert cp[0].contains(5) and cp[1].contains(-5) and cp[2].contains(1)
        checks += 6

        Z = Matrix([[0,0],[0,0]], bits=bits).exp(guard_bits=8)
        assert Z[0,0].contains(1) and Z[1,1].contains(1)
        assert Z[0,1].contains(0) and Z[1,0].contains(0)
        checks += 4

        # Validated integration and interval Newton.
        integ = integrate(lambda t: t.square(), 0, 1, bits=bits, tolerance_bits=12, max_depth=18)
        assert integ.enclosure.contains(Fraction(1,3)); checks += 1
        def f(d): return d*d - 2
        nr = interval_newton_ad(f, Interval.bounds(1,2,bits), max_iterations=12)
        assert nr.enclosure is not None and nr.unique and nr.enclosure.square().contains(2)
        checks += 2

        # DFT inversion.
        vals = [ComplexBall.point(k, 0, bits) for k in (1,2,3)]
        rt = idft(dft(vals, bits), bits)
        for got, k in zip(rt, (1,2,3)):
            assert got.real.contains(k) and got.imag.contains(0)
            checks += 2

        # Selected special functions with independent defining identities.
        assert gamma_integer(6,bits).contains(120); checks += 1
        assert gamma_half_integer(1,bits).intersect(pi_interval(bits).sqrt()/2) is not None; checks += 1
        assert erf_point(Fraction(1,2),bits,tolerance_bits=8,max_depth=14).contains(Fraction('0.5204998778')); checks += 1
        zr = zeta(Interval.point(2,bits), tolerance_bits=7, max_terms=2048)
        assert zr.enclosure.intersect(pi_interval(bits).square()/6) is not None; checks += 1
        w = lambertw0_nonnegative(Interval.point(Fraction(1,2),bits))
        assert (w*w.exp()).contains(Fraction(1,2)); checks += 1
        assert bessel_j_integer(0, Interval.point(0,bits), tolerance_bits=7, max_depth=10).contains(1); checks += 1

        # MPFI-style constants and extended division.
        assert euler_gamma_interval(bits).contains(Fraction('0.57721566490153286060651209008240243104215933593992'))
        assert catalan_interval(bits).contains(Fraction('0.91596559417721901505460351493238411077414937428167'))
        checks += 2
        q = extended_division(Interval.bounds(1,2,bits), Interval.bounds(-1,1,bits))
        assert len(q) == 2 and q[0].contains(-100) and q[1].contains(100)
        checks += 1

    # Exact Sturm checks do not depend on working precision.
    roots = isolate_real_roots([-2,0,1], bits=48 if full else 32)
    assert len(roots) == 2
    assert sturm_root_count([-2,0,1], -2, 0) == 1
    assert sturm_root_count([-2,0,1], 0, 2) == 1
    checks += 3
    return checks


def _dyadic_audit(full: bool = False) -> int:
    """Exact audit of the normalized mantissa/exponent backend."""
    from .dyadic import Dyadic, DyadicInterval, compare_dyadic, _round_ratio_power

    checks = 0
    bits_values = (3, 8, 24, 53, 128) if full else (3, 8, 24, 53)
    exponent_limit = 14 if full else 8

    # Exact ratio rounding, including negative numerators and non-dyadic inputs.
    for bits in bits_values:
        for n in range(-17, 18):
            if n == 0:
                continue
            for d in (1, 3, 5, 7, 11, 19):
                for exponent in range(-exponent_limit, exponent_limit + 1, 2):
                    exact = Fraction(n, d)
                    if exponent >= 0:
                        exact *= 1 << exponent
                    else:
                        exact /= 1 << (-exponent)
                    lo = _round_ratio_power(n, d, exponent, bits, 'down').to_fraction()
                    hi = _round_ratio_power(n, d, exponent, bits, 'up').to_fraction()
                    assert lo <= exact <= hi
                    checks += 2

        # Exhaustive point arithmetic on a normalized dyadic grid.
        values = [
            Dyadic(m, e)
            for e in range(-exponent_limit, exponent_limit + 1)
            for m in (-3, -1, 1, 3)
        ] + [Dyadic(0)]
        for a in values:
            A = DyadicInterval(a, a, bits)
            af = a.to_fraction()
            for b in values:
                B = DyadicInterval(b, b, bits)
                bf = b.to_fraction()
                c = A + B
                assert c.lower <= af + bf <= c.upper
                checks += 1
                c = A - B
                assert c.lower <= af - bf <= c.upper
                checks += 1
                c = A * B
                assert c.lower <= af * bf <= c.upper
                checks += 1
                if b.mantissa:
                    c = A / B
                    assert c.lower <= af / bf <= c.upper
                    checks += 1

        # Interval utility semantics on the normalized representation.
        u = DyadicInterval.bounds(Fraction(1, 3), Fraction(2, 3), bits)
        us = u.scale_power_of_two(37)
        assert us.lower == u.lower * (1 << 37)
        assert us.upper == u.upper * (1 << 37)
        checks += 2
        ui = u.increase(Fraction(1, 10))
        assert ui.lower <= u.lower - Fraction(1, 10)
        assert ui.upper >= u.upper + Fraction(1, 10)
        checks += 2
        ub = u.blow(Fraction(1, 2))
        um, ur = u.midpoint, u.width / 2
        assert ub.lower <= um - Fraction(3, 2) * ur
        assert ub.upper >= um + Fraction(3, 2) * ur
        checks += 2

        # Certified roots on values with both very large and very small scales.
        for exponent in range(-2 * exponent_limit, 2 * exponent_limit + 1, 3):
            x = Dyadic(3, exponent)
            X = DyadicInterval(x, x, bits)
            r = X.sqrt()
            xf = x.to_fraction()
            assert r.lower * r.lower <= xf <= r.upper * r.upper
            checks += 1
            for degree in (3, 5):
                rr = X.root(degree)
                assert rr.lower ** degree <= xf <= rr.upper ** degree
                checks += 1

    # These extreme-scale tests intentionally avoid Fraction conversion.  They
    # prove that arithmetic does not need an aligned million-bit mantissa.
    p = 128
    huge = DyadicInterval(Dyadic(1, 1_000_000), Dyadic(1, 1_000_000), p)
    tiny = DyadicInterval(Dyadic(1, -1_000_000), Dyadic(1, -1_000_000), p)
    prod = huge * tiny
    assert prod.contains(1)
    quot = huge / huge
    assert quot.contains(1)
    summed = huge + tiny
    assert compare_dyadic(summed.lo, huge.lo) <= 0
    assert compare_dyadic(summed.hi, huge.hi) >= 0
    assert summed.lo.bit_length <= p and summed.hi.bit_length <= p
    checks += 7
    return checks



def _parity_expansion_audit(full: bool = False) -> int:
    """Independent smoke/cross-identity audit for 0.8.0 parity-expansion modules."""
    from .core import pi_interval, log2_interval
    from .dyadic import Dyadic, DyadicInterval
    from .polynomial import Polynomial
    from .linalg import Matrix
    from .fft import fft
    from .transforms import dft
    from .complex_calculus import integrate_segment, polynomial_root_count_rectangle
    from .poly_algorithms import lagrange_interpolate, multipoint_evaluate
    from .special_extended import (
        bernoulli_number, partition_number, barnes_g_integer, polylog_integer,
        hurwitz_zeta, dirichlet_l, polygamma, incomplete_beta,
        legendre_p, chebyshev_t, elliptic_k, carlson_rf,
    )
    checks=0
    assert bernoulli_number(1)==Fraction(-1,2); checks+=1
    assert partition_number(20)==627; checks+=1
    assert barnes_g_integer(5)==12; checks+=1
    bits_values=(36,53) if full else (36,)
    for bits in bits_values:
        half=Interval.point(Fraction(1,2),bits)
        li=polylog_integer(1,half,tolerance_bits=16).enclosure
        assert li.intersect(log2_interval(bits)) is not None; checks+=1
        s2=Interval.point(2,bits)
        hz=hurwitz_zeta(s2,Interval.point(1,bits),tolerance_bits=16).enclosure
        ref=pi_interval(bits).square()/6
        assert hz.intersect(ref) is not None; checks+=1
        dl=dirichlet_l(s2,[1],tolerance_bits=16).enclosure
        assert dl.intersect(ref) is not None; checks+=1
        pg=polygamma(1,Interval.point(1,bits),tolerance_bits=16).enclosure
        assert pg.intersect(ref) is not None; checks+=1
        ib=incomplete_beta(Interval.point(1,bits),Interval.point(1,bits),half,tolerance_bits=12,max_depth=12)
        assert ib.contains(Fraction(1,2)); checks+=1
        assert legendre_p(2,half).contains(Fraction(-1,8)); checks+=1
        assert chebyshev_t(2,half).contains(Fraction(-1,2)); checks+=1
        ek=elliptic_k(Interval.point(0,bits),tolerance_bits=10,max_depth=10)
        assert ek.intersect(pi_interval(bits)/2) is not None; checks+=1
        rf=carlson_rf(Interval.point(1,bits),Interval.point(1,bits),Interval.point(1,bits),tolerance_bits=10,max_depth=8)
        assert rf.contains(1); checks+=1
        ci=integrate_segment(lambda z:z,0,1,bits=bits,tolerance_bits=14,max_depth=16).enclosure
        assert ci.real.contains(Fraction(1,2)) and ci.imag.contains(0); checks+=2
        poly=Polynomial([-1,0,1],bits=bits)
        assert polynomial_root_count_rectangle(poly,Fraction(1,2),Fraction(3,2),Fraction(-1,2),Fraction(1,2),tolerance_bits=14,max_depth=20)==1; checks+=1
        vals=[1,2,3,4]
        fa=fft(vals,bits=bits); fb=dft(vals,bits=bits)
        for a,b in zip(fa,fb):
            assert a.real.intersect(b.real) is not None and a.imag.intersect(b.imag) is not None
            checks+=2
        P=Polynomial([1,2,3],bits=bits); pts=[0,1,2]
        ys=multipoint_evaluate(P,pts); Q=lagrange_interpolate(pts,[v.lower for v in ys],bits=bits)
        for x,y in zip(pts,ys): assert Q(x).contains(y.lower); checks+=1
        A=Matrix([[4,1],[1,3]],bits=bits); L=A.cholesky(); R=L@L.transpose()
        for i in range(2):
            for j in range(2): assert R[i,j].contains(A[i,j].lower); checks+=1
        assert len(A.exact_point_eigenvalue_intervals(bits=20))==2; checks+=1
        dx=DyadicInterval(Dyadic(1,100000),Dyadic(1,100000),bits)
        lx=dx.log(); lr=log2_interval(bits+16)*100000
        assert lx.lower<=lr.upper and lx.upper>=lr.lower; checks+=1
        de=DyadicInterval.point(1,bits).exp(); ef=Interval.point(1,bits).exp()
        assert de.lower<=ef.upper and de.upper>=ef.lower; checks+=1
    return checks



def _parity_09_audit(full: bool = False) -> int:
    """Cross-identity audit for the 0.9.0 complex/modular/spectral layer."""
    from .core import pi_interval
    from .complex import ComplexBall
    from .polynomial import Polynomial
    from .complex_calculus import ComplexRootBox, refine_polynomial_root_interval_newton
    from .linalg import Matrix
    from .modular import jacobi_theta3_complex, eisenstein_e4, eisenstein_e6, riemann_theta, dedekind_eta, modular_lambda
    from .weierstrass import weierstrass_invariants
    from .complex_special import hyp1f1_complex, hyp2f1_complex, gamma_complex, coulomb_f
    from .zeta_complex import riemann_zeta_complex, certify_trivial_zeta_zero, count_zeta_zeros_left_half_plane, hurwitz_zeta_complex, dirichlet_l_complex
    from .mzeta import multiple_zeta, multiple_polylog, epstein_zeta
    from .elliptic_complex import elliptic_k_complex, elliptic_e_complex, carlson_rf_complex
    from .spectral import certify_global_eigenvalue_enclosure

    checks=0
    bits_values=(36,48) if full else (36,)
    for bits in bits_values:
        def ov(a,b): return a.lower<=b.upper and b.lower<=a.upper

        # Euler-Maclaurin continuation at exact special values.
        z0=riemann_zeta_complex(ComplexBall.point(0,0,bits),tolerance_bits=14,N=10).enclosure
        zm1=riemann_zeta_complex(ComplexBall.point(-1,0,bits),tolerance_bits=14,N=10).enclosure
        z2=riemann_zeta_complex(ComplexBall.point(2,0,bits),tolerance_bits=14,N=10).enclosure
        assert z0.real.contains(Fraction(-1,2)) and z0.imag.contains(0); checks+=2
        assert zm1.real.contains(Fraction(-1,12)) and zm1.imag.contains(0); checks+=2
        assert ov(z2.real,pi_interval(bits).square()/6) and z2.imag.contains(0); checks+=2

        # 1F1(1;1;z)=exp(z).
        z=ComplexBall.point(Fraction(1,3),Fraction(1,7),bits)
        h=hyp1f1_complex(1,1,z,tolerance_bits=10).enclosure; e=z.exp()
        assert ov(h.real,e.real) and ov(h.imag,e.imag); checks+=2

        # Pfaff continuation checked against 2F1(1,1;2;z)=-log(1-z)/z at z=-2.
        zz=ComplexBall.point(-2,0,bits)
        h2=hyp2f1_complex(1,1,2,zz,tolerance_bits=8).enclosure
        ref=ComplexBall.point(3,0,bits).log()/2
        assert ov(h2.real,ref.real) and h2.imag.contains(0); checks+=2

        # Gamma(1)=1 and Coulomb F_0(0,rho)=sin(rho).
        g=gamma_complex(ComplexBall.point(1,0,bits),tolerance_bits=4,max_depth=12).enclosure
        assert g.real.contains(1) and g.imag.contains(0); checks+=2
        rho=Interval.point(Fraction(1,2),bits); eta=Interval.point(0,bits)
        cf=coulomb_f(0,eta,rho,tolerance_bits=8).enclosure
        assert ov(cf.real,rho.sin()) and cf.imag.contains(0); checks+=2

        # Genus-one Riemann theta agrees with Jacobi theta3 at z=0.
        tau=ComplexBall.point(0,1,bits); zero=ComplexBall.point(0,0,bits)
        rt=riemann_theta([zero],[[tau]],tolerance_bits=6,max_radius=16).enclosure
        q=ComplexBall((-pi_interval(bits)).exp(),Interval.point(0,bits))
        th=jacobi_theta3_complex(zero,q,tolerance_bits=6).enclosure
        assert ov(rt.real,th.real) and ov(rt.imag,th.imag); checks+=2

        # q=0 normalization for modular Eisenstein series.
        q0=ComplexBall.point(0,0,bits)
        assert eisenstein_e4(q0,tolerance_bits=6).enclosure.contains(1,0); checks+=1
        assert eisenstein_e6(q0,tolerance_bits=6).enclosure.contains(1,0); checks+=1
        g2,g3=weierstrass_invariants(tau,tolerance_bits=5)
        assert g2.real.upper>0 and g3.contains_zero(); checks+=2
        eta_tau=dedekind_eta(tau,tolerance_bits=6).enclosure
        assert eta_tau.real.lower>0 and eta_tau.imag.contains(0); checks+=2
        lam=modular_lambda(tau,tolerance_bits=5,max_radius=16)
        assert lam.real.contains(Fraction(1,2)) and lam.imag.contains(0); checks+=2

        # Multiple-zeta family reference checks.
        mz=multiple_zeta([2],bits=bits,N=64)
        assert mz.intersect(pi_interval(bits).square()/6) is not None; checks+=1
        ml=multiple_polylog([1],[Fraction(1,2)],bits=bits,N=28)
        from .core import log2_interval
        assert ml.intersect(log2_interval(bits)) is not None; checks+=1
        ep=epstein_zeta([[1,0],[0,1]],2,bits=bits,N=4)
        assert ep.lower>0; checks+=1
        assert certify_trivial_zeta_zero(2).zero==-4; checks+=1
        assert count_zeta_zeros_left_half_plane(-7,-1,-1,1)==3; checks+=1
        hz=hurwitz_zeta_complex(ComplexBall.point(2,0,bits),1,tolerance_bits=8,N=8,max_order=16).enclosure
        assert ov(hz.real,pi_interval(bits).square()/6) and hz.imag.contains(0); checks+=2
        dl=dirichlet_l_complex(ComplexBall.point(2,0,bits),[1,0,-1,0],tolerance_bits=8,N=8,max_order=16).enclosure
        from .special import catalan_interval
        assert ov(dl.real,catalan_interval(bits)) and dl.imag.contains(0); checks+=2
        m0=ComplexBall.point(0,0,bits); refk=pi_interval(bits)/2
        kc=elliptic_k_complex(m0,tolerance_bits=6).enclosure; ec=elliptic_e_complex(m0,tolerance_bits=6).enclosure
        assert ov(kc.real,refk) and kc.imag.contains(0); checks+=2
        assert ov(ec.real,refk) and ec.imag.contains(0); checks+=2
        onec=ComplexBall.point(1,0,bits)
        assert carlson_rf_complex(onec,onec,onec,tolerance_bits=6,max_depth=8).enclosure.contains(1,0); checks+=1

        # Complex interval Newton on z^2+1 near +i.
        poly=Polynomial([1,0,1],bits=bits,complex_=True)
        box=ComplexRootBox(Fraction(-1,10),Fraction(1,10),Fraction(9,10),Fraction(11,10),1)
        refined,unique=refine_polynomial_root_interval_newton(poly,box,max_iter=8)
        assert unique and refined.imag_lower<=1<=refined.imag_upper; checks+=2

        # Exact diagonal matrix makes the Miyajima radius zero.
        zc=ComplexBall.point(0,0,bits)
        A=Matrix([[ComplexBall.point(1,0,bits),zc],[zc,ComplexBall.point(2,0,bits)]],bits=bits,complex_=True)
        R=Matrix.identity(2,bits=bits,complex_=True)
        eig=certify_global_eigenvalue_enclosure(A,[1,2],R,R)
        assert eig.radius==0 and len(eig.disks)==2; checks+=2
    return checks


def _parity_10_audit(full: bool = False) -> int:
    """Cross-certification for the 0.10 root-cluster, spectral, continuation and zeta layer."""
    from fractions import Fraction
    from .core import pi_interval
    from .complex import ComplexBall
    from .linalg import Matrix
    from .root_clusters import square_free_decomposition, isolate_exact_polynomial_root_clusters
    from .spectral import certify_hermitian_eigenpair, certify_hermitian_invariant_subspace
    from .complex_special import gamma_complex_continued, hyp2f1_complex_connection
    from .zeta_complex import isolate_zeta_simple_root

    checks=0
    bits=48 if full else 40
    def mul(a,b):
        out=[Fraction(0)]*(len(a)+len(b)-1)
        for i,x in enumerate(a):
            for j,y in enumerate(b): out[i+j]+=x*y
        return out
    def ov(a,b): return a.lower<=b.upper and b.lower<=a.upper

    p=[Fraction(1)]
    for _ in range(2): p=mul(p,[-1,1])
    for _ in range(3): p=mul(p,[2,1])
    d=square_free_decomposition(p)
    assert sorted(m for _,m in d)==[2,3]; checks+=1
    clusters=isolate_exact_polynomial_root_clusters(p,bits=72 if full else 64)
    assert len(clusters)==2 and sorted(c.multiplicity for c in clusters)==[2,3]; checks+=2
    assert any(c.multiplicity==2 and c.contains(1) for c in clusters); checks+=1
    assert any(c.multiplicity==3 and c.contains(-2) for c in clusters); checks+=1
    if full:
        c4=isolate_exact_polynomial_root_clusters([1,0,0,0,1],bits=80)
        assert len(c4)==4 and all(c.multiplicity==1 for c in c4); checks+=5

    z=ComplexBall.point(0,0,bits)
    A=Matrix([[2,z],[z,5]],bits=bits,complex_=True)
    ep=certify_hermitian_eigenpair(A,[1,Fraction(1,128)],separation_lower=Fraction(29,10))
    assert ep.eigenvalue_enclosure.contains(2) and ep.angle_sin_upper < Fraction(1,50); checks+=2
    Q=Matrix([[1],[0]],bits=bits,complex_=True)
    sp=certify_hermitian_invariant_subspace(A,Q,spectral_gap_lower=3)
    assert sp.residual_frobenius_upper==0 and sp.sin_theta_upper==0; checks+=2

    g=gamma_complex_continued(ComplexBall.point(Fraction(-1,2),0,bits),tolerance_bits=5,max_depth=12).enclosure
    ref=-2*pi_interval(bits).sqrt()
    assert ov(g.real,ref) and g.imag.contains(0); checks+=2
    zz=ComplexBall.point(3,1,bits)
    h1=hyp2f1_complex_connection(Fraction(1,2),1,Fraction(3,2),zz,tolerance_bits=8,max_depth=10).enclosure
    h2=hyp2f1_complex_connection(1,Fraction(1,2),Fraction(3,2),zz,tolerance_bits=8,max_depth=10).enclosure
    assert ov(h1.real,h2.real) and ov(h1.imag,h2.imag); checks+=2

    iz=isolate_zeta_simple_root(-2,Fraction(1,2048),target_radius=Fraction(1,8192),
                                bits=64,tolerance_bits=18,N=20,max_order=48,max_iter=10)
    assert iz.radius<=Fraction(1,8192) and iz.box.real.contains(-2) and iz.box.imag.contains(0); checks+=3
    if full:
        first=(Fraction(1,2),Fraction('14.134725141734693790'))
        nz=isolate_zeta_simple_root(first,Fraction(1,1000000),target_radius=Fraction(1,1000000),
                                    bits=72,tolerance_bits=18,N=28,max_order=64,max_iter=4)
        assert nz.radius<=Fraction(1,1000000); checks+=1
        assert nz.box.real.contains(Fraction(1,2)); checks+=1
        assert nz.box.imag.lower < Fraction('14.134725141734694') < nz.box.imag.upper; checks+=1
    return checks



def _parity_11_audit(full: bool = False) -> int:
    """0.11 audit: inexact coefficient root clusters and nonnormal invariant pairs."""
    from fractions import Fraction
    from .complex import ComplexBall
    from .polynomial import Polynomial
    from .linalg import Matrix
    from .ball_root_clusters import certify_ball_polynomial_cluster, isolate_ball_polynomial_root_clusters
    from .nonnormal import certify_nonnormal_eigenpair, certify_nonnormal_invariant_pair

    checks=0
    bits=64 if full else 56
    eps=Fraction(1,10**10)
    def cb(re,im=0,e=eps):
        return ComplexBall.bounds(Fraction(re)-e,Fraction(re)+e,Fraction(im)-e,Fraction(im)+e,bits)

    # Repeated midpoint root.  Taylor order 2 must certify two roots for every
    # represented coefficient selection.
    p=Polynomial([cb(1),cb(-2),cb(1)],bits=bits,complex_=True)
    c=certify_ball_polynomial_cluster(p,(1,0),Fraction(1,32),2)
    assert c.count==2 and c.rouche_margin>0 and c.contains(1,0); checks+=3
    auto=isolate_ball_polynomial_root_clusters(p)
    assert len(auto)==1 and auto[0].count==2 and auto[0].rouche_margin>0; checks+=3

    # Two separated simple roots, including a genuinely complex midpoint case.
    p2=Polynomial([cb(-1),cb(0),cb(1)],bits=bits,complex_=True)
    cs=isolate_ball_polynomial_root_clusters(p2)
    assert len(cs)==2 and sum(x.count for x in cs)==2; checks+=2
    assert any(x.contains(-1,0) for x in cs) and any(x.contains(1,0) for x in cs); checks+=2
    if full:
        pi=Polynomial([cb(1),cb(0),cb(1)],bits=bits,complex_=True)
        ci=isolate_ball_polynomial_root_clusters(pi)
        assert len(ci)==2 and any(x.contains(0,1) for x in ci) and any(x.contains(0,-1) for x in ci); checks+=3

    # General nonnormal matrix A=[[1,10],[0,2]].
    A=Matrix([[1,10],[0,2]],bits=bits,complex_=True)
    e1=certify_nonnormal_eigenpair(A,[1,0],1,normalization_row=0,initial_radius=Fraction(1,256),max_tries=8)
    assert e1.eigenvalue.contains(1,0) and e1.basis[0,0].contains(1,0) and e1.basis[1,0].contains(0,0); checks+=3
    e2=certify_nonnormal_eigenpair(A,[10,1],2,normalization_row=1,initial_radius=Fraction(1,256),max_tries=8)
    assert e2.eigenvalue.contains(2,0) and e2.basis[0,0].contains(10,0); checks+=2
    X=Matrix.identity(2,bits=bits,complex_=True)
    inv=certify_nonnormal_invariant_pair(A,X,A,normalization_rows=[0,1],initial_radius=Fraction(1,256),max_tries=8)
    assert inv.dimension==2 and inv.restriction[0,1].contains(10,0); checks+=2

    # Uniform certification over an interval-valued matrix family.
    ae=Fraction(1,100000)
    Af=Matrix([
        [ComplexBall.bounds(1-ae,1+ae,-ae,ae,bits),ComplexBall.bounds(10-ae,10+ae,-ae,ae,bits)],
        [ComplexBall.bounds(-ae,ae,-ae,ae,bits),ComplexBall.bounds(2-ae,2+ae,-ae,ae,bits)],
    ],bits=bits,complex_=True)
    ef=certify_nonnormal_eigenpair(Af,[1,0],1,normalization_row=0,initial_radius=Fraction(1,64),max_tries=10)
    assert ef.matrix_family_is_inexact and ef.eigenvalue.contains(1,0); checks+=2

    if full:
        # A 3x3 nonnormal triangular matrix and a two-dimensional invariant block.
        B=Matrix([[1,7,3],[0,2,5],[0,0,4]],bits=bits,complex_=True)
        # span of first two standard basis vectors is invariant for this upper triangular B.
        X2=Matrix([[1,0],[0,1],[0,0]],bits=bits,complex_=True)
        J2=Matrix([[1,7],[0,2]],bits=bits,complex_=True)
        bcert=certify_nonnormal_invariant_pair(B,X2,J2,normalization_rows=[0,1],initial_radius=Fraction(1,256),max_tries=8)
        assert bcert.dimension==2 and bcert.restriction[0,1].contains(7,0); checks+=2
    return checks


def _parity_12_audit(full: bool = False) -> int:
    """0.12 audit: Jordan structure, simultaneous spectrum, clustered roots."""
    from fractions import Fraction
    from .complex import ComplexBall
    from .polynomial import Polynomial
    from .linalg import Matrix
    from .jordan import certify_exact_jordan_structure, certify_exact_jordan_chain, find_exact_jordan_chains
    from .eigen_clusters import certify_simple_spectrum_similarity, certify_simultaneous_simple_eigenpairs, certify_spectrum_auto
    from .ball_root_clusters import isolate_ball_polynomial_root_clusters, isolate_ball_polynomial_root_clusters_agglomerated

    checks=0; bits=64 if full else 56

    J=Matrix([[2,1,0],[0,2,1],[0,0,2]],bits=bits,complex_=True)
    st=certify_exact_jordan_structure(J,2)
    assert st.block_sizes==(3,) and st.nullities==(1,2,3) and st.defective; checks+=3
    ch=certify_exact_jordan_chain(J,2,[[1,0,0],[0,1,0],[0,0,1]])
    assert ch.length==3 and ch.exact_identities; checks+=2
    st2,chs=find_exact_jordan_chains(J,2)
    assert st2.block_sizes==(3,) and len(chs)==1 and chs[0].length==3; checks+=3

    A=Matrix([[1,10],[0,2]],bits=bits,complex_=True)
    T=Matrix([[1,10],[0,1]],bits=bits,complex_=True)
    sp=certify_simple_spectrum_similarity(A,T)
    assert sp.pairwise_disjoint and len(sp.disks)==2; checks+=2
    sim=certify_simultaneous_simple_eigenpairs(A,T,eigenvalues0=[1,2],initial_radius=Fraction(1,256),max_tries=8)
    assert sim.certified_diagonalizable and sim.eigenpairs[0].eigenvalue.contains(1,0) and sim.eigenpairs[1].eigenvalue.contains(2,0); checks+=3
    ap,auto=certify_spectrum_auto(A,initial_radius=Fraction(1,64),max_tries=12)
    assert ap.converged and auto.certified_diagonalizable; checks+=2

    unc=Fraction(1,10**8)
    def cb(re,e=Fraction(0)):
        return ComplexBall.bounds(Fraction(re)-e,Fraction(re)+e,0,0,bits)
    p=Polynomial([cb(Fraction(-1,10**8),unc),cb(0),cb(1)],bits=bits,complex_=True)
    try:
        isolate_ball_polynomial_root_clusters(p)
    except ArithmeticError:
        checks+=1
    else:
        raise AssertionError('singleton close-root proof unexpectedly succeeded')
    ag=isolate_ball_polynomial_root_clusters_agglomerated(p)
    assert len(ag)==1 and ag[0].count==2 and ag[0].rouche_margin>0; checks+=3

    if full:
        M=Matrix([[3,1,0,0],[0,3,0,0],[0,0,3,1],[0,0,0,3]],bits=bits,complex_=True)
        ms,mchains=find_exact_jordan_chains(M,3)
        assert ms.block_sizes==(2,2) and len(mchains)==2 and all(c.length==2 for c in mchains); checks+=3
        e=Fraction(1,10**8)
        Af=Matrix([
            [ComplexBall.bounds(1-e,1+e,-e,e,bits),ComplexBall.bounds(10-e,10+e,-e,e,bits)],
            [ComplexBall.bounds(-e,e,-e,e,bits),ComplexBall.bounds(2-e,2+e,-e,e,bits)],
        ],bits=bits,complex_=True)
        sf=certify_simple_spectrum_similarity(Af,T)
        assert sf.matrix_family_is_inexact and sf.pairwise_disjoint; checks+=2
        ps=Polynomial([cb(-1,Fraction(1,10**12)),cb(0,Fraction(1,10**12)),cb(1,Fraction(1,10**12))],bits=bits,complex_=True)
        cs=isolate_ball_polynomial_root_clusters_agglomerated(ps)
        assert len(cs)==2 and sum(c.count for c in cs)==2; checks+=2
    return checks


def _parity_13_audit(full: bool = False) -> int:
    """0.13 audit: production root validation and spectral certification."""
    from fractions import Fraction
    from .complex import ComplexBall
    from .polynomial import Polynomial
    from .linalg import Matrix
    from .production_roots import (
        newton_polygon_initial_roots, approx_roots_wdk,
        validate_root_candidates_kobel, find_roots_wdk_certified,
    )
    from .production_spectral import (
        approx_eig_hessenberg_qr, certify_spectrum_hm_auto,
        certify_simple_spectrum_hm, certify_spectrum_gershgorin_clusters,
    )

    checks=0; bits=80 if full else 64

    # Independent approximation + Kobel validation for a moderately large degree.
    degree=32 if full else 16
    p=Polynomial([-1]+[0]*(degree-1)+[1],bits=bits,complex_=True)
    ap,vr=find_roots_wdk_certified(p,maxiter=800 if full else 500)
    assert ap.converged and vr.all_roots_isolated and vr.isolated_count==degree; checks+=3
    assert all(d.derivative_lower>0 and d.radius>=0 for d in vr.disks); checks+=1

    # Newton-polygon scale separation: roots 1e-6 and 1e6.
    wide=Polynomial([1,-(Fraction(10**6)+Fraction(1,10**6)),1],bits=bits,complex_=True)
    starts=newton_polygon_initial_roots(wide)
    assert len(starts)==2; checks+=1
    aw,vw=find_roots_wdk_certified(wide,maxiter=600)
    assert vw.all_roots_isolated and any(d.contains(Fraction(1,10**6),0) for d in vw.disks) and any(d.contains(10**6,0) for d in vw.disks); checks+=3

    # Genuine coefficient balls. Validation is uniform over the represented family.
    e=Fraction(1,10**16 if full else 10**14)
    def cb(x): return ComplexBall.bounds(Fraction(x)-e,Fraction(x)+e,-e,e,bits)
    pu=Polynomial([cb(-1),cb(0),cb(0),cb(0),cb(1)],bits=bits,complex_=True)
    au=approx_roots_wdk(pu,maxiter=600)
    vu=validate_root_candidates_kobel(pu,au.roots)
    assert vu.all_roots_isolated and vu.isolated_count==4; checks+=2

    # Dense diagonalizable matrix: QR is only a candidate, HM is the proof.
    F=Fraction
    A=Matrix([[F(1),F(-1,2),F(1,2)],
              [F(3),F(-9,2),F(5,2)],
              [F(15),F(-49,2),F(21,2)]],bits=bits,complex_=True)
    aq,hc=certify_spectrum_hm_auto(A,maxiter=1200,tol=1e-13)
    assert aq.converged and hc.pairwise_disjoint and hc.sigma>0; checks+=3
    mids=sorted(round(float(z.real.midpoint),8) for z in hc.eigenvalue_boxes)
    assert mids==[1.0,2.0,4.0]; checks+=1

    # Direct exact transform should make eta tiny and correction finite.
    B=Matrix([[1,10],[0,2]],bits=bits,complex_=True)
    T=Matrix([[1,10],[0,1]],bits=bits,complex_=True)
    hd=certify_simple_spectrum_hm(B,T)
    assert hd.pairwise_disjoint and hd.eigenvector_correction_bound>=0; checks+=2

    # Multiple/defective spectrum: separated connected Gershgorin component count.
    C=Matrix([[1,Fraction(1,100),0],[0,1,0],[0,0,3]],bits=bits,complex_=True)
    I=Matrix.identity(3,bits=bits,complex_=True)
    gc=certify_spectrum_gershgorin_clusters(C,I)
    counts=sorted(c.count for c in gc.clusters)
    assert gc.counts_sum_to_dimension and counts==[1,2]; checks+=2

    if full:
        # Interval-valued clustered family, still with a uniform count split 2+1.
        ee=Fraction(1,10**7)
        def cbi(x): return ComplexBall.bounds(Fraction(x)-ee,Fraction(x)+ee,-ee,ee,bits)
        Cf=Matrix([[cbi(1),cbi(Fraction(1,100)),cbi(0)],
                   [cbi(0),cbi(1),cbi(0)],
                   [cbi(0),cbi(0),cbi(3)]],bits=bits,complex_=True)
        gcf=certify_spectrum_gershgorin_clusters(Cf,I)
        assert sorted(c.count for c in gcf.clusters)==[1,2]; checks+=1
        # Larger exact root workload with independent validation.
        p2=Polynomial([-1]+[0]*47+[1],bits=bits,complex_=True)
        a2,v2=find_roots_wdk_certified(p2,maxiter=1200)
        assert a2.converged and v2.all_roots_isolated and v2.isolated_count==48; checks+=3
    return checks


def _parity_14_audit(full: bool = False) -> int:
    """0.14 audit: implicit bulge-chasing QR plus Rump fixed-point clusters."""
    from fractions import Fraction
    from .complex import ComplexBall
    from .linalg import Matrix
    from .production_spectral import certify_simple_spectrum_hm
    from .rump_spectral import (
        approx_eig_implicit_qr, certify_eigencluster_rump,
        certify_multiple_spectrum_rump, group_approximate_eigenvalues, certify_multiple_spectrum_rump_auto,
    )

    checks = 0
    bits = 96 if full else 80
    F = Fraction

    # True implicit Hessenberg QR is only a candidate generator.  HM recomputes
    # the accepted proof from interval arithmetic using the candidate vectors.
    A = Matrix([[F(1),F(-1,2),F(1,2)],
                [F(3),F(-9,2),F(5,2)],
                [F(15),F(-49,2),F(21,2)]], bits=bits, complex_=True)
    ap = approx_eig_implicit_qr(A, tol=1e-13, maxiter=1200)
    assert ap.converged and ap.residual_subdiagonal < 1e-8; checks += 2
    T = [[ap.right_vectors[j][i] for j in range(3)] for i in range(3)]
    hm = certify_simple_spectrum_hm(A, T, guard_bits=48 if full else 32)
    assert hm.pairwise_disjoint and sorted(round(float(z.real.midpoint),8) for z in hm.eigenvalue_boxes)==[1.0,2.0,4.0]; checks += 2

    # Exact defective Jordan cluster: the fixed point returns a restriction
    # containing the nilpotent part, not merely a scalar eigenvalue disk.
    J2 = Matrix([[1,1],[0,1]], bits=bits, complex_=True)
    X2 = Matrix.identity(2, bits=bits, complex_=True)
    rc = certify_eigencluster_rump(J2, 1, X2, guard_bits=48 if full else 32)
    assert rc.strict_fixed_point_inclusion and rc.at_least_count == 2; checks += 2
    assert rc.cluster_enclosure.contains(1,0) and rc.restriction[0,1].contains(1,0); checks += 2

    # Exact 2+1 multiplicity partition. Pairwise-disjoint Rump enclosures plus
    # counts summing to n upgrade the "at least k" theorem to exact counts.
    C = Matrix([[1,1,0],[0,1,0],[0,0,3]], bits=bits, complex_=True)
    vals=(1+0j,1+0j,3+0j)
    vecs=((1+0j,0j,0j),(0j,1+0j,0j),(0j,0j,1+0j))
    mc = certify_multiple_spectrum_rump(C, vals, vecs, ((0,1),(2,)), guard_bits=48 if full else 32)
    assert mc.exact_counts_by_disjointness and sorted(mc.multiplicities)==[1,2]; checks += 2

    # Uniform interval-valued defective cluster family.
    e = Fraction(1, 10**12 if full else 10**10)
    def cb(x): return ComplexBall.bounds(Fraction(x)-e,Fraction(x)+e,-e,e,bits)
    Cf = Matrix([[cb(1),cb(Fraction(1,100)),cb(0)],
                 [cb(0),cb(1),cb(0)],
                 [cb(0),cb(0),cb(3)]], bits=bits, complex_=True)
    Xf = Matrix([[1,0],[0,1],[0,0]], bits=bits, complex_=True)
    rf = certify_eigencluster_rump(Cf, 1, Xf, guard_bits=64 if full else 48)
    assert rf.matrix_family_is_inexact and rf.at_least_count==2; checks += 2

    # Grouping remains explicitly heuristic and has no proof role.
    gg = group_approximate_eigenvalues([1+0j,1+1e-10j,3+0j], relative_threshold=1e-8)
    assert sorted(len(x) for x in gg)==[1,2]; checks += 1

    # End-to-end automatic multiple-spectrum route: implicit QR only proposes
    # the grouping; Rump fixed-point inclusion proves the accepted clusters.
    aa, ag, ac = certify_multiple_spectrum_rump_auto(C, maxiter=300, guard_bits=48 if full else 32)
    assert aa.converged and sorted(len(x) for x in ag)==[1,2] and sorted(ac.multiplicities)==[1,2]; checks += 3

    if full:
        # Size-three Jordan cluster checks the nonlinear matrix fixed point, not
        # just the scalar/simple-eigenpair specialization.
        J3 = Matrix([[2,1,0],[0,2,1],[0,0,2]], bits=bits, complex_=True)
        X3 = Matrix.identity(3, bits=bits, complex_=True)
        r3 = certify_eigencluster_rump(J3, 2, X3, guard_bits=64)
        assert r3.at_least_count==3 and r3.restriction[0,1].contains(1,0) and r3.restriction[1,2].contains(1,0); checks += 3

        # Complex simple candidate at a non-real eigenvalue.
        D = Matrix([[complex(1,2), 3],[0, complex(-2,1)]], bits=bits, complex_=True)
        ad = approx_eig_implicit_qr(D, tol=1e-13, maxiter=500)
        assert ad.converged; checks += 1
        mids=sorted((round(z.real,7),round(z.imag,7)) for z in ad.eigenvalues)
        assert mids==[(-2.0,1.0),(1.0,2.0)]; checks += 1
    return checks


def _parity_15_audit(full: bool = False) -> int:
    """0.15 audit: balancing, Francis double shift, adaptive left/right proofs."""
    from fractions import Fraction
    from .complex import ComplexBall
    from .linalg import Matrix
    from .adaptive_spectral import balance_midpoint_power2, approx_eig_francis_qr, certify_simple_spectrum_adaptive

    checks=0; bits=96 if full else 80; F=Fraction

    # Badly scaled similarity. Balancing is heuristic only, but the resulting
    # candidates are subsequently accepted only through HM/Krawczyk proofs.
    B=Matrix([[1,F(2)**20,0],[F(1,2**20),2,1],[0,1,4]],bits=bits,complex_=True)
    br=balance_midpoint_power2(B)
    assert br.changed and any(e!=0 for e in br.exponents); checks+=2

    A=Matrix([[F(1),F(-1,2),F(1,2)],
              [F(3),F(-9,2),F(5,2)],
              [F(15),F(-49,2),F(21,2)]],bits=bits,complex_=True)
    ap=approx_eig_francis_qr(A,tol=1e-12,maxiter=800,balance=True)
    assert ap.converged and ap.used_double_shift; checks+=2
    assert sorted(round(z.real,8) for z in ap.eigenvalues)==[1.0,2.0,4.0]; checks+=1

    # Actual certification is interval based and independent of the Francis step.
    C=Matrix([[1,10],[0,2]],bits=bits,complex_=True)
    ac=certify_simple_spectrum_adaptive(C,initial_guard_bits=16,max_guard_bits=128,maxiter=300)
    assert ac.hm_certificate.pairwise_disjoint and len(ac.eigenpairs)==2; checks+=2
    assert ac.attempts and ac.guard_bits_used==ac.attempts[-1]; checks+=1
    for ep in ac.eigenpairs:
        assert ep.biorthogonal_nonzero; checks+=1
        x=[ep.right.basis[k,0] for k in range(C.nrows)]
        dot=ComplexBall.point(0,0,ep.right.work_bits)
        for j,v in enumerate(x): dot=dot+ep.normalized_left_row[j]*v
        assert dot.contains(1,0); checks+=1

    # Uniform simple-spectrum certificate over an interval matrix family.
    e=F(1,10**13 if full else 10**11)
    def cb(x): return ComplexBall.bounds(F(x)-e,F(x)+e,-e,e,bits)
    Cf=Matrix([[cb(1),cb(F(1,10))],[cb(0),cb(3)]],bits=bits,complex_=True)
    af=certify_simple_spectrum_adaptive(Cf,initial_guard_bits=24,max_guard_bits=192,maxiter=300)
    assert len(af.eigenpairs)==2 and all(x.right.matrix_family_is_inexact for x in af.eigenpairs); checks+=2

    if full:
        # Four-dimensional dense real spectrum exercises repeated Francis bulge chasing.
        D=Matrix([[4,1,2,0],[1,3,0,1],[0,1,2,1],[1,0,1,1]],bits=bits,complex_=True)
        ad=approx_eig_francis_qr(D,tol=1e-11,maxiter=1600,balance=True)
        assert ad.converged and ad.used_double_shift and len(ad.eigenvalues)==4; checks+=3
        # Complex triangular case checks that certified left/right pairing remains valid.
        E=Matrix([[complex(1,2),3],[0,complex(-2,1)]],bits=bits,complex_=True)
        ae=certify_simple_spectrum_adaptive(E,initial_guard_bits=24,max_guard_bits=192,maxiter=300)
        assert len(ae.eigenpairs)==2 and all(p.biorthogonal_nonzero for p in ae.eigenpairs); checks+=2
    return checks


def _parity_16_audit(full: bool = False) -> int:
    """0.16 audit: fixed-point transcendentals and fused performance kernels."""
    from fractions import Fraction
    from .core import Interval
    from .complex import ComplexBall
    from .linalg import Matrix
    from .polynomial import Polynomial
    from .validation import exp_certificate, log_certificate, verify_exp_certificate, verify_log_certificate
    from .elementary_validation import validate_primary_sin_point, validate_primary_cos_point, validate_primary_atan_point
    from .production_roots import (
        approx_roots_wdk, kobel_root_inclusion, validate_root_candidates_kobel,
        _point, _raw_coefficients, _poly_value_derivative_point_raw, _poly_value_derivative,
    )
    from .adaptive_spectral import certify_simple_spectrum_adaptive

    checks=0
    bits=1024 if full else 512
    ex=Fraction(1,3); ly=Fraction(7,5)
    pe=Interval.point(ex,bits).exp(); ce=exp_certificate(ex,bits,20)
    assert verify_exp_certificate(ce) and pe.lower<=ce.lower and ce.upper<=pe.upper; checks+=1
    pl=Interval.point(ly,bits).log(); cl=log_certificate(ly,bits,20)
    assert verify_log_certificate(cl) and pl.lower<=cl.lower and cl.upper<=pl.upper; checks+=1
    assert validate_primary_sin_point(Fraction(1,3),bits)[0]; checks+=1
    assert validate_primary_cos_point(Fraction(1,3),bits)[0]; checks+=1
    # atan's independent integral certificate is deliberately heavier at 1024 bits.
    atan_bits=1024 if full else 256
    assert validate_primary_atan_point(Fraction(1,3),atan_bits)[0]; checks+=1

    # The 0.17 single-round dense kernel may be strictly tighter than the
    # historical termwise-rounded scalar sequence.  It must remain a subset of
    # that already-certified reference enclosure componentwise.
    b=96; e=Fraction(1,10**9)
    def cb(v): return ComplexBall.bounds(Fraction(v)-e,Fraction(v)+e,-e,e,b)
    A=Matrix([[cb(1),cb(2),cb(-1)],[cb(0),cb(3),cb(4)],[cb(2),cb(-2),cb(1)]],bits=b,complex_=True)
    B=Matrix([[cb(2),cb(0),cb(1)],[cb(-1),cb(1),cb(3)],[cb(4),cb(2),cb(0)]],bits=b,complex_=True)
    C=A@B; zero=ComplexBall.point(0,0,b)
    for i in range(3):
        for j in range(3):
            ref=zero
            for k in range(3): ref=ref+A[i,k]*B[k,j]
            assert C[i,j].real.lo >= ref.real.lo and C[i,j].real.hi <= ref.real.hi
            assert C[i,j].imag.lo >= ref.imag.lo and C[i,j].imag.hi <= ref.imag.hi
            checks+=1

    # Batch root validation must reproduce individual Kobel certificates.
    degree=16 if full else 8
    p=Polynomial([-1]+[0]*(degree-1)+[1],bits=96,complex_=True)
    ap=approx_roots_wdk(p,maxiter=800)
    batch=validate_root_candidates_kobel(p,ap.roots)
    assert batch.all_roots_isolated; checks+=1
    singles=[kobel_root_inclusion(p,z) for z in ap.roots]
    smap={(d.center.real.lo,d.center.imag.lo):(d.radius,d.derivative_lower) for d in singles}
    for d in batch.disks:
        assert (d.radius,d.derivative_lower)==smap[(d.center.real.lo,d.center.imag.lo)]
        checks+=1

    # The fused raw Horner kernel must reproduce the compositional certified
    # value/derivative enclosures endpoint-for-endpoint.
    hp=Polynomial([Fraction(1,7),Fraction(-2,5),Fraction(3,11),1],bits=130,complex_=True)
    hz=_point(complex(0.3,-0.2),130)
    rawv,rawd=_poly_value_derivative_point_raw(_raw_coefficients(hp),hz.real.lo,hz.imag.lo,130)
    rv,rd=_poly_value_derivative(hp,hz)
    assert rawv==(rv.real.lo,rv.real.hi,rv.imag.lo,rv.imag.hi); checks+=1
    assert rawd==(rd.real.lo,rd.real.hi,rd.imag.lo,rd.imag.hi); checks+=1

    # Fast dyadic-point Krawczyk preconditioning is accepted only by the same
    # rigorous inclusion theorem used by the historical exact-inverse path.
    S=Matrix([[1,10],[0,2]],bits=80,complex_=True)
    cert=certify_simple_spectrum_adaptive(S,initial_guard_bits=16,max_guard_bits=128,maxiter=200)
    assert len(cert.eigenpairs)==2; checks+=1
    assert all(ep.biorthogonal_nonzero for ep in cert.eigenpairs); checks+=1
    assert all(ep.right.preconditioner=='dyadic-float' for ep in cert.eigenpairs); checks+=1
    assert all(ep.left_adjoint.preconditioner=='dyadic-float' for ep in cert.eigenpairs); checks+=1
    return checks


def _parity_17_audit(full: bool = False) -> int:
    """0.17 audit: single-round dense kernels and cached FFT twiddles."""
    from fractions import Fraction
    from .core import Interval
    from .complex import ComplexBall
    from .linalg import Matrix
    from .polynomial import Polynomial
    from .series import Series
    from .fft import fft

    def sub_i(a,b): return a.lo>=b.lo and a.hi<=b.hi
    def sub_c(a,b): return sub_i(a.real,b.real) and sub_i(a.imag,b.imag)
    checks=0; b=112 if full else 88; e=Fraction(1,10**9)
    def cb(r,i=0):
        return ComplexBall.bounds(Fraction(r)-e,Fraction(r)+e,Fraction(i)-e,Fraction(i)+e,b)

    # Dense matrix product: the single-round result must be contained in the
    # historical termwise-rounded composition.
    n=6 if full else 3
    A=Matrix([[cb((i+1)*(j+2)%7-3,(i-j)%5-2) for j in range(n)] for i in range(n)],bits=b,complex_=True)
    B=Matrix([[cb((2*i-j)%9-4,(i+2*j)%7-3) for j in range(n)] for i in range(n)],bits=b,complex_=True)
    C=A@B; z=ComplexBall.point(0,0,b)
    for i in range(n):
        for j in range(n):
            ref=z
            for k in range(n): ref=ref+A[i,k]*B[k,j]
            assert sub_c(C[i,j],ref); checks+=1

    # Real-valued complex shortcut must preserve exact zero imaginary parts.
    R=Matrix([[Fraction((i+1)*(j+3),17) for j in range(n)] for i in range(n)],bits=b,complex_=True)
    T=R@R
    assert all(x.imag.lo==x.imag.hi==0 for row in T.rows for x in row); checks+=1

    # Polynomial convolution and Horner evaluation are checked against the
    # historical compositional reference enclosure.
    d=16 if full else 8
    p=Polynomial([cb((i%7)-3,(i%3)-1) for i in range(d+1)],bits=b,complex_=True)
    q=Polynomial([cb((i%5)-2,(i%4)-2) for i in range(d)],bits=b,complex_=True)
    fast=p*q; out=[z for _ in range(len(p)+len(q)-1)]
    for i,a in enumerate(p.coeffs):
        for j,c in enumerate(q.coeffs): out[i+j]=out[i+j]+a*c
    for a,r in zip(fast.coeffs,out): assert sub_c(a,r); checks+=1
    x=ComplexBall.bounds(Fraction(1,3)-e,Fraction(1,3)+e,Fraction(-1,5)-e,Fraction(-1,5)+e,b)
    hv=p.evaluate(x); ref=z
    for c in reversed(p.coeffs): ref=ref*x+c
    assert sub_c(hv,ref); checks+=1

    # Truncated series convolution uses the same one-round proof.
    L=16 if full else 8
    s1=Series([cb((i%7)-3,(i%3)-1) for i in range(L)],length=L,bits=b,complex_=True)
    s2=Series([cb((i%5)-2,(i%4)-2) for i in range(L)],length=L,bits=b,complex_=True)
    sf=s1*s2; sr=[z for _ in range(L)]
    for i,a in enumerate(s1.coeffs):
        for j,c in enumerate(s2.coeffs[:L-i]): sr[i+j]=sr[i+j]+a*c
    for a,r in zip(sf.coeffs,sr): assert sub_c(a,r); checks+=1

    # Cached FFT twiddles must reproduce the historical recurrence exactly.
    N=32 if full else 16
    vals=[complex((i%5)/7,(i%3)/11) for i in range(N)]
    ff=fft(vals,bits=b)
    a=[ComplexBall.point(v.real,v.imag,b) for v in vals]; j=0
    for i in range(1,N):
        bit=N>>1
        while j&bit: j^=bit; bit>>=1
        j^=bit
        if i<j: a[i],a[j]=a[j],a[i]
    from .core import pi_interval
    pp=pi_interval(b); length=2
    while length<=N:
        angle=-(2*pp/length); wlen=ComplexBall(angle.cos(),angle.sin())
        for i in range(0,N,length):
            w=ComplexBall.point(1,0,b); half=length//2
            for k in range(half):
                u=a[i+k]; v=a[i+k+half]*w
                a[i+k]=u+v; a[i+k+half]=u-v; w=w*wlen
        length*=2
    for x1,x2 in zip(ff,a):
        assert (x1.real.lo,x1.real.hi,x1.imag.lo,x1.imag.hi)==(x2.real.lo,x2.real.hi,x2.imag.lo,x2.imag.hi)
        checks+=1
    ff2=fft(vals,bits=b)
    assert all((x.real.lo,x.real.hi,x.imag.lo,x.imag.hi)==(y.real.lo,y.real.hi,y.imag.lo,y.imag.hi) for x,y in zip(ff,ff2)); checks+=1
    return checks


def _parity_18_audit(full: bool = False) -> int:
    """0.18 audit: asymptotic convolution and exact-point matrix kernels."""
    from fractions import Fraction
    import random
    from .fast_convolution import (
        convolution_schoolbook, convolution_karatsuba, convolution_toom3,
        convolution_kronecker, convolution_ntt, convolution_exact,
        convolution_method,
    )
    from .fast_matrix import matmul_classical_int, matmul_strassen_int
    from .polynomial import Polynomial
    from .series import Series
    from .linalg import Matrix

    checks=0
    rnd=random.Random(180018 if full else 18018)
    n=128 if full else 67
    a=[rnd.randint(-(1<<45),(1<<45)) for _ in range(n)]
    b=[rnd.randint(-(1<<45),(1<<45)) for _ in range(n-7)]
    ref=convolution_schoolbook(a,b)
    for fn in (convolution_karatsuba, convolution_toom3, convolution_kronecker, convolution_ntt):
        assert fn(a,b)==ref; checks+=1
    assert convolution_exact(a,b)==ref; checks+=1

    # Dispatcher must expose all algorithm families, including exact NTT/CRT.
    assert convolution_method([1]*10,[2]*10)=='schoolbook'; checks+=1
    assert convolution_method([(1<<32)-1]*64,[(1<<31)+1]*64)=='kronecker'; checks+=1
    assert convolution_method([(1<<127)-1]*1024,[(1<<126)+1]*1024)=='toom3'; checks+=1
    assert convolution_method([(1<<30)-1]*16384,[(1<<29)+1]*16384)=='ntt'; checks+=1

    bits=104 if full else 88
    pn=128 if full else 72
    pa=[Fraction((i*17)%29-14,128) for i in range(pn)]
    pb=[Fraction((i*11)%31-15,256) for i in range(pn)]
    P=Polynomial(pa,bits=bits); Q=Polynomial(pb,bits=bits); R=P*Q
    # Sample exact dyadic coefficients from the asymptotic path.
    for k in (0,1,pn//2,pn,2*pn-2):
        x=sum(pa[i]*pb[k-i] for i in range(max(0,k-pn+1),min(pn-1,k)+1))
        assert R[k].lower<=x<=R[k].upper; checks+=1

    # Non-dyadic point enclosures exercise midpoint-radius asymptotic convolution.
    na=[Fraction((i*19)%37-18,97) for i in range(pn)]
    nb=[Fraction((i*23)%41-20,89) for i in range(pn)]
    NP=Polynomial(na,bits=bits); NQ=Polynomial(nb,bits=bits); NR=NP*NQ
    for k in (0,pn//3,pn-1,2*pn-2):
        x=sum(na[i]*nb[k-i] for i in range(max(0,k-pn+1),min(pn-1,k)+1))
        assert NR[k].lower<=x<=NR[k].upper; checks+=1

    S=Series(na,length=pn,bits=bits); T=Series(nb,length=pn,bits=bits); U=S*T
    for k in (0,pn//4,pn//2,pn-1):
        x=sum(na[i]*nb[k-i] for i in range(k+1))
        assert U[k].lower<=x<=U[k].upper; checks+=1

    # Complex narrow rectangles use the same asymptotic midpoint-radius theorem.
    from .complex import ComplexBall
    cn=80 if full else 64
    ar=[Fraction((i*7)%23-11,97) for i in range(cn)]; ai=[Fraction((i*5)%19-9,89) for i in range(cn)]
    br=[Fraction((i*11)%29-14,83) for i in range(cn)]; bi=[Fraction((i*13)%31-15,79) for i in range(cn)]
    CP=Polynomial([ComplexBall.point(x,y,bits) for x,y in zip(ar,ai)],bits=bits,complex_=True)
    CQ=Polynomial([ComplexBall.point(x,y,bits) for x,y in zip(br,bi)],bits=bits,complex_=True)
    CR=CP*CQ
    for k in (0,cn//2,cn-1,2*cn-2):
        re=Fraction(0); im=Fraction(0)
        for i in range(max(0,k-cn+1),min(cn-1,k)+1):
            j=k-i; re += ar[i]*br[j]-ai[i]*bi[j]; im += ar[i]*bi[j]+ai[i]*br[j]
        assert CR[k].real.lower<=re<=CR[k].real.upper
        assert CR[k].imag.lower<=im<=CR[k].imag.upper
        checks+=2

    # Raw Strassen is algebraically exact and must match classical integer GEMM.
    mn=64 if full else 32
    A=[[rnd.randint(-1000,1000) for _ in range(mn)] for _ in range(mn)]
    B=[[rnd.randint(-1000,1000) for _ in range(mn)] for _ in range(mn)]
    assert matmul_strassen_int(A,B,threshold=16)==matmul_classical_int(A,B); checks+=1

    # Integrated exact-dyadic Matrix path checks exact rational targets.
    md=24 if full else 12
    A0=[[Fraction(((i*7+j*5)%17)-8,64) for j in range(md)] for i in range(md)]
    B0=[[Fraction(((i*11+j*3)%19)-9,128) for j in range(md)] for i in range(md)]
    MA=Matrix(A0,bits=bits); MB=Matrix(B0,bits=bits); MC=MA@MB
    for i,j in ((0,0),(md//2,md//3),(md-1,md-1)):
        x=sum(A0[i][k]*B0[k][j] for k in range(md))
        assert MC[i,j].lower<=x<=MC[i,j].upper; checks+=1
    return checks


def _parity_19_audit(full: bool = False) -> int:
    """0.19 audit: Newton power series and recursive/verified dense solves."""
    from fractions import Fraction
    import math
    from .series import Series
    from .linalg import Matrix
    from .core import Interval
    from .fast_matrix import (
        matmul_classical_int, matmul_blocked_int, matmul_waksman_int,
        matmul_strassen_int, matmul_int,
    )

    checks=0; bits=112 if full else 88
    n=192 if full else 96

    f=Series([1,1]+[0]*(n-2),length=n,bits=bits)
    q=f.inverse()
    for k in (0,1,2,3,n//2,n-1):
        assert q[k].contains(1 if k%2==0 else -1); checks+=1
    prod=f*q
    for k in (0,1,2,n//3,n-1):
        target=1 if k==0 else 0
        assert prod[k].contains(target); checks+=1

    ex=Series([0,1]+[0]*(n-2),length=n,bits=bits).exp()
    for k in (0,1,2,5,10,20 if n>20 else n-1):
        assert ex[k].contains(Fraction(1,math.factorial(k))); checks+=1

    lg=f.log()
    for k in (0,1,2,3,7,15):
        target=Fraction(0) if k==0 else Fraction(1 if k%2 else -1,k)
        assert lg[k].contains(target); checks+=1

    sq=f.sqrt(); ident=sq*sq
    for k in (0,1,2,n//2,n-1):
        assert ident[k].contains(1 if k in (0,1) else 0); checks+=1
    rs=f.rsqrt(); ident2=(rs*rs)*f
    for k in (0,1,2,n//2,n-1):
        assert ident2[k].contains(1 if k==0 else 0); checks+=1

    # All exact integer matrix engines agree.
    mn=24 if full else 15
    A=[[((1<<300)+(i*17+j*5+1))*(-1 if (i+j)&1 else 1) for j in range(mn)] for i in range(mn)]
    B=[[((1<<299)+(i*11+j*7+1))*(-1 if (i*2+j)&1 else 1) for j in range(mn)] for i in range(mn)]
    ref=matmul_classical_int(A,B)
    assert matmul_blocked_int(A,B,block=6)==ref; checks+=1
    assert matmul_waksman_int(A,B)==ref; checks+=1
    # Strassen on a power-of-two exact matrix.
    sn=32 if full else 16
    SA=[r[:sn] for r in A[:sn]] if mn>=sn else [[((i*9+j*5)%31)-15 for j in range(sn)] for i in range(sn)]
    SB=[r[:sn] for r in B[:sn]] if mn>=sn else [[((i*7+j*11)%29)-14 for j in range(sn)] for i in range(sn)]
    sref=matmul_classical_int(SA,SB)
    assert matmul_strassen_int(SA,SB,threshold=8)==sref; checks+=1
    assert matmul_int(SA,SB)==sref; checks+=1

    # Recursive Schur-complement solve and inverse.
    dn=24 if full else 12
    D=Matrix([[dn+5 if i==j else Fraction(((i*3+j*5)%7)-3,20) for j in range(dn)] for i in range(dn)],bits=bits)
    bv=[Fraction(i+1,11) for i in range(dn)]
    xv=D.solve_recursive(bv,cutoff=4)
    AX=D@Matrix([[v] for v in xv],bits=bits)
    for i in (0,dn//3,2*dn//3,dn-1):
        assert AX[i,0].contains(bv[i]); checks+=1
    inv=D.inverse_recursive(cutoff=4); P=D@inv
    for i,j in ((0,0),(0,dn-1),(dn//2,dn//2),(dn-1,dn-1)):
        assert P[i,j].contains(1 if i==j else 0); checks+=1

    # Neumann/contraction solve for an interval-valued family.
    F=Matrix([[Interval.bounds('3.999999','4.000001',bits),1],[2,3]],bits=bits)
    fx,cert=F.solve_fast([1,2],return_certificate=True)
    assert cert['gamma'] < 1; checks+=1
    FAX=F@Matrix([[fx[0]],[fx[1]]],bits=bits)
    assert FAX[0,0].contains(1); checks+=1
    assert FAX[1,0].contains(2); checks+=1

    if full:
        # Additional general-coefficient Newton identities.
        gn=256
        aa=[Fraction(1)]+[Fraction((7*k)%17-8,101) for k in range(1,gn)]
        G=Series(aa,length=gn,bits=bits); GI=G.inverse(); GP=G*GI
        for k in (0,1,17,63,127,255):
            assert GP[k].contains(1 if k==0 else 0); checks+=1
        # Auto large solve follows a certified path and contains the RHS.
        an=32
        AM=Matrix([[an+5 if i==j else Fraction(((i*3+j*5)%7)-3,20) for j in range(an)] for i in range(an)],bits=bits)
        ab=[Fraction(i+1,13) for i in range(an)]
        ax=AM.solve_auto(ab); AR=AM@Matrix([[v] for v in ax],bits=bits)
        for i in (0,7,15,23,31):
            assert AR[i,0].contains(ab[i]); checks+=1
    return checks



def _parity_20_audit(full: bool = False) -> int:
    """0.20 audit: middle products, relaxed Newton, block interval GEMM, tuning isolation."""
    from fractions import Fraction
    import math
    from .series import Series
    from .linalg import Matrix
    from .core import Interval
    from .fast_convolution import convolution_exact, convolution_middle_exact
    from .tuning import PerformanceProfile, set_active_profile, clear_active_profile

    checks=0; bits=112 if full else 88
    # Exact middle products across low/interior/high windows.
    na=160 if full else 80; nb=137 if full else 67
    a=[((17*i+3)%47)-23 for i in range(na)]
    b=[((11*i+5)%43)-21 for i in range(nb)]
    ref=convolution_exact(a,b)
    windows=((0,17),(na//3,na//3+29),(na-5,na+23),(len(ref)-31,len(ref)))
    for lo,hi in windows:
        assert convolution_middle_exact(a,b,lo,hi)==ref[lo:hi]; checks+=1

    # Series middle product and relaxed reciprocal identity.
    n=320 if full else 160
    A=Series([Fraction((7*k)%19-9,101) for k in range(n)],length=n,bits=bits)
    B=Series([Fraction((5*k)%17-8,103) for k in range(n)],length=n,bits=bits)
    P=A*B; M=A.middle_product(B,n//4,3*n//4)
    for j in (0,3,len(M)//2,len(M)-1):
        x=M[j]; y=P[n//4+j]
        assert x.lower<=y.lower and y.upper<=x.upper; checks+=1

    F=Series([1]+[Fraction((7*k)%17-8,101) for k in range(1,n)],length=n,bits=bits)
    Q=F.inverse(method='newton'); I=F*Q
    for k in (0,1,2,n//4,n//2,n-1):
        assert I[k].contains(1 if k==0 else 0); checks+=1

    # Relaxed exp / sqrt / rsqrt identities.
    en=192 if full else 96
    E=Series([0,1]+[0]*(en-2),length=en,bits=bits).exp(method='newton')
    for k in (0,1,2,5,10,20):
        assert E[k].contains(Fraction(1,math.factorial(k))); checks+=1
    G=Series([1,1]+[0]*(en-2),length=en,bits=bits)
    S=G.sqrt(method='newton'); SI=S*S
    for k in (0,1,2,en//2,en-1):
        assert SI[k].contains(1 if k in (0,1) else 0); checks+=1
    R=G.rsqrt(method='newton'); RI=(R*R)*G
    for k in (0,1,2,en//2,en-1):
        assert RI[k].contains(1 if k==0 else 0); checks+=1

    # Exact-hull block interval GEMM agrees with the direct historical path at
    # a small size below the auto threshold.
    mn=12 if full else 8; w=Fraction(1,1000)
    X=Matrix([[Interval.bounds(Fraction(((i*5+j*7)%17)-8,4)-w,
                                Fraction(((i*5+j*7)%17)-8,4)+w,bits)
               for j in range(mn)] for i in range(mn)],bits=bits)
    Y=Matrix([[Interval.bounds(Fraction(((i*11+j*3)%19)-9,5)-w,
                                Fraction(((i*11+j*3)%19)-9,5)+w,bits)
               for j in range(mn)] for i in range(mn)],bits=bits)
    direct=X@Y; block=X.matmul_block_hull(Y,block=4)
    for i,j in ((0,0),(1,mn-1),(mn//2,mn//3),(mn-1,mn-1)):
        assert (direct[i,j].lo,direct[i,j].hi)==(block[i,j].lo,block[i,j].hi); checks+=1

    # Midpoint-radius path must contain the tighter exact hull.
    mid=X.matmul_midrad(Y)
    for i,j in ((0,0),(mn//2,mn//2),(mn-1,0)):
        assert mid[i,j].lower<=block[i,j].lower<=block[i,j].upper<=mid[i,j].upper; checks+=1

    # Workload tuning may change algorithm choice but not exact results.
    ca=[((13*i+1)%41)-20 for i in range(80)]
    cb=[((7*i+3)%37)-18 for i in range(80)]
    cref=convolution_exact(ca,cb,method='schoolbook')
    set_active_profile(PerformanceProfile(convolution_overrides={(64,64,32):'karatsuba'},
                                          series_thresholds={'inverse':1}))
    try:
        assert convolution_exact(ca,cb)==cref; checks+=1
        T=Series([1,1]+[0]*46,length=48,bits=bits)
        TQ=T.inverse(); TP=T*TQ
        assert TP[0].contains(1) and all(TP[k].contains(0) for k in range(1,48)); checks+=1
    finally:
        clear_active_profile()

    if full:
        # Larger positive interval matrix exercises the automatic exact-hull
        # sign-block dispatch and must match the explicit block method.
        pn=32; ww=Fraction(1,50)
        H=Matrix([[Interval.bounds(Fraction((i+j)%7+2,3)-ww,
                                    Fraction((i+j)%7+2,3)+ww,bits)
                   for j in range(pn)] for i in range(pn)],bits=bits)
        auto=H@H; hb=H.matmul_block_hull(H)
        for i,j in ((0,0),(3,7),(16,16),(31,31)):
            assert (auto[i,j].lo,auto[i,j].hi)==(hb[i,j].lo,hb[i,j].hi); checks+=1
    return checks


def _parity_21_audit(full: bool = False) -> int:
    """0.21 audit: HQZ series kernels and exact sign-known matrix hulls."""
    import random
    from fractions import Fraction
    from .series import Series
    from .linalg import Matrix
    from .core import Interval
    from .complex import ComplexBall
    from .fast_convolution import (
        convolution_middle_hqz, convolution_window_schoolbook,
        interval_convolution_center_radius_middle,
        interval_convolution_center_radius_range,
    )
    from .fast_matrix import (
        _interval_product_num_bounds,
        interval_matmul_signknown_hull_raw, interval_matmul_block_hull_raw,
        interval_matmul_midrad_raw, _signknown_gemm_profitable,
        complex_interval_matmul_signknown_hull_raw,
        complex_interval_matmul_midrad_raw, complex_signknown_gemm_profitable,
    )

    checks=0
    rng=random.Random(20261114)

    # 1. HQZ exact middle product. Verify every returned integer coefficient,
    # including odd/even and non-power-of-two sizes and large signed operands.
    ns=(1,2,3,5,8,15,16,17,31,32,33,63,64,65,96,127,128,129,192,257,384,512) if full else (1,3,8,17,32,65,96,129)
    reps=3 if full else 1
    for n in ns:
        for rep in range(reps):
            b=19 + ((n+rep)%5)*37
            y=[]; z=[]
            for _ in range(n):
                mag=rng.getrandbits(b)
                y.append(-mag if rng.getrandbits(1) else mag)
            for _ in range(2*n-1):
                mag=rng.getrandbits(b+11)
                z.append(-mag if rng.getrandbits(1) else mag)
            got=convolution_middle_hqz(y,z)
            ref=convolution_window_schoolbook(y,z,n-1,2*n-1)
            assert len(got)==n
            for x,y0 in zip(got,ref):
                assert x==y0; checks+=1

    # 2. Interval HQZ lifting must exactly reproduce the established
    # midpoint-radius window formula, coefficient by coefficient.
    ins=(3,8,17,33,65,96,129) if full else (3,17,65)
    for n in ins:
        slo=[]; shi=[]; llo=[]; lhi=[]
        for _ in range(n):
            c=rng.randint(-10_000,10_000); r=rng.randint(0,100)
            slo.append(c-r); shi.append(c+r)
        for _ in range(2*n-1):
            c=rng.randint(-10_000,10_000); r=rng.randint(0,100)
            llo.append(c-r); lhi.append(c+r)
        hlo,hhi=interval_convolution_center_radius_middle(slo,shi,llo,lhi)
        rlo,rhi=interval_convolution_center_radius_range(slo,shi,llo,lhi,n-1,2*n-1)
        for a,b,c,d in zip(hlo,hhi,rlo,rhi):
            assert a==c and b==d; checks+=2

    # 3. Newton/series identities, including partial final doublings. These
    # lengths force both exact doubling and non-power-of-two terminal steps.
    lengths=(65,96,129,193,257,384) if full else (65,129,193)
    bits=128 if full else 96
    for n in lengths:
        F=Series([1]+[Fraction((7*k)%17-8,257) for k in range(1,n)],length=n,bits=bits)
        Q=F.inverse(method='newton'); P=F*Q
        idx=sorted(set((0,1,2,n//4,n//2,n-2,n-1)))
        for k in idx:
            assert P[k].contains(1 if k==0 else 0); checks+=1

        Earg=Series([0]+[Fraction((3*k)%11-5,521) for k in range(1,n)],length=n,bits=bits)
        E=Earg.exp(method='newton')
        lhs=E.derivative(); rhs=Earg.derivative()*E
        for k in sorted(set((0,1,n//4,n//2,n-2))):
            assert max(lhs[k].lo,rhs[k].lo) <= min(lhs[k].hi,rhs[k].hi); checks+=1

        Sarg=Series([1]+[Fraction((5*k)%13-6,4096) for k in range(1,n)],length=n,bits=bits)
        SQ=Sarg.sqrt(method='newton'); SQ2=SQ*SQ
        RS=Sarg.rsqrt(method='newton'); RSP=(RS*RS)*Sarg
        for k in idx:
            assert max(SQ2[k].lo,Sarg[k].lo) <= min(SQ2[k].hi,Sarg[k].hi); checks+=1
            assert RSP[k].contains(1 if k==0 else 0); checks+=1

        # Division and log remain on the tighter Stage-2 route. Audit the
        # defining identities directly so rejected MP-divide cannot silently
        # replace them with a wider production result.
        D=Series([1]+[Fraction((11*k)%19-9,1021) for k in range(1,n)],length=n,bits=bits)
        V=F/D; VP=V*D
        for k in idx:
            assert max(VP[k].lo,F[k].lo) <= min(VP[k].hi,F[k].hi); checks+=1
        L=D.log(method='newton'); LD=L.derivative(); LR=D.derivative()*D.inverse(method='newton')
        for k in sorted(set((0,1,n//4,n//2,n-2))):
            assert max(LD[k].lo,LR[k].lo) <= min(LD[k].hi,LR[k].hi); checks+=1

    def real_scalar_raw(alo,ahi,blo,bhi):
        nr=len(alo); inner=len(blo); nc=len(blo[0])
        lo=[[0]*nc for _ in range(nr)]; hi=[[0]*nc for _ in range(nr)]
        for i in range(nr):
            for k in range(inner):
                al,ah=alo[i][k],ahi[i][k]
                for j in range(nc):
                    pl,ph=_interval_product_num_bounds(al,ah,blo[k][j],bhi[k][j])
                    lo[i][j]+=pl; hi[i][j]+=ph
        return lo,hi

    def signknown_real(shape,bwidth,seed):
        nr,inner,nc=shape; rr=random.Random(seed)
        def mat(r,c):
            lo=[]; hi=[]
            base=1 << max(2,bwidth-2)
            for i in range(r):
                lr=[]; hr=[]
                for j in range(c):
                    sg=-1 if ((i*7+j*11+rr.randrange(2))&1) else 1
                    mn=base + rr.getrandbits(max(1,bwidth-4))
                    w=rr.randrange(0,17)
                    if sg>0: lr.append(mn); hr.append(mn+w)
                    else: lr.append(-mn-w); hr.append(-mn)
                lo.append(lr); hi.append(hr)
            return lo,hi
        alo,ahi=mat(nr,inner); blo,bhi=mat(inner,nc)
        return alo,ahi,blo,bhi

    # 4. Real sign-known mixed-sign kernel is bit-for-bit the historical hull.
    rshapes=((3,5,4),(7,6,8),(16,16,16),(32,32,32)) if full else ((3,5,4),(16,16,16))
    rbands=(128,384,512,768) if full else (128,512)
    for si,shape in enumerate(rshapes):
        for bw in rbands:
            # Avoid duplicating the most expensive combinations while still
            # exercising a routed 32^3 high-bit tile in full mode.
            if shape==(32,32,32) and bw not in (384,512):
                continue
            raw=signknown_real(shape,bw,31000+si*1000+bw)
            got=interval_matmul_signknown_hull_raw(*raw)
            ref=real_scalar_raw(*raw)
            for G,R in zip(got,ref):
                for gr,rr0 in zip(G,R):
                    for x,y0 in zip(gr,rr0):
                        assert x==y0; checks+=1

    # Endpoint zero belongs to sign-known; strict zero crossing does not.
    zraw=signknown_real((8,8,8),384,4242)
    zraw[0][0][0]=0; zraw[1][0][0]=7
    zraw[2][0][1]=-9; zraw[3][0][1]=0
    got=interval_matmul_signknown_hull_raw(*zraw); ref=real_scalar_raw(*zraw)
    for G,R in zip(got,ref):
        for gr,rr0 in zip(G,R):
            for x,y0 in zip(gr,rr0):
                assert x==y0; checks+=1

    # Strict crossing must fall back in the block dispatcher and preserve the
    # historical scalar hull exactly.
    xraw=signknown_real((16,16,16),512,5151)
    xraw[0][0][0]=-5; xraw[1][0][0]=7
    block=interval_matmul_block_hull_raw(*xraw,block=16)
    ref=real_scalar_raw(*xraw)
    for G,R in zip(block,ref):
        for gr,rr0 in zip(G,R):
            for x,y0 in zip(gr,rr0):
                assert x==y0; checks+=1

    # Real deterministic profitability boundaries from measured Stage-3 data.
    for bw,dim,expected in ((256,32,False),(384,16,False),(384,32,True),(512,16,True),(768,16,True)):
        raw=signknown_real((dim,dim,dim),bw,61000+bw+dim)
        assert _signknown_gemm_profitable(*raw) is expected; checks+=1

    def complex_scalar_raw(arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi):
        nr=len(arlo); inner=len(brlo); nc=len(brlo[0])
        rlo=[[0]*nc for _ in range(nr)]; rhi=[[0]*nc for _ in range(nr)]
        ilo=[[0]*nc for _ in range(nr)]; ihi=[[0]*nc for _ in range(nr)]
        for i in range(nr):
            for k in range(inner):
                arl,arh,ail,aih=arlo[i][k],arhi[i][k],ailo[i][k],aihi[i][k]
                for j in range(nc):
                    brl,brh,bil,bih=brlo[k][j],brhi[k][j],bilo[k][j],bihi[k][j]
                    p1l,p1h=_interval_product_num_bounds(arl,arh,brl,brh)
                    p2l,p2h=_interval_product_num_bounds(ail,aih,bil,bih)
                    p3l,p3h=_interval_product_num_bounds(arl,arh,bil,bih)
                    p4l,p4h=_interval_product_num_bounds(ail,aih,brl,brh)
                    rlo[i][j]+=p1l-p2h; rhi[i][j]+=p1h-p2l
                    ilo[i][j]+=p3l+p4l; ihi[i][j]+=p3h+p4h
        return rlo,rhi,ilo,ihi

    def signknown_complex(shape,bwidth,seed,broad=False):
        nr,inner,nc=shape; rr=random.Random(seed)
        def mat(r,c):
            lo=[]; hi=[]; base=1 << max(2,bwidth-2)
            for i in range(r):
                lr=[]; hr=[]
                for j in range(c):
                    sg=-1 if rr.getrandbits(1) else 1
                    mn=base + rr.getrandbits(max(1,bwidth-4))
                    w=rr.randrange(0, max(2,mn//8)) if broad else rr.randrange(0,9)
                    if sg>0: lr.append(mn); hr.append(mn+w)
                    else: lr.append(-mn-w); hr.append(-mn)
                lo.append(lr); hi.append(hr)
            return lo,hi
        arlo,arhi=mat(nr,inner); ailo,aihi=mat(nr,inner)
        brlo,brhi=mat(inner,nc); bilo,bihi=mat(inner,nc)
        return arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi

    # 5. Complex exact sign-known hull. Raw output uses denominator 4*S^2,
    # while the scalar historical oracle uses S^2, hence the factor four.
    cshapes=((3,4,5),(8,7,6),(16,16,16)) if full else ((3,4,5),(8,7,6))
    for si,shape in enumerate(cshapes):
        for bw in ((128,512,768) if full else (128,512)):
            raw=signknown_complex(shape,bw,71000+si*1000+bw,broad=(shape[0]<=8))
            got=complex_interval_matmul_signknown_hull_raw(*raw)
            ref=complex_scalar_raw(*raw)
            mid=complex_interval_matmul_midrad_raw(*raw)
            for q,(G,R) in enumerate(zip(got,ref)):
                for gr,rr0 in zip(G,R):
                    for x,y0 in zip(gr,rr0):
                        assert x==4*y0; checks+=1
            for gl,gh,ml,mh in ((got[0],got[1],mid[0],mid[1]),(got[2],got[3],mid[2],mid[3])):
                for glr,ghr,mlr,mhr in zip(gl,gh,ml,mh):
                    for a,b,c,d in zip(glr,ghr,mlr,mhr):
                        assert c <= a <= b <= d; checks+=1

    # Complex deterministic auto-gate boundaries. 1024-bit 32x32 is a
    # measured losing region and must remain excluded.
    for bw,dim,expected in ((512,16,False),(512,32,True),(768,16,True),(1024,32,False)):
        raw=signknown_complex((dim,dim,dim),bw,81000+bw+dim)
        assert complex_signknown_gemm_profitable(*raw) is expected; checks+=1

    if full:
        # 6. One end-to-end complex automatic dispatch equality check in a
        # measured winning region. Construct narrow component boxes directly
        # on the fixed grid so the public Matrix route must agree with the
        # explicit exact-hull method after outward rounding.
        cbits=512; cn=32; S=1<<cbits; cr=random.Random(9090)
        def ziv(i,j):
            def iv(t):
                sg=-1 if ((i*5+j*7+t+cr.randrange(2))&1) else 1
                mn=(S>>3)+cr.randrange(1,1024); w=cr.randrange(0,5)
                return Interval(mn,mn+w,cbits) if sg>0 else Interval(-mn-w,-mn,cbits)
            return ComplexBall(iv(0),iv(1))
        A=Matrix([[ziv(i,j) for j in range(cn)] for i in range(cn)])
        B=Matrix([[ziv(i+cn,j) for j in range(cn)] for i in range(cn)])
        auto=A@B; exact=A.matmul_complex_signknown_hull(B)
        for i,j in ((0,0),(3,7),(16,16),(31,31)):
            a=auto[i,j]; e=exact[i,j]
            assert (a.real.lo,a.real.hi,a.imag.lo,a.imag.hi)==(e.real.lo,e.real.hi,e.imag.lo,e.imag.hi); checks+=4

    return checks


def _parity_22_audit(full: bool = False) -> int:
    """0.22 audit: relaxed quotient/log correction and quality gates."""
    import random
    from fractions import Fraction
    from .series import Series
    from .core import Interval

    checks=0
    rng=random.Random(20261114022)

    def exact_quotient(a,b):
        q=[]
        for n in range(len(b)):
            t=sum(a[k]*q[n-k] for k in range(1,n+1))
            q.append((b[n]-t)/a[0])
        return q

    def width(s):
        return sum(x.hi-x.lo for x in s.coeffs)

    # 1. Independent exact-Fraction containment for the relaxed quotient.
    lengths=(8,17,33,65,96,129) if full else (8,17,33,65)
    reps=4 if full else 2
    for n in lengths:
        bits=48
        S=1<<bits
        for _ in range(reps):
            ar=[S]+[rng.randint(-(S>>7),(S>>7)) for _ in range(n-1)]
            br=[rng.randint(-(S>>5),(S>>5)) for _ in range(n)]
            A=Series([Interval(x,x,bits) for x in ar],length=n,bits=bits)
            B=Series([Interval(x,x,bits) for x in br],length=n,bits=bits)
            Q=B._divide_relaxed(A)
            aq=[Fraction(x,S) for x in ar]; bq=[Fraction(x,S) for x in br]
            ref=exact_quotient(aq,bq)
            for x,v in zip(Q.coeffs,ref):
                assert x.contains(v); checks+=1

    # 2. Sample exact points from narrow interval boxes and verify containment.
    box_lengths=(8,16,24,32) if full else (8,16)
    samples=8 if full else 3
    for n in box_lengths:
        bits=40; S=1<<bits
        ac=[Interval(S-2,S+2,bits)]
        bc=[]
        for _ in range(1,n):
            c=rng.randint(-(S>>8),(S>>8)); w=rng.randint(0,4); ac.append(Interval(c-w,c+w,bits))
        for _ in range(n):
            c=rng.randint(-(S>>5),(S>>5)); w=rng.randint(0,4); bc.append(Interval(c-w,c+w,bits))
        A=Series(ac,length=n,bits=bits); B=Series(bc,length=n,bits=bits); Q=B._divide_relaxed(A)
        for _ in range(samples):
            av=[]; bv=[]
            for x in ac:
                raw=rng.choice((x.lo,x.hi,(x.lo+x.hi)//2)); av.append(Fraction(raw,S))
            for x in bc:
                raw=rng.choice((x.lo,x.hi,(x.lo+x.hi)//2)); bv.append(Fraction(raw,S))
            ref=exact_quotient(av,bv)
            for x,v in zip(Q.coeffs,ref):
                assert x.contains(v); checks+=1

    # 3. Defining residual enclosure, including non-power-of-two terminal steps.
    rlengths=(65,129,193,257,385,513) if full else (65,129,257)
    for n in rlengths:
        bits=96
        A=Series([1]+[Fraction((5*k)%17-8,256) for k in range(1,n)],length=n,bits=bits)
        B=Series([1]+[Fraction((11*k)%23-11,64) for k in range(1,n)],length=n,bits=bits)
        Q=B._divide_relaxed(A); P=A*Q
        for p,b in zip(P.coeffs,B.coeffs):
            assert p.lo<=b.lo and b.hi<=p.hi; checks+=1

    # 4. Quality-aware dispatch. Tiny denominator perturbations must retain the
    # old 0.21 route. Measured routed regions must not widen the enclosure.
    for n in ((256,512,1024) if full else (256,512)):
        bits=80; S=1<<bits
        tiny=Series([Interval(S,S,bits)]+[Interval(1,1,bits)]*(n-1),length=n,bits=bits)
        num=Series([Interval(S>>4,S>>4,bits)]*n,length=n,bits=bits)
        assert not num._division_relaxed_gate(tiny); checks+=1
        old=num*tiny.inverse(); auto=num/tiny
        for k in (0,1,n//2,n-1):
            assert (old[k].lo,old[k].hi)==(auto[k].lo,auto[k].hi); checks+=1

        den=Series([Interval(S,S,bits)]+[Interval(((-1)**k)*(S>>8),((-1)**k)*(S>>8),bits) for k in range(1,n)],length=n,bits=bits)
        rich=Series([Interval(((-1)**k)*(S>>5),((-1)**k)*(S>>5),bits) for k in range(n)],length=n,bits=bits)
        if n>=512:
            assert rich._division_relaxed_gate(den); checks+=1
            new=rich._divide_relaxed(den); old=rich*den.inverse()
            assert width(new)<=width(old); checks+=1

    # 5. Log-specific gate and defining identity.
    for n in ((256,512,1024) if full else (256,512)):
        bits=96; S=1<<bits
        A=Series([Interval(S,S,bits)]+[Interval(((-1)**k)*(S>>8),((-1)**k)*(S>>8),bits) for k in range(1,n)],length=n,bits=bits)
        assert A._log_relaxed_gate(); checks+=1
        L=A.log(); D=L.derivative(); R=A.derivative()*A.inverse(method='newton')
        for k in (0,1,n//4,n//2,n-2):
            assert max(D[k].lo,R[k].lo)<=min(D[k].hi,R[k].hi); checks+=1
        old=(A.derivative()*A.inverse()).integral(A.coeffs[0].log())
        assert width(L)<=width(old); checks+=1

    return checks


def _parity_23_audit(full: bool = False) -> int:
    """0.23 audit: whole-matrix sign-known exact-hull dispatch."""
    import random
    from .fast_matrix import (
        _matrix_max_bits, _whole_signknown_gemm_profitable,
        interval_matmul_block_hull_raw, interval_matmul_signknown_hull_raw,
    )

    checks=0

    def signknown(shape, nominal_bits, seed):
        nr,inner,nc=shape
        rr=random.Random(seed)
        base=1 << max(2, nominal_bits-4)
        def mat(r,c):
            lo=[]; hi=[]
            for _ in range(r):
                lr=[]; hr=[]
                for _ in range(c):
                    mag=base + rr.getrandbits(max(8,nominal_bits-6))
                    width=rr.randrange(0,5)
                    if rr.getrandbits(1):
                        l,h=mag,mag+width
                    else:
                        l,h=-(mag+width),-mag
                    lr.append(l); hr.append(h)
                lo.append(lr); hi.append(hr)
            return lo,hi
        alo,ahi=mat(nr,inner); blo,bhi=mat(inner,nc)
        return alo,ahi,blo,bhi

    # 1. Deterministic gate boundaries.  These bands are deliberately
    # conservative and square-only because rectangular crossover was observed
    # to be non-monotone on the certification host.
    boundary_cases=(
        (256,64,False),(256,96,True),
        (320,32,False),(320,64,True),
        (384,64,False),(384,96,True),
        (512,128,False),
    )
    for bits,n,expected in boundary_cases:
        raw=signknown((n,n,n),bits,230000+bits+n)
        assert _matrix_max_bits(raw[0]+raw[1],raw[2]+raw[3]) > 0; checks+=1
        assert _whole_signknown_gemm_profitable(*raw) is expected; checks+=1

    rect=signknown((64,96,64),320,231111)
    assert not _whole_signknown_gemm_profitable(*rect); checks+=1

    # 2. The whole-matrix route must reproduce the exact same rectangular hull
    # as the explicit sign-known identity, coefficient by coefficient.
    cases=((320,64),) if not full else (
        (256,96),(256,128),(320,64),(320,96),(384,96),(384,128),
    )
    for ci,(bits,n) in enumerate(cases):
        raw=signknown((n,n,n),bits,240000+ci*1000+bits+n)
        assert _whole_signknown_gemm_profitable(*raw); checks+=1
        got=interval_matmul_block_hull_raw(*raw,block=32)
        ref=interval_matmul_signknown_hull_raw(*raw)
        for G,R in zip(got,ref):
            for gr,rr0 in zip(G,R):
                for x,y in zip(gr,rr0):
                    assert x==y; checks+=1

    return checks


def _parity_24_audit(full: bool = False) -> int:
    """0.24 audit: proof-neutral per-host whole-GEMM calibration hooks."""
    import random
    from .tuning import PerformanceProfile, set_active_profile, clear_active_profile
    from .fast_matrix import (
        _whole_signknown_gemm_profitable,
        interval_matmul_block_hull_raw, interval_matmul_signknown_hull_raw,
    )

    checks=0

    def signknown(shape, bits, seed):
        nr,inner,nc=shape
        rr=random.Random(seed)
        base=1 << (bits-1)
        def box(r,c):
            lo=[]; hi=[]
            for _ in range(r):
                lr=[]; hr=[]
                for _ in range(c):
                    mag=base+rr.randrange(1<<18); width=rr.randrange(4)
                    if rr.getrandbits(1): l,h=mag,mag+width
                    else: l,h=-(mag+width),-mag
                    lr.append(l); hr.append(h)
                lo.append(lr); hi.append(hr)
            return lo,hi
        alo,ahi=box(nr,inner); blo,bhi=box(inner,nc)
        return alo,ahi,blo,bhi

    def equal_count(a,b):
        nonlocal checks
        for A,B in zip(a,b):
            for ar,br in zip(A,B):
                for x,y in zip(ar,br):
                    assert x==y; checks+=1

    clear_active_profile()
    # 1. Frozen deterministic defaults remain unchanged without a profile.
    default_cases=(
        ((32,32,32),320,False),
        ((64,64,64),320,True),
        ((32,48,32),320,False),
    )
    for ci,(shape,bits,expected) in enumerate(default_cases):
        raw=signknown(shape,bits,241000+ci)
        assert _whole_signknown_gemm_profitable(*raw) is expected; checks+=1

    # 2. A verified profile may broaden a static-false square case.  The routed
    # result must still equal the explicit exact whole-matrix hull entrywise.
    raw=signknown((32,32,32),320,242001)
    set_active_profile(PerformanceProfile(
        interval_matrix_whole_signknown_overrides={(32,32,32,320):True}))
    try:
        assert _whole_signknown_gemm_profitable(*raw); checks+=1
        got=interval_matmul_block_hull_raw(*raw)
        ref=interval_matmul_signknown_hull_raw(*raw)
        equal_count(got,ref)
    finally:
        clear_active_profile()

    # 3. A profile may also narrow a frozen static-true case.  Explicitly
    # disabling whole routing must preserve the same exact rectangular hull.
    raw=signknown((64,64,64),320,242002)
    set_active_profile(PerformanceProfile(
        interval_matrix_whole_signknown_overrides={(64,64,64,320):False}))
    try:
        assert not _whole_signknown_gemm_profitable(*raw); checks+=1
        got=interval_matmul_block_hull_raw(*raw)
        ref=interval_matmul_signknown_hull_raw(*raw)
        equal_count(got,ref)
    finally:
        clear_active_profile()

    # 4. Shape-specific keys must not leak square decisions into rectangles.
    sq=signknown((32,32,32),320,242003)
    rect=signknown((32,48,32),320,242004)
    set_active_profile(PerformanceProfile(
        interval_matrix_whole_signknown_overrides={(32,32,32,320):True}))
    try:
        assert _whole_signknown_gemm_profitable(*sq); checks+=1
        assert not _whole_signknown_gemm_profitable(*rect); checks+=1
    finally:
        clear_active_profile()

    # 5. New general integer-GEMM profiles are shape-specific.  A 64-square
    # calibration must not leak into 96-square or rectangular products.  Legacy
    # manual profiles remain square-only for backward compatibility.
    from .tuning import matrix_override
    set_active_profile(PerformanceProfile(
        matrix_overrides={(64,64,64,256):'strassen'},
        matrix_shape_overrides={(64,64,64,256):'strassen'}))
    try:
        assert matrix_override(64,64,64,256)=='strassen'; checks+=1
        assert matrix_override(96,96,96,256) is None; checks+=1
        assert matrix_override(64,96,64,256) is None; checks+=1
    finally:
        clear_active_profile()
    set_active_profile(PerformanceProfile(matrix_overrides={(64,64,64,256):'strassen'}))
    try:
        assert matrix_override(96,96,96,256)=='strassen'; checks+=1
        assert matrix_override(64,96,64,256) is None; checks+=1
    finally:
        clear_active_profile()

    # 6. The calibration reference path is profile-independent.  This prevents
    # a candidate decision from benchmarking against itself.
    cases=((32,32,32),(32,48,32)) if not full else (
        (32,32,32),(32,48,32),(64,64,64),(64,96,64),(96,64,96)
    )
    for ci,shape in enumerate(cases):
        raw=signknown(shape,320,243000+ci)
        set_active_profile(PerformanceProfile(
            interval_matrix_whole_signknown_overrides={
                (16*((shape[0]+15)//16),16*((shape[1]+15)//16),16*((shape[2]+15)//16),320):True
            }))
        try:
            tiled=interval_matmul_block_hull_raw(*raw,_allow_whole=False)
        finally:
            clear_active_profile()
        whole=interval_matmul_signknown_hull_raw(*raw)
        equal_count(tiled,whole)

    return checks


def _parity_25_audit(full: bool = False) -> int:
    """0.25 audit: fused radius convolutions and streaming low Kronecker."""
    import random
    from .fast_convolution import (
        convolution_schoolbook, convolution_window_schoolbook,
        convolution_kronecker, convolution_middle_hqz,
        interval_convolution_center_radius,
        interval_convolution_center_radius_range,
        interval_convolution_center_radius_middle,
        interval_square_center_radius_range,
        complex_interval_convolution_center_radius,
        complex_interval_convolution_center_radius_range,
    )

    checks=0
    def box(n,bits,seed):
        rr=random.Random(seed); lim=1 << (bits-2)
        lo=[]; hi=[]
        for _ in range(n):
            x=rr.randrange(-lim,lim); w=rr.randrange(5)
            lo.append(x); hi.append(x+w)
        return lo,hi
    def eqv(a,b):
        nonlocal checks
        assert len(a)==len(b)
        for x,y in zip(a,b):
            assert x==y; checks+=1
    def eqtuple(a,b):
        assert len(a)==len(b)
        for x,y in zip(a,b): eqv(x,y)

    # 1. Streaming low-half Kronecker must be exact for signed inputs,
    # including odd and non-power-of-two lengths.
    sizes=(3,7,16,31,64,97) if not full else (2,3,7,16,31,64,97,127,191,256)
    seeds=range(2 if not full else 4)
    for n in sizes:
        for si in seeds:
            rr=random.Random(251000+101*n+si)
            na=n; nb=n+3+(si&1)
            a=[rr.randrange(-(1<<110),1<<110) for _ in range(na)]
            b=[rr.randrange(-(1<<103),1<<103) for _ in range(nb)]
            t=min(n,(na+nb-1+1)//2)
            got=convolution_kronecker(a,b,truncate=t)
            ref=convolution_schoolbook(a,b,truncate=t)
            eqv(got,ref)

    # 2. Real full/range midpoint-radius fusion equals the unfused formula.
    real_sizes=(9,24,47,80) if not full else (7,16,31,64,96,127)
    for ci,n in enumerate(real_sizes):
        alo,ahi=box(n,128,252000+ci); blo,bhi=box(n,128,252100+ci)
        ca=[l+h for l,h in zip(alo,ahi)]; ra=[h-l for l,h in zip(alo,ahi)]
        cb=[l+h for l,h in zip(blo,bhi)]; rb=[h-l for l,h in zip(blo,bhi)]
        c=convolution_schoolbook(ca,cb,truncate=n)
        r1=convolution_schoolbook([abs(x) for x in ca],rb,truncate=n)
        r2=convolution_schoolbook(ra,[abs(x) for x in cb],truncate=n)
        r3=convolution_schoolbook(ra,rb,truncate=n)
        rad=[r1[i]+r2[i]+r3[i] for i in range(n)]
        ref=([c[i]-rad[i] for i in range(n)],[c[i]+rad[i] for i in range(n)])
        eqtuple(interval_convolution_center_radius(alo,ahi,blo,bhi,truncate=n),ref)

        nlo=n//3; nhi=n
        cw=convolution_window_schoolbook(ca,cb,nlo,nhi)
        u1=convolution_window_schoolbook([abs(x) for x in ca],rb,nlo,nhi)
        u2=convolution_window_schoolbook(ra,[abs(x) for x in cb],nlo,nhi)
        u3=convolution_window_schoolbook(ra,rb,nlo,nhi)
        rw=[u1[i]+u2[i]+u3[i] for i in range(len(cw))]
        refw=([cw[i]-rw[i] for i in range(len(cw))],[cw[i]+rw[i] for i in range(len(cw))])
        eqtuple(interval_convolution_center_radius_range(alo,ahi,blo,bhi,nlo,nhi),refw)

    # 3. HQZ middle fusion and square fusion are exact algebraic rewrites.
    mid_sizes=(8,17,33) if not full else (8,17,33,65,97)
    for ci,n in enumerate(mid_sizes):
        slo,shi=box(n,120,253000+ci); llo,lhi=box(2*n-1,120,253100+ci)
        cs=[l+h for l,h in zip(slo,shi)]; rs=[h-l for l,h in zip(slo,shi)]
        cl=[l+h for l,h in zip(llo,lhi)]; rl=[h-l for l,h in zip(llo,lhi)]
        c=convolution_window_schoolbook(cs,cl,n-1,2*n-1)
        r1=convolution_window_schoolbook([abs(x) for x in cs],rl,n-1,2*n-1)
        r2=convolution_window_schoolbook(rs,[abs(x) for x in cl],n-1,2*n-1)
        r3=convolution_window_schoolbook(rs,rl,n-1,2*n-1)
        rad=[r1[i]+r2[i]+r3[i] for i in range(n)]
        ref=([c[i]-rad[i] for i in range(n)],[c[i]+rad[i] for i in range(n)])
        eqtuple(interval_convolution_center_radius_middle(slo,shi,llo,lhi),ref)

        nlo=n//2; nhi=n
        cc=convolution_window_schoolbook(cs,cs,nlo,nhi)
        cr=convolution_window_schoolbook([abs(x) for x in cs],rs,nlo,nhi)
        rr=convolution_window_schoolbook(rs,rs,nlo,nhi)
        sr=[2*cr[i]+rr[i] for i in range(len(cc))]
        sref=([cc[i]-sr[i] for i in range(len(cc))],[cc[i]+sr[i] for i in range(len(cc))])
        eqtuple(interval_square_center_radius_range(slo,shi,nlo,nhi),sref)

    # 4. Complex real/imaginary radius fusions equal the historical 12-term
    # radius expression exactly, for both low and interior windows.
    complex_sizes=(8,16,24) if not full else (8,16,24,32,48)
    for ci,n in enumerate(complex_sizes):
        arlo,arhi=box(n,92,254000+ci); ailo,aihi=box(n,92,254100+ci)
        brlo,brhi=box(n,92,254200+ci); bilo,bihi=box(n,92,254300+ci)
        acr=[l+h for l,h in zip(arlo,arhi)]; arr=[h-l for l,h in zip(arlo,arhi)]
        aci=[l+h for l,h in zip(ailo,aihi)]; air=[h-l for l,h in zip(ailo,aihi)]
        bcr=[l+h for l,h in zip(brlo,brhi)]; brr=[h-l for l,h in zip(brlo,brhi)]
        bci=[l+h for l,h in zip(bilo,bihi)]; bir=[h-l for l,h in zip(bilo,bihi)]
        def cref(nlo,nhi):
            conv=(lambda x,y: convolution_schoolbook(x,y,truncate=nhi)) if nlo==0 else \
                 (lambda x,y: convolution_window_schoolbook(x,y,nlo,nhi))
            p=conv(acr,bcr); q=conv(aci,bci)
            ss=conv([x+y for x,y in zip(acr,aci)],[x+y for x,y in zip(bcr,bci)])
            rc=[p[i]-q[i] for i in range(len(p))]; ic=[ss[i]-p[i]-q[i] for i in range(len(p))]
            rrp=(conv([abs(x) for x in acr],brr),conv(arr,[abs(x) for x in bcr]),conv(arr,brr),
                 conv([abs(x) for x in aci],bir),conv(air,[abs(x) for x in bci]),conv(air,bir))
            irp=(conv([abs(x) for x in acr],bir),conv(arr,[abs(x) for x in bci]),conv(arr,bir),
                 conv([abs(x) for x in aci],brr),conv(air,[abs(x) for x in bcr]),conv(air,brr))
            rv=[sum(z[i] for z in rrp) for i in range(len(p))]
            iv=[sum(z[i] for z in irp) for i in range(len(p))]
            return ([rc[i]-rv[i] for i in range(len(p))],[rc[i]+rv[i] for i in range(len(p))],
                    [ic[i]-iv[i] for i in range(len(p))],[ic[i]+iv[i] for i in range(len(p))])
        eqtuple(complex_interval_convolution_center_radius(
            arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi,truncate=n),cref(0,n))
        nlo=n//2
        eqtuple(complex_interval_convolution_center_radius_range(
            arlo,arhi,ailo,aihi,brlo,brhi,bilo,bihi,nlo,n),cref(nlo,n))

    return checks


def _parity_26_audit(full: bool = False) -> int:
    """0.26 audit: exact clipped short products and low-memory window routing."""
    import random
    from .fast_convolution import (
        convolution_schoolbook, convolution_window_schoolbook,
        convolution_exact, convolution_short_mulders, convolution_range_exact,
        convolution_method, _short_product_beta,
        interval_convolution_center_radius_range,
        interval_square_center_radius_range,
    )

    checks=0
    def eqv(a,b):
        nonlocal checks
        assert len(a)==len(b)
        for x,y in zip(a,b):
            assert x==y; checks+=1
    def eqpair(a,b):
        assert len(a)==len(b)==2
        eqv(a[0],b[0]); eqv(a[1],b[1])
    def ints(n,bits,seed):
        rr=random.Random(seed); lim=1 << max(2,bits-2)
        return [rr.randrange(-lim,lim) for _ in range(n)]
    def box(n,bits,seed):
        rr=random.Random(seed); lim=1 << max(2,bits-2)
        lo=[]; hi=[]
        for _ in range(n):
            x=rr.randrange(-lim,lim); w=rr.randrange(5)
            lo.append(x); hi.append(x+w)
        return lo,hi

    # 1. Direct Mulders short products equal schoolbook low products for signed,
    # rectangular, odd, and non-power-of-two geometries.
    cases=(
        (17,23,9,96),(31,47,24,128),(64,71,48,192),(97,113,80,256),
        (127,191,96,384),(256,193,160,512),
    ) if not full else (
        (3,5,2,32),(7,11,6,64),(17,23,9,96),(31,47,24,128),
        (64,71,48,192),(97,113,80,256),(127,191,96,384),
        (191,257,160,448),(256,193,160,512),(383,521,320,768),
        (512,769,384,1024),
    )
    seeds=range(2 if not full else 4)
    for ci,(na,nb,L,bits) in enumerate(cases):
        for si in seeds:
            a=ints(na,bits,261000+101*ci+si)
            b=ints(nb,max(16,bits-7),262000+103*ci+si)
            beta=_short_product_beta(max(bits,bits-7),L) or 0.694
            got=convolution_short_mulders(a,b,L,beta=beta)
            ref=convolution_schoolbook(a,b,truncate=L)
            eqv(got,ref)

    # 2. Static dispatch boundaries are deterministic.  A None result means
    # the frozen 0.25 method remains authoritative for the clipped product.
    gate_cases=(
        (48,1535,None),(48,1536,0.72),
        (64,767,None),(64,768,0.72),
        (128,383,None),(128,384,0.694),(128,768,0.72),
        (192,320,0.65),(192,512,0.68),(192,768,0.62),
        (256,512,0.65),(256,768,0.694),
        (384,320,0.65),(384,512,0.62),(384,768,0.75),
        (512,320,0.65),(512,512,0.694),(512,768,0.68),
    )
    for bits,L,expected in gate_cases:
        got=_short_product_beta(bits,L)
        if expected is None:
            assert got is None
        else:
            assert abs(got-expected) < 1e-15
        checks+=1

    # 3. Automatic clipped routing must equal the frozen explicit full-method
    # route coefficientwise in representative profitable regions.
    auto_cases=((512,128),(1024,128),(512,256),(1024,384),(1024,512))
    if full:
        auto_cases += ((2048,64),(2048,128),(2048,256),(2048,512))
    for ci,(n,bits) in enumerate(auto_cases):
        a=ints(n,bits,263000+ci); b=ints(n,bits,263500+ci)
        L=n
        frozen_method=convolution_method(a,b)
        got=convolution_exact(a,b,truncate=L)
        ref=convolution_exact(a,b,method=frozen_method,truncate=L)
        eqv(got,ref)

    # 4. High and interior windows remain exact.  High windows exercise the
    # reversal identity and therefore the same clipped low-product machinery.
    window_sizes=(64,127,256) if not full else (31,64,127,256,511,768)
    for ci,n in enumerate(window_sizes):
        a=ints(n,192,264000+ci); b=ints(n+17,181,264500+ci)
        total=len(a)+len(b)-1
        windows=((total-n,total),(n//3,n//3+n//2),(0,min(n,total)))
        for nlo,nhi in windows:
            got=convolution_range_exact(a,b,nlo,nhi)
            ref=convolution_window_schoolbook(a,b,nlo,nhi)
            eqv(got,ref)

    # 5. Interval midpoint-radius windows preserve exact raw endpoint parity
    # against the schoolbook kernel, including the square specialization.
    int_sizes=(32,64) if not full else (17,32,64,96,128)
    for ci,n in enumerate(int_sizes):
        alo,ahi=box(n,126,265000+ci); blo,bhi=box(n,126,265500+ci)
        nlo=n//3; nhi=n
        got=interval_convolution_center_radius_range(alo,ahi,blo,bhi,nlo,nhi)
        ref=interval_convolution_center_radius_range(alo,ahi,blo,bhi,nlo,nhi,method='schoolbook')
        eqpair(got,ref)
        got=interval_square_center_radius_range(alo,ahi,nlo,nhi)
        ref=interval_square_center_radius_range(alo,ahi,nlo,nhi,method='schoolbook')
        eqpair(got,ref)

    # 6. Full products are outside the short-product dispatch and remain exact.
    full_sizes=(23,64) if not full else (7,23,64,97,191)
    for ci,n in enumerate(full_sizes):
        a=ints(n,160,266000+ci); b=ints(n+5,153,266500+ci)
        eqv(convolution_exact(a,b),convolution_schoolbook(a,b))

    return checks


def _parity_27_audit(full: bool = False) -> int:
    """0.27 audit: direct clipped interior windows and dispatch boundaries."""
    import random
    from .fast_convolution import (
        convolution_exact, convolution_range_exact, convolution_window_schoolbook,
        _direct_clipped_window_profitable,
        interval_convolution_center_radius_range,
        interval_square_center_radius_range,
    )

    checks=0
    def eqv(a,b):
        nonlocal checks
        assert len(a)==len(b)
        for x,y in zip(a,b):
            assert x==y; checks+=1
    def eqpair(a,b):
        assert len(a)==len(b)==2
        eqv(a[0],b[0]); eqv(a[1],b[1])
    def ints(n,bits,seed):
        rr=random.Random(seed); lim=1 << max(2,bits-2)
        return [rr.randrange(-lim,lim) for _ in range(n)]
    def box(n,bits,seed):
        rr=random.Random(seed); lim=1 << max(2,bits-2)
        lo=[]; hi=[]
        for _ in range(n):
            x=rr.randrange(-lim,lim); w=rr.randrange(5)
            lo.append(x); hi.append(x+w)
        return lo,hi

    # 1. Dispatch geometry is deterministic and deliberately conservative.
    gate_cases=(
        (128,128,32,True),(128,128,33,False),
        (256,256,64,True),(256,256,65,False),
        (512,512,64,True),(512,512,65,False),
        (1024,1024,128,True),(1024,1024,129,False),
        (2048,2048,128,True),(2048,2048,129,False),
        (256,512,64,True),(256,512,65,False),
        (1024,2048,256,True),(1024,2048,257,False),
        (512,767,64,True),(512,767,65,False),
    )
    for na,nb,w,expected in gate_cases:
        assert _direct_clipped_window_profitable(na,nb,w) is expected
        checks+=1

    # 2. Accepted square and rectangular interior windows equal direct
    # schoolbook coefficient columns exactly for signed, wide integers.
    cases=(
        (128,128,32),(256,256,64),(512,512,64),
        (1024,1024,128),(256,512,64),(512,1024,128),
    )
    if full:
        cases += ((2048,2048,128),(1024,2048,256),(383,769,95),(257,1024,64))
    widths=(96,192,384) if not full else (64,96,160,192,256,384,512)
    seeds=range(1 if not full else 2)
    for ci,(na,nb,w) in enumerate(cases):
        for bits in widths:
            for si in seeds:
                a=ints(na,bits,271000+ci*97+bits+si)
                b=ints(nb,max(32,bits-11),271500+ci*101+bits+si)
                total=na+nb-1; nlo=(total-w)//2; nhi=nlo+w
                got=convolution_range_exact(a,b,nlo,nhi)
                ref=convolution_window_schoolbook(a,b,nlo,nhi)
                eqv(got,ref)

    # 3. Arbitrary interior positions inside accepted geometry remain exact.
    rr=random.Random(272000)
    trials=18 if not full else 72
    for ti in range(trials):
        na=rr.choice((96,128,192,256,384,512,768,1024))
        nb=rr.choice((na,2*na))
        cap=(na//4 if nb>=2*na or na<=256 else na//8 if na<=1024 else na//16)
        w=max(1,rr.randint(1,max(1,cap)))
        total=na+nb-1
        nlo=rr.randint(1,total-w-1)
        nhi=nlo+w
        a=ints(na,rr.choice((96,192,384)),272100+ti)
        b=ints(nb,rr.choice((96,192,384)),272500+ti)
        eqv(convolution_range_exact(a,b,nlo,nhi),
            convolution_window_schoolbook(a,b,nlo,nhi))

    # 4. Interval midpoint-radius and square-specialized windows preserve raw
    # endpoint equality to the explicit schoolbook method.
    int_cases=((128,32),(256,64)) if not full else ((96,24),(128,32),(256,64),(512,64),(1024,128))
    for ci,(n,w) in enumerate(int_cases):
        alo,ahi=box(n,126,273000+ci); blo,bhi=box(n,126,273500+ci)
        total=2*n-1; nlo=(total-w)//2; nhi=nlo+w
        got=interval_convolution_center_radius_range(alo,ahi,blo,bhi,nlo,nhi)
        ref=interval_convolution_center_radius_range(alo,ahi,blo,bhi,nlo,nhi,method='schoolbook')
        eqpair(got,ref)
        got=interval_square_center_radius_range(alo,ahi,nlo,nhi)
        ref=interval_square_center_radius_range(alo,ahi,nlo,nhi,method='schoolbook')
        eqpair(got,ref)

    # 5. Low prefixes, high suffixes, and full products are outside the new
    # interior gate and remain exact under their established routes.
    boundary_sizes=(64,127,256) if not full else (31,64,127,256,511,1024)
    for ci,n in enumerate(boundary_sizes):
        a=ints(n,192,274000+ci); b=ints(n+13,181,274500+ci)
        total=len(a)+len(b)-1
        for nlo,nhi in ((0,min(n,total)),(max(0,total-n),total)):
            eqv(convolution_range_exact(a,b,nlo,nhi),
                convolution_window_schoolbook(a,b,nlo,nhi))
        eqv(convolution_exact(a,b),convolution_window_schoolbook(a,b,0,total))

    return checks


def _parity_28_audit(full: bool = False) -> int:
    """0.28 audit: unified truncated dispatch and relevant-data scheduling."""
    import random
    from .fast_convolution import (
        convolution_exact, convolution_range_exact, convolution_window_schoolbook,
        convolution_method, _convolution_method_from_bits, _max_coeff_bits,
        _max_coeff_bits_prefix, _max_coeff_bits_suffix, _short_product_beta,
        _low_prefix_inputs, _reversed_suffix_inputs,
        interval_convolution_center_radius_range, interval_square_center_radius_range,
    )

    checks=0
    def eqv(a,b):
        nonlocal checks
        assert len(a)==len(b)
        for x,y in zip(a,b):
            assert x==y; checks+=1
    def eqpair(a,b):
        assert len(a)==len(b)==2
        eqv(a[0],b[0]); eqv(a[1],b[1])
    def ints(n,bits,seed):
        rr=random.Random(seed); lim=1 << max(2,bits-2)
        return [rr.randrange(-lim,lim) for _ in range(n)]
    def box(n,bits,seed):
        rr=random.Random(seed); lim=1 << max(2,bits-2)
        lo=[]; hi=[]
        for _ in range(n):
            x=rr.randrange(-lim,lim); w=rr.randrange(5)
            lo.append(x); hi.append(x+w)
        return lo,hi

    # 1. Centralized full-product method selection is identical to the public
    # historical selector when supplied the same full geometry and bit width.
    method_cases=((17,23,32),(64,64,64),(127,191,128),(256,256,256),(97,513,512))
    if full:
        method_cases += ((511,1024,48),(768,768,160),(1024,1536,384),(2048,2048,1024))
    for ci,(na,nb,bits) in enumerate(method_cases):
        a=ints(na,bits,281000+ci); b=ints(nb,max(8,bits-7),281500+ci)
        cb=_max_coeff_bits(a,b)
        assert _convolution_method_from_bits(na,nb,cb)==convolution_method(a,b)
        checks+=1

    # 2. Relevant-prefix/suffix scans and materializers inspect exactly the
    # coefficients capable of contributing to the requested side window.
    geom_cases=((31,47,8),(128,256,32),(512,512,128),(257,1024,256))
    if full:
        geom_cases += ((1024,4096,256),(2048,8192,512),(511,997,191))
    for ci,(na,nb,t) in enumerate(geom_cases):
        a=ints(na,192,282000+ci); b=ints(nb,181,282500+ci)
        aa,bb=_low_prefix_inputs(a,b,t)
        assert aa==a[:min(na,t)] and bb==b[:min(nb,t)]; checks+=2
        ar,br=_reversed_suffix_inputs(a,b,t)
        assert ar==list(reversed(a[max(0,na-t):])); checks+=1
        assert br==list(reversed(b[max(0,nb-t):])); checks+=1
        assert _max_coeff_bits_prefix(a,b,t)==_max_coeff_bits(aa,bb); checks+=1
        assert _max_coeff_bits_suffix(a,b,t)==_max_coeff_bits(ar,br); checks+=1

    # 3. Low-bit low-prefix cases where Mulders-short declines are now routed
    # using cropped relevant inputs before ordinary exact-method selection.
    low_cases=((512,512,128),(1024,1024,256),(512,2048,256))
    if full:
        low_cases += ((1024,4096,256),(2048,4096,512),(257,1537,128))
    low_bits=(32,64,128) if not full else (24,32,48,64,80,96,128,160)
    for ci,(na,nb,t) in enumerate(low_cases):
        for bits in low_bits:
            a=ints(na,bits,283000+ci*37+bits); b=ints(nb,bits,283500+ci*41+bits)
            cb=_max_coeff_bits_prefix(a,b,t)
            # These cases are accepted only when the established short gate
            # declines; if a boundary case activates short, exact parity still
            # remains the authority and is checked below.
            got=convolution_exact(a,b,truncate=t)
            ref=convolution_window_schoolbook(a,b,0,t)
            eqv(got,ref)
            beta=_short_product_beta(cb,t) if t <= (na+nb)//2 else None
            assert beta is None or got==ref; checks+=1

    # 4. High suffixes use the same low-product planner after reversal.  In
    # low-bit non-short regions only the relevant suffix is reversed.
    high_cases=((512,512,128),(1024,1024,256),(512,2048,256))
    if full:
        high_cases += ((1024,4096,256),(2048,4096,512),(257,1537,128))
    for ci,(na,nb,t) in enumerate(high_cases):
        for bits in low_bits:
            a=ints(na,bits,284000+ci*43+bits); b=ints(nb,bits,284500+ci*47+bits)
            total=na+nb-1
            eqv(convolution_range_exact(a,b,total-t,total),
                convolution_window_schoolbook(a,b,total-t,total))

    # 5. Wide-bit controls preserve the established Mulders-short results.
    control_bits=(192,256,512) if not full else (161,192,224,256,320,384,512,768)
    control_cases=((512,512,128),(1024,1024,256),(512,2048,256))
    if full:
        control_cases += ((1024,4096,512),(2048,2048,512))
    for ci,(na,nb,t) in enumerate(control_cases):
        for bits in control_bits:
            a=ints(na,bits,285000+ci*53+bits); b=ints(nb,max(32,bits-13),285500+ci*59+bits)
            low=convolution_exact(a,b,truncate=t)
            eqv(low,convolution_window_schoolbook(a,b,0,t))
            total=na+nb-1
            eqv(convolution_range_exact(a,b,total-t,total),
                convolution_window_schoolbook(a,b,total-t,total))

    # 6. Interior windows outside the direct-clipped gate may reduce to either
    # side.  Both choices remain exact after the unified side planner.
    rr=random.Random(286000)
    trials=16 if not full else 64
    for ti in range(trials):
        na=rr.choice((64,127,256,511,1024)); nb=rr.choice((na,na+37,2*na))
        bits=rr.choice((48,96,128,192,384))
        a=ints(na,bits,286100+ti); b=ints(nb,bits,286500+ti)
        total=na+nb-1
        w=max(13,min(min(na,nb)//3,97 if not full else 257))
        if total <= w+2: continue
        nlo=rr.randint(1,total-w-1); nhi=nlo+w
        eqv(convolution_range_exact(a,b,nlo,nhi),
            convolution_window_schoolbook(a,b,nlo,nhi))

    # 7. Interval raw endpoints remain identical for side windows.
    int_cases=((128,32),(256,64)) if not full else ((64,16),(128,32),(256,64),(512,128),(1024,256))
    for ci,(n,t) in enumerate(int_cases):
        alo,ahi=box(n,126,287000+ci); blo,bhi=box(n,126,287500+ci)
        total=2*n-1
        for nlo,nhi in ((0,t),(total-t,total)):
            got=interval_convolution_center_radius_range(alo,ahi,blo,bhi,nlo,nhi)
            ref=interval_convolution_center_radius_range(alo,ahi,blo,bhi,nlo,nhi,method='schoolbook')
            eqpair(got,ref)
            got=interval_square_center_radius_range(alo,ahi,nlo,nhi)
            ref=interval_square_center_radius_range(alo,ahi,nlo,nhi,method='schoolbook')
            eqpair(got,ref)

    # 8. Full products and explicit historical methods do not use the new
    # relevant-data planner and remain bit-identical to schoolbook.
    full_cases=((23,31,96),(64,69,192)) if not full else ((7,11,32),(23,31,96),(64,69,192),(97,113,384),(191,257,512))
    for ci,(na,nb,bits) in enumerate(full_cases):
        a=ints(na,bits,288000+ci); b=ints(nb,bits,288500+ci)
        ref=convolution_window_schoolbook(a,b,0,na+nb-1)
        eqv(convolution_exact(a,b),ref)
        for method in ('schoolbook','karatsuba','kronecker'):
            eqv(convolution_exact(a,b,method=method),ref)

    return checks


def _parity_29_audit(full: bool = False) -> int:
    """0.29 audit: final bounded matrix fusion and low-memory complex scheduling."""
    import random
    from .fast_matrix import (
        interval_matmul_midrad_raw, _interval_matmul_midrad_raw_legacy,
        _interval_matmul_midrad_fused_raw, _interval_midrad_fused_profitable,
        complex_interval_matmul_midrad_raw, _complex_interval_matmul_midrad_raw_legacy,
        _complex_interval_matmul_midrad_fused_raw, _complex_midrad_fused_profitable,
        complex_interval_matmul_signknown_hull_raw, complex_signknown_gemm_profitable,
    )
    from .core import Interval
    from .complex import ComplexBall
    from .linalg import Matrix

    checks=0
    def eqmat(A,B):
        nonlocal checks
        assert len(A)==len(B)
        for ra,rb in zip(A,B):
            assert len(ra)==len(rb)
            for a,b in zip(ra,rb):
                assert a==b; checks+=1
    def eqtuple(A,B):
        assert len(A)==len(B)
        for a,b in zip(A,B): eqmat(a,b)
    def real_raw(shape,bits,seed,signknown=False):
        nr,inner,nc=shape; rr=random.Random(seed); base=1 << max(2,bits-2)
        def mat(r,c):
            lo=[]; hi=[]
            for i in range(r):
                lr=[]; hr=[]
                for j in range(c):
                    w=rr.randrange(0,9)
                    if signknown:
                        m=base+rr.getrandbits(max(2,bits-4))
                        if rr.getrandbits(1): l,h=m,m+w
                        else: l,h=-m-w,-m
                    else:
                        z=rr.getrandbits(max(3,bits-1))-base
                        l,h=z-w,z+w
                    lr.append(l); hr.append(h)
                lo.append(lr); hi.append(hr)
            return lo,hi
        return (*mat(nr,inner),*mat(inner,nc))
    def complex_raw(shape,bits,seed,signknown=False):
        nr,inner,nc=shape; rr=random.Random(seed); base=1 << max(2,bits-2)
        def mat(r,c):
            lo=[]; hi=[]
            for i in range(r):
                lr=[]; hr=[]
                for j in range(c):
                    w=rr.randrange(0,9)
                    if signknown:
                        m=base+rr.getrandbits(max(2,bits-4))
                        if rr.getrandbits(1): l,h=m,m+w
                        else: l,h=-m-w,-m
                    else:
                        z=rr.getrandbits(max(3,bits-1))-base
                        l,h=z-w,z+w
                    lr.append(l); hr.append(h)
                lo.append(lr); hi.append(hr)
            return lo,hi
        return (*mat(nr,inner),*mat(nr,inner),*mat(inner,nc),*mat(inner,nc))

    # 1. Real midpoint-radius fusion is exactly the frozen four-GEMM formula.
    real_cases=[((8,11,7),128,False),((16,16,16),256,False),((24,24,24),128,True)]
    if full:
        real_cases += [((24,24,24),512,False),((32,32,32),768,False),((24,31,27),192,True)]
    for ci,(shape,bits,expect_fused) in enumerate(real_cases):
        raw=real_raw(shape,bits,291000+ci)
        assert _interval_midrad_fused_profitable(*raw) is expect_fused; checks+=1
        eqtuple(_interval_matmul_midrad_fused_raw(*raw),_interval_matmul_midrad_raw_legacy(*raw))
        eqtuple(interval_matmul_midrad_raw(*raw),_interval_matmul_midrad_raw_legacy(*raw))

    # 2. Generic complex 11-GEMM fusion is exactly the frozen 15-GEMM bound.
    complex_cases=[((8,8,8),128,False),((12,12,12),256,True),((24,24,24),512,False)]
    if full:
        complex_cases += [((16,16,16),512,False),((24,24,24),896,False),((32,32,32),768,False),((24,31,27),256,True)]
    for ci,(shape,bits,expect_fused) in enumerate(complex_cases):
        raw=complex_raw(shape,bits,292000+ci,False)
        assert _complex_midrad_fused_profitable(*raw) is expect_fused; checks+=1
        eqtuple(_complex_interval_matmul_midrad_fused_raw(*raw),_complex_interval_matmul_midrad_raw_legacy(*raw))
        eqtuple(complex_interval_matmul_midrad_raw(*raw),_complex_interval_matmul_midrad_raw_legacy(*raw))

    # 3. The exact sign-known schedule and its historical automatic gate are
    # intentionally unchanged. Stage 11 rejected the memory-only reschedule.
    sk_cases=[((16,16,16),768,True),((32,32,32),512,True),((32,32,32),1024,False)]
    if full:
        sk_cases += [((24,24,24),768,True),((32,32,32),768,True),((16,16,16),512,False)]
    for ci,(shape,bits,expected) in enumerate(sk_cases):
        raw=complex_raw(shape,bits,293000+ci,True)
        assert complex_signknown_gemm_profitable(*raw) is expected; checks+=1
        got=complex_interval_matmul_signknown_hull_raw(*raw)
        # Repeating the frozen exact kernel must be deterministic.
        eqtuple(got,complex_interval_matmul_signknown_hull_raw(*raw))

    # 4. Exact sign-known hull remains enclosed by the generic midpoint-radius
    # result. The old 1024-bit 32x32 automatic exclusion remains authoritative.
    contain_cases=[((16,16,16),768),((32,32,32),512)]
    if full: contain_cases += [((24,24,24),768),((32,32,32),1024)]
    for ci,(shape,bits) in enumerate(contain_cases):
        raw=complex_raw(shape,bits,294000+ci,True)
        exact=complex_interval_matmul_signknown_hull_raw(*raw)
        mid=complex_interval_matmul_midrad_raw(*raw)
        for gl,gh,ml,mh in ((exact[0],exact[1],mid[0],mid[1]),(exact[2],exact[3],mid[2],mid[3])):
            for gr,hr,mr,nr in zip(gl,gh,ml,mh):
                for a,b,c,d in zip(gr,hr,mr,nr):
                    assert c <= a <= b <= d; checks+=1
    raw=complex_raw((32,32,32),1024,294999,True)
    assert complex_signknown_gemm_profitable(*raw) is False; checks+=1

    # 5. Public Matrix automatic complex routes preserve the explicit certified
    # result after outward rounding in one generic fused and one sign-known case.
    public_cases=[(12,256,False),(16,768,True)] if not full else [(12,256,False),(24,512,False),(16,768,True),(32,512,True)]
    for ci,(n,bits,sk) in enumerate(public_cases):
        S=1 << bits; rr=random.Random(295000+ci)
        def z(i,j,t):
            def iv(k):
                w=rr.randrange(0,4)
                if sk:
                    m=(S>>3)+rr.randrange(1,2048)
                    if ((i*7+j*11+t+k)&1): return Interval(m,m+w,bits)
                    return Interval(-m-w,-m,bits)
                c=(S>>3)+rr.randrange(-1024,1024)
                return Interval(c-w,c+w,bits)
            return ComplexBall(iv(0),iv(1))
        A=Matrix([[z(i,j,0) for j in range(n)] for i in range(n)])
        B=Matrix([[z(i,j,1) for j in range(n)] for i in range(n)])
        auto=A@B
        ref=A.matmul_complex_signknown_hull(B) if sk else A.matmul_midrad(B)
        pts=((0,0),(n//3,n//2),(n-1,n-1))
        for i,j in pts:
            a=auto[i,j]; b=ref[i,j]
            assert (a.real.lo,a.real.hi,a.imag.lo,a.imag.hi)==(b.real.lo,b.real.hi,b.imag.lo,b.imag.hi)
            checks+=4

    return checks


def _parity_30_audit(full: bool = False) -> int:
    """0.99 production-hardening audit: public API, profile schema, exceptions, syntax."""
    import ast
    import json
    import random
    from . import __all__ as public_all, __version__
    from . import PROFILE_SCHEMA_VERSION
    from .tuning import PerformanceProfile
    from .core import Interval
    from .linalg import Matrix
    from .fast_convolution import convolution_range_exact

    checks=0
    package_dir=Path(__file__).resolve().parent
    contract=json.loads((package_dir/'api_contract.json').read_text())

    # 1. Public API manifest is exact, duplicate-free and resolvable.
    assert contract['contract_version']==1; checks+=1
    assert contract['release_line']=='.'.join(__version__.split('.')[:2]); checks+=1
    assert contract['version']==__version__; checks+=1
    assert contract['profile_schema_version']==PROFILE_SCHEMA_VERSION; checks+=1
    assert len(public_all)==len(set(public_all)); checks+=1
    assert sorted(public_all)==contract['public_exports']; checks+=1
    import certified_intervals as pkg
    for name in public_all:
        assert hasattr(pkg,name); checks+=1

    # 2. Versioned PerformanceProfile serialization is deterministic and
    # preserves the historical Python-native as_dict() representation.
    rr=random.Random(300000)
    trials=12 if not full else 64
    methods=('schoolbook','karatsuba','toom3','kronecker','strassen','classical')
    for t in range(trials):
        conv={(64,64,32):methods[t%4]}
        mat={(64,64,64,256):methods[4+(t&1)]}
        shape={(16*((t%7)+1),)*3+(32*((t%13)+1),): methods[4+(t&1)]}
        whole={(32,32,32,320): bool(t&1)}
        thresholds={'inverse':1+rr.randrange(1,512),'sqrt':1+rr.randrange(1,512)}
        p=PerformanceProfile(
            convolution_overrides=conv, matrix_overrides=mat, matrix_shape_overrides=shape,
            series_thresholds=thresholds, interval_matrix_midrad_min_dim=1+rr.randrange(1,64),
            interval_matrix_midrad_ratio_den=1+rr.randrange(1,32),
            interval_matrix_whole_signknown_overrides=whole,
            metadata={'trial':t,'quick':bool(t&1)},
        )
        legacy=p.as_dict()
        assert all(isinstance(k,tuple) for k in legacy['convolution_overrides']); checks+=1
        text=p.to_json(indent=None)
        assert text==p.to_json(indent=None); checks+=1
        q=PerformanceProfile.from_json(text)
        assert q==p; checks+=1
        assert q.as_dict()==legacy; checks+=1
        d=p.to_serializable_dict()
        assert d['schema_version']==PROFILE_SCHEMA_VERSION; checks+=1
        assert PerformanceProfile.from_serializable_dict(d)==p; checks+=1

    # 3. Malformed persistence data is rejected instead of guessed.
    p=PerformanceProfile()
    bad=p.to_serializable_dict(); bad['schema_version']=999
    try: PerformanceProfile.from_serializable_dict(bad)
    except ValueError: checks+=1
    else: raise AssertionError('unknown profile schema accepted')
    bad=p.to_serializable_dict(); bad['extra']=1
    try: PerformanceProfile.from_serializable_dict(bad)
    except ValueError: checks+=1
    else: raise AssertionError('unknown profile field accepted')
    bad=p.to_serializable_dict(); bad['series_thresholds']={'inverse':0}
    try: PerformanceProfile.from_serializable_dict(bad)
    except ValueError: checks+=1
    else: raise AssertionError('invalid profile threshold accepted')
    try: PerformanceProfile.from_json(123)
    except TypeError: checks+=1
    else: raise AssertionError('non-text profile JSON accepted')

    # 4. Representative public exception contracts are frozen.
    exception_cases=[
        (lambda: Interval(2,1), ValueError, 'lower endpoint exceeds upper endpoint'),
        (lambda: Interval(0,1,0), ValueError, 'bits must be an integer from 1 to 1,000,000'),
        (lambda: Interval.point(1,64)+Interval.point(1,128), ValueError, 'precision mismatch; use rescale(bits) explicitly'),
        (lambda: Interval.bounds(-1,1).reciprocal(), ZeroDivisionError, 'interval contains zero'),
        (lambda: Matrix([]), ValueError, 'matrix must be nonempty'),
        (lambda: Matrix([[1],[2,3]]), ValueError, 'matrix rows must have equal length'),
        (lambda: Matrix([[1,2]]) @ Matrix([[1,2]]), ValueError, 'incompatible matrix product'),
        (lambda: convolution_range_exact([1],[1],-1,1), ValueError, 'invalid convolution window'),
        (lambda: convolution_range_exact([1],[1],0,2), ValueError, 'invalid convolution window'),
    ]
    for fn,etype,msg in exception_cases:
        try: fn()
        except etype as exc:
            assert str(exc)==msg; checks+=1
        else: raise AssertionError(f'{etype.__name__} not raised')

    # 5. The complete package remains parseable under Python 3.10 grammar.
    # This is a static gate only, not a claim of executed 3.10 runtime support.
    for src in sorted(package_dir.glob('*.py')):
        ast.parse(src.read_text(), filename=str(src), feature_version=(3,10)); checks+=1

    return checks


def _parity_31_audit(full: bool = False) -> int:
    """1.0.0 final-release audit: version, release contract, numerical freeze."""
    import json
    from . import __version__
    checks=0
    package_dir=Path(__file__).resolve().parent
    api=json.loads((package_dir/'api_contract.json').read_text())
    rc=json.loads((package_dir/'rc_contract.json').read_text())
    freeze=json.loads((package_dir/'numerical_freeze_1_0.json').read_text())

    assert __version__ in ('1.0.0', '1.1.0'); checks+=1
    assert api['version']==__version__; checks+=1
    assert api['release_line']=='.'.join(__version__.split('.')[:2]); checks+=1
    assert rc['contract_version']==1; checks+=1
    # rc_contract.json is the immutable historical 1.0.0 release contract.
    assert rc['release']=='1.0.0'; checks+=1
    assert rc['release_line']=='1.0'; checks+=1
    assert rc['numerical_baseline']=='0.29.0'; checks+=1
    assert rc['hardening_baseline']=='0.99.0'; checks+=1
    assert rc['intended_requires_python']=='>=3.10'; checks+=1
    assert rc['final_release_blocked_until_runtime_matrix'] is False; checks+=1
    assert rc['numerical_changes_allowed'] is False; checks+=1
    assert freeze['contract_version']==3; checks+=1
    assert freeze['baseline_version']=='1.0.0'; checks+=1
    assert freeze['numerical_baseline']=='0.29.0'; checks+=1
    assert freeze['hash_algorithm']=='sha256'; checks+=1
    assert freeze['module_count']==len(freeze['modules'])==36; checks+=2
    for name, expected in sorted(freeze['modules'].items()):
        got=hashlib.sha256((package_dir/name).read_bytes()).hexdigest()
        assert got==expected, f'numerical freeze mismatch: {name}'
        checks+=1
    # Verify RC resources are present and deterministic JSON objects.
    for name in ('api_contract.json','numerical_freeze_1_0.json','rc_contract.json'):
        obj=json.loads((package_dir/name).read_text())
        assert isinstance(obj,dict); checks+=1
    # Full mode repeats the numerical freeze from a second read to guard package
    # resource consistency after installation/extraction.
    if full:
        for name, expected in sorted(freeze['modules'].items()):
            assert hashlib.sha256((package_dir/name).read_bytes()).hexdigest()==expected
            checks+=1
    return checks

def _source_hashes() -> dict[str, str]:
    package_dir = Path(__file__).resolve().parent
    root = package_dir.parent
    paths = sorted(package_dir.glob('*.py')) + sorted(package_dir.glob('*.json'))
    pyproject = root / 'pyproject.toml'
    if pyproject.is_file():
        paths.append(pyproject)
    out = {}
    for p in paths:
        try:
            name = p.relative_to(root).as_posix()
        except ValueError:
            name = p.name
        out[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Run deterministic exact certification audits.')
    parser.add_argument('--full', action='store_true', help='larger exact-grid and transcendental audit')
    parser.add_argument('--phase', choices=('exact','trans','independent','elementary','advanced','dyadic','parity','parity09','parity10','parity11','parity12','parity13','parity14','parity15','parity16','parity17','parity18','parity19','parity20','parity21','parity22','parity23','parity24','parity25','parity26','parity27','parity28','parity29','parity30','parity31'), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    phase_map = {
        'exact': _exact_grid_audit,
        'trans': _transcendental_consistency,
        'independent': _independent_transcendental_audit,
        'elementary': _elementary_independent_audit,
        'advanced': _advanced_audit,
        'dyadic': _dyadic_audit,
        'parity': _parity_expansion_audit,
        'parity09': _parity_09_audit,
        'parity10': _parity_10_audit,
        'parity11': _parity_11_audit,
        'parity12': _parity_12_audit,
        'parity13': _parity_13_audit,
        'parity14': _parity_14_audit,
        'parity15': _parity_15_audit,
        'parity16': _parity_16_audit,
        'parity17': _parity_17_audit,
        'parity18': _parity_18_audit,
        'parity19': _parity_19_audit,
        'parity20': _parity_20_audit,
        'parity21': _parity_21_audit,
        'parity22': _parity_22_audit,
        'parity23': _parity_23_audit,
        'parity24': _parity_24_audit,
        'parity25': _parity_25_audit,
        'parity26': _parity_26_audit,
        'parity27': _parity_27_audit,
        'parity28': _parity_28_audit,
        'parity29': _parity_29_audit,
        'parity30': _parity_30_audit,
        'parity31': _parity_31_audit,
    }
    if args.phase:
        count = phase_map[args.phase](args.full)
        print(f'PHASE_RESULT {args.phase} {count}')
        return 0

    if args.full:
        # The exact-grid and high-precision Taylor audits allocate very different
        # large rational object populations. Run them in isolated subprocesses
        # so Python's allocator can release each phase completely. This keeps
        # the one-command full audit bounded in memory and much faster.
        counts = {}
        for phase in ('exact','trans','independent','elementary','advanced','dyadic','parity','parity09','parity10','parity11','parity12','parity13','parity14','parity15','parity16','parity17','parity18','parity19','parity20','parity21','parity22','parity23','parity24','parity25','parity26','parity27','parity28','parity29','parity30','parity31'):
            cp = subprocess.run(
                [sys.executable, '-m', 'certified_intervals.certify', '--full', '--phase', phase],
                text=True, capture_output=True, check=True,
            )
            marker = f'PHASE_RESULT {phase} '
            line = next((ln for ln in cp.stdout.splitlines() if ln.startswith(marker)), None)
            if line is None:
                raise RuntimeError(f'certification phase {phase} produced no result')
            counts[phase] = int(line.split()[-1])
        exact, trans = counts['exact'], counts['trans']
        independent, elementary = counts['independent'], counts['elementary']
        advanced = counts['advanced']
        dyadic = counts['dyadic']
        parity = counts['parity']
        parity09 = counts['parity09']
        parity10 = counts['parity10']
        parity11 = counts['parity11']
        parity12 = counts['parity12']
        parity13 = counts['parity13']
        parity14 = counts['parity14']
        parity15 = counts['parity15']
        parity16 = counts['parity16']
        parity17 = counts['parity17']
        parity18 = counts['parity18']
        parity19 = counts['parity19']
        parity20 = counts['parity20']
        parity21 = counts['parity21']
        parity22 = counts['parity22']
        parity23 = counts['parity23']
        parity24 = counts['parity24']
        parity25 = counts['parity25']
        parity26 = counts['parity26']
        parity27 = counts['parity27']
        parity28 = counts['parity28']
        parity29 = counts['parity29']
        parity30 = counts['parity30']
        parity31 = counts['parity31']
    else:
        exact = _exact_grid_audit(False)
        trans = _transcendental_consistency(False)
        independent = _independent_transcendental_audit(False)
        elementary = _elementary_independent_audit(False)
        advanced = _advanced_audit(False)
        dyadic = _dyadic_audit(False)
        parity = _parity_expansion_audit(False)
        parity09 = _parity_09_audit(False)
        parity10 = _parity_10_audit(False)
        parity11 = _parity_11_audit(False)
        parity12 = _parity_12_audit(False)
        parity13 = _parity_13_audit(False)
        parity14 = _parity_14_audit(False)
        parity15 = _parity_15_audit(False)
        parity16 = _parity_16_audit(False)
        parity17 = _parity_17_audit(False)
        parity18 = _parity_18_audit(False)
        parity19 = _parity_19_audit(False)
        parity20 = _parity_20_audit(False)
        parity21 = _parity_21_audit(False)
        parity22 = _parity_22_audit(False)
        parity23 = _parity_23_audit(False)
        parity24 = _parity_24_audit(False)
        parity25 = _parity_25_audit(False)
        parity26 = _parity_26_audit(False)
        parity27 = _parity_27_audit(False)
        parity28 = _parity_28_audit(False)
        parity29 = _parity_29_audit(False)
        parity30 = _parity_30_audit(False)
        parity31 = _parity_31_audit(False)

    print(f'Python: {platform.python_version()} ({platform.python_implementation()})')
    print(f'Exact rational enclosure checks: {exact}')
    print(f'Transcendental consistency checks: {trans}')
    print(f'Independent transcendental certification checks: {independent}')
    print(f'Independent elementary-function certification checks: {elementary}')
    print(f'Advanced certified-layer checks: {advanced}')
    print(f'Normalized dyadic-backend checks: {dyadic}')
    print(f'Parity-expansion checks: {parity}')
    print(f'0.9 complex/modular/spectral checks: {parity09}')
    print(f'0.10 root/spectral/continuation/zeta checks: {parity10}')
    print(f'0.11 inexact-root/nonnormal-Krawczyk checks: {parity11}')
    print(f'0.12 Jordan/simultaneous-spectrum/cluster checks: {parity12}')
    print(f'0.13 production-root/HM/Gershgorin checks: {parity13}')
    print(f'0.14 implicit-QR/Rump-cluster checks: {parity14}')
    print(f'0.15 balanced-Francis/adaptive-LR checks: {parity15}')
    print(f'0.16 performance-hardening checks: {parity16}')
    print(f'0.17 dense-polynomial/FFT hardening checks: {parity17}')
    print(f'0.18 asymptotic-convolution/matrix checks: {parity18}')
    print(f'0.19 Newton-series/recursive-linalg checks: {parity19}')
    print(f'0.20 middle-product/interval-block/tuning checks: {parity20}')
    print(f'0.21 HQZ-series/sign-known-exact-hull checks: {parity21}')
    print(f'0.22 relaxed-quotient/log-quality-gate checks: {parity22}')
    print(f'0.23 whole-sign-known-matrix-dispatch checks: {parity23}')
    print(f'0.24 calibrated-whole-matrix-dispatch checks: {parity24}')
    print(f'0.25 fused-radius/streaming-Kronecker checks: {parity25}')
    print(f'0.26 clipped-short-product/low-memory-window checks: {parity26}')
    print(f'0.27 direct-clipped-interior-window checks: {parity27}')
    print(f'0.28 unified-truncated-dispatch/memory-scheduling checks: {parity28}')
    print(f'0.29 final-matrix-fusion/low-memory-complex checks: {parity29}')
    print(f'0.99 production-hardening/API-profile-contract checks: {parity30}')
    print(f'Release metadata / historical 1.0.0 numerical-freeze checks: {parity31}')
    print('SHA-256:')
    for name, digest in _source_hashes().items():
        print(f'  {digest}  {name}')
    print('CERTIFICATION AUDIT: PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
