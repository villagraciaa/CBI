import unittest
from fractions import Fraction

from certified_intervals import (
    Interval, ComplexBall, Polynomial, Matrix, DualInterval,
    isolate_real_roots, sturm_root_count, integrate, interval_newton_ad,
    pi_interval, gamma_integer, gamma_half_integer, erf_point, zeta,
    Series, dft, idft, lambertw0_nonnegative, gamma_positive, beta_positive,
    bessel_j_integer,
)


class TestAdvancedCertifiedLayer(unittest.TestCase):
    def test_integer_roots_and_inverse_hyperbolic(self):
        for bits in (16, 53, 128):
            r = Interval.point(2, bits).root(3)
            self.assertLessEqual(r.lower**3, 2)
            self.assertGreaterEqual(r.upper**3, 2)
            n = Interval.point(-2, bits).root(3)
            self.assertLessEqual(n.lower**3, -2)
            self.assertGreaterEqual(n.upper**3, -2)
            for x in (Fraction(-3,4), Fraction(-1,4), Fraction(0), Fraction(1,4), Fraction(3,4)):
                a = Interval.point(x, bits)
                self.assertTrue(a.atanh().tanh().contains(x))
                self.assertTrue(a.asinh().sinh().contains(x))
            for x in (Fraction(1), Fraction(5,4), Fraction(2)):
                a = Interval.point(x, bits)
                self.assertTrue(a.acosh().cosh().contains(x))

    def test_complex_arithmetic_and_elementary(self):
        for bits in (24, 53):
            z = ComplexBall.point(Fraction(1,3), Fraction(1,4), bits)
            p = z * z.conjugate()
            self.assertTrue(p.real.contains(Fraction(25,144)))
            self.assertTrue(p.imag.contains(0))
            e = z.exp()
            back = e.log()
            self.assertTrue(back.real.contains(Fraction(1,3)))
            self.assertTrue(back.imag.contains(Fraction(1,4)))
            sq = z.sqrt()
            sq2 = sq*sq
            self.assertTrue(sq2.real.contains(Fraction(1,3)))
            self.assertTrue(sq2.imag.contains(Fraction(1,4)))
            ident = z.sin()*z.sin() + z.cos()*z.cos()
            self.assertTrue(ident.real.contains(1))
            self.assertTrue(ident.imag.contains(0))

    def test_complex_branch_cut_conservative_argument(self):
        z = ComplexBall.bounds(-2, -1, Fraction(-1,10), Fraction(1,10), bits=48)
        a = z.arg()
        p = pi_interval(48)
        self.assertLessEqual(a.lower, -p.lower)
        self.assertGreaterEqual(a.upper, p.lower)

    def test_polynomial_and_sturm_roots(self):
        p = Polynomial([-2, 0, 1], bits=64)
        x = Interval.bounds(1, 2, 64)
        y = p(x)
        self.assertTrue(y.contains(-1))
        self.assertTrue(y.contains(2))
        roots = isolate_real_roots([-2, 0, 1], bits=40)
        self.assertEqual(len(roots), 2)
        for r in roots:
            self.assertLessEqual(r.width, Fraction(1, 1<<40))
        self.assertEqual(sturm_root_count([-2,0,1], -2, 0), 1)
        self.assertEqual(sturm_root_count([-2,0,1], 0, 2), 1)
        repeated = isolate_real_roots([1, -2, 1], bits=32)
        self.assertEqual(len(repeated), 1)
        self.assertLessEqual(repeated[0].lower, 1)
        self.assertGreaterEqual(repeated[0].upper, 1)

    def test_validated_linear_algebra(self):
        bits = 64
        A = Matrix([[2, 1], [1, 3]], bits=bits)
        b = [Interval.point(1, bits), Interval.point(2, bits)]
        x = A.solve(b)
        bx = A @ x
        self.assertTrue(bx[0].contains(1))
        self.assertTrue(bx[1].contains(2))
        self.assertTrue(A.determinant().contains(5))
        inv = A.inverse()
        I = A @ inv
        self.assertTrue(I[0,0].contains(1)); self.assertTrue(I[1,1].contains(1))
        self.assertTrue(I[0,1].contains(0)); self.assertTrue(I[1,0].contains(0))

    def test_integral_and_interval_newton_ad(self):
        bits = 64
        res = integrate(lambda x: x.square(), 0, 1, bits=bits, tolerance_bits=18, max_depth=20)
        self.assertTrue(res.enclosure.contains(Fraction(1,3)))

        def f(x):
            return x*x - 2
        root = interval_newton_ad(f, Interval.bounds(1, 2, bits), max_iterations=12)
        self.assertIsNotNone(root.enclosure)
        self.assertTrue(root.enclosure.square().contains(2))
        self.assertTrue(root.unique)

    def test_special_functions(self):
        bits = 40
        self.assertTrue(gamma_integer(6, bits).contains(120))
        gh = gamma_half_integer(1, bits)  # Gamma(3/2) = sqrt(pi)/2
        ref = pi_interval(bits).sqrt()/2
        self.assertIsNotNone(gh.intersect(ref))
        e = erf_point(Fraction(1,2), bits, tolerance_bits=10, max_depth=18)
        self.assertGreater(e.lower, 0)
        self.assertLess(e.upper, 1)
        z2 = zeta(Interval.point(2, bits), tolerance_bits=8, max_terms=4096)
        pi2over6 = pi_interval(bits).square()/6
        self.assertIsNotNone(z2.enclosure.intersect(pi2over6))

    def test_series_matrix_exp_dft_and_more_specials(self):
        bits = 32
        x = Series([0, 1, 0, 0, 0, 0], bits=bits)
        ex = x.exp()
        # exp(x) coefficients 1/k!
        from math import factorial
        for k in range(6):
            self.assertTrue(ex[k].contains(Fraction(1, factorial(k))))
        sx, cx = x.sin_cos()
        ident = sx*sx + cx*cx
        self.assertTrue(ident[0].contains(1))
        for k in range(1, 6):
            self.assertTrue(ident[k].contains(0))

        A = Matrix([[0, 1], [-1, 0]], bits=bits)
        EA = A.exp(guard_bits=8)
        # exp([[0,1],[-1,0]]) is rotation by one radian.
        self.assertIsNotNone(EA[0,0].intersect(Interval.point(1, bits).cos()))
        self.assertIsNotNone(EA[0,1].intersect(Interval.point(1, bits).sin()))
        cp = A.characteristic_polynomial()
        self.assertTrue(cp.coeffs[0].contains(1))
        self.assertTrue(cp.coeffs[1].contains(0))
        self.assertTrue(cp.coeffs[2].contains(1))

        vals = [ComplexBall.point(1,0,bits), ComplexBall.point(2,0,bits), ComplexBall.point(3,0,bits)]
        back = idft(dft(vals, bits), bits)
        for got, expected in zip(back, (1,2,3)):
            self.assertTrue(got.real.contains(expected))
            self.assertTrue(got.imag.contains(0))

        w = lambertw0_nonnegative(Interval.point(Fraction(1,2), bits))
        self.assertTrue((w*w.exp()).contains(Fraction(1,2)))
        gp = gamma_positive(Interval.point(3, bits), tolerance_bits=8, max_depth=14).enclosure
        self.assertTrue(gp.contains(2))
        bp = beta_positive(Interval.point(2,bits), Interval.point(3,bits), tolerance_bits=7, max_depth=13)
        self.assertTrue(bp.contains(Fraction(1,12)))
        j0 = bessel_j_integer(0, Interval.point(0,bits), tolerance_bits=8, max_depth=10)
        self.assertTrue(j0.contains(1))

    def test_complex_inverse_elementary_small_point(self):
        bits = 32
        z = ComplexBall.point(Fraction(1,5), Fraction(1,7), bits)
        for inv, fwd in ((z.asin(), 'sin'), (z.atan(), 'tan'), (z.asinh(), 'sinh'), (z.atanh(), 'tanh')):
            back = getattr(inv, fwd)()
            self.assertTrue(back.real.contains(Fraction(1,5)))
            self.assertTrue(back.imag.contains(Fraction(1,7)))


if __name__ == '__main__':
    unittest.main()
