import unittest
from fractions import Fraction

from certified_intervals import Interval, Ball, pi_interval
from certified_intervals.elementary_validation import (
    validate_primary_pi,
    validate_primary_sin_point,
    validate_primary_cos_point,
    validate_primary_atan_point,
    validate_primary_sinh_point,
    validate_primary_cosh_point,
    validate_primary_tanh_point,
)


class TestElementaryRealLayer(unittest.TestCase):
    def test_pi_independent_validation(self):
        for bits in (16, 53, 128, 256):
            ok, cert = validate_primary_pi(bits, 28)
            self.assertTrue(ok)
            self.assertLess(cert.lower, cert.upper)
            p = pi_interval(bits)
            self.assertLessEqual(p.lower, cert.lower)
            self.assertGreaterEqual(p.upper, cert.upper)

    def test_independent_trig_point_validation(self):
        for bits in (16, 53, 128):
            for n in range(-16, 17):
                x = Fraction(n, 8)
                self.assertTrue(validate_primary_sin_point(x, bits, 24)[0])
                self.assertTrue(validate_primary_cos_point(x, bits, 24)[0])
                self.assertTrue(validate_primary_atan_point(x, bits, 24)[0])

    def test_interval_trig_contains_independent_sample_certificates(self):
        for bits in (16, 53):
            for n in range(-24, 24, 3):
                a = Fraction(n, 8)
                b = Fraction(n + 3, 8)
                iv = Interval.bounds(a, b, bits)
                si, co = iv.sin(), iv.cos()
                for j in range(5):
                    x = a + (b-a)*Fraction(j, 4)
                    _, sc = validate_primary_sin_point(x, bits, 28)
                    _, cc = validate_primary_cos_point(x, bits, 28)
                    self.assertLessEqual(si.lower, sc.lower)
                    self.assertGreaterEqual(si.upper, sc.upper)
                    self.assertLessEqual(co.lower, cc.lower)
                    self.assertGreaterEqual(co.upper, cc.upper)

    def test_known_trig_structure(self):
        for bits in (16, 53, 128):
            p = pi_interval(bits)
            self.assertTrue(p.sin().contains(0))
            self.assertTrue(p.cos().contains(-1))
            self.assertTrue(Interval.point(0, bits).sin().contains(0))
            self.assertTrue(Interval.point(0, bits).cos().contains(1))
            self.assertTrue(Interval.point(0, bits).tan().contains(0))
            with self.assertRaises(ValueError):
                Interval.bounds(1, 2, bits).tan()
            with self.assertRaises(ValueError):
                (p / 2).tan()

    def test_inverse_trig_roundtrips(self):
        for bits in (24, 53, 96):
            for n in range(-7, 8):
                x = Fraction(n, 8)
                a = Interval.point(x, bits)
                self.assertTrue(a.asin().sin().contains(x))
                self.assertTrue(a.acos().cos().contains(x))
            for n in range(-12, 13):
                x = Fraction(n, 8)
                a = Interval.point(x, bits)
                self.assertTrue(a.atan().tan().contains(x))

    def test_inverse_trig_interval_monotonicity(self):
        for bits in (24, 64):
            x = Interval.bounds(Fraction(-1,2), Fraction(3,4), bits)
            ai = x.asin()
            ac = x.acos()
            self.assertTrue(ai.sin().contains(Fraction(-1,2)))
            self.assertTrue(ai.sin().contains(Fraction(3,4)))
            self.assertTrue(ac.cos().contains(Fraction(-1,2)))
            self.assertTrue(ac.cos().contains(Fraction(3,4)))

    def test_hyperbolic_independent_validation(self):
        for bits in (16, 53, 128):
            for n in range(-12, 13):
                x = Fraction(n, 8)
                self.assertTrue(validate_primary_sinh_point(x, bits, 24)[0])
                self.assertTrue(validate_primary_cosh_point(x, bits, 24)[0])
                self.assertTrue(validate_primary_tanh_point(x, bits, 24)[0])

    def test_hyperbolic_identity(self):
        for bits in (24, 53, 128):
            for n in range(-8, 9):
                x = Interval.point(Fraction(n, 8), bits)
                h = x.cosh().square() - x.sinh().square()
                self.assertTrue(h.contains(1))
                self.assertIsNotNone(x.tanh().intersect(x.sinh() / x.cosh()))

    def test_integer_powers_and_abs(self):
        for bits in (8, 53):
            x = Interval.bounds(-2, 3, bits)
            self.assertEqual((x**2).lower, 0)
            self.assertTrue((x**2).contains(9))
            self.assertTrue((x**3).contains(-8))
            self.assertTrue((x**3).contains(27))
            self.assertEqual(abs(x).lower, 0)
            self.assertTrue(abs(x).contains(3))
            with self.assertRaises(ZeroDivisionError):
                _ = x**-1

    def test_ball_surface(self):
        b = Ball.point(Fraction(1,3), 64)
        for y in (b.sin(), b.cos(), b.atan(), b.sinh(), b.cosh(), b.tanh()):
            self.assertIsInstance(y, Ball)


if __name__ == '__main__':
    unittest.main()
