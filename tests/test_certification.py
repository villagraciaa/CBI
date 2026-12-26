import unittest
from fractions import Fraction
from certified_intervals import Interval, Ball, __version__


class TestCertificationRegression(unittest.TestCase):
    def test_version(self):
        self.assertEqual(__version__, '1.1.0')

    def test_ball_constructor_rejects_invalid_enclosure(self):
        with self.assertRaises(TypeError):
            Ball(1)

    def test_rescale_is_outward(self):
        for bits_from in (3, 8, 17):
            for bits_to in (1, 2, 5, 12, 23):
                for n in range(-25, 26):
                    x = Interval.point(Fraction(n, 7), bits_from)
                    y = x.rescale(bits_to)
                    self.assertLessEqual(y.lower, x.lower)
                    self.assertGreaterEqual(y.upper, x.upper)

    def test_transcendental_round_trip_points(self):
        for bits in (16, 53, 128, 256):
            for n in range(-16, 17):
                x = Fraction(n, 8)
                a = Interval.point(x, bits)
                self.assertTrue(a.exp().log().contains(x))
            for n in range(1, 65):
                x = Fraction(n, 16)
                a = Interval.point(x, bits)
                self.assertTrue(a.log().exp().contains(x))

    def test_transcendental_monotonicity(self):
        for bits in (16, 53, 128):
            pts = [Interval.point(Fraction(n, 8), bits) for n in range(-16, 17)]
            exps = [x.exp() for x in pts]
            for left, right in zip(exps, exps[1:]):
                self.assertLess(left.lower, right.lower)
                self.assertLess(left.upper, right.upper)
            pos = [Interval.point(Fraction(n, 16), bits) for n in range(1, 65)]
            logs = [x.log() for x in pos]
            for left, right in zip(logs, logs[1:]):
                self.assertLess(left.lower, right.lower)
                self.assertLess(left.upper, right.upper)


if __name__ == '__main__':
    unittest.main()
