import unittest
from fractions import Fraction
from certified_intervals import Interval, Ball

class TestTranscendentals(unittest.TestCase):
    def test_exact_identities(self):
        for bits in (8, 53, 128, 256):
            self.assertTrue(Interval.point(0,bits).exp().contains(1))
            self.assertTrue(Interval.point(1,bits).log().contains(0))
            for x in ('0.25','0.5','1','2','3'):
                a = Interval.point(x,bits)
                self.assertTrue(a.log().exp().contains(Fraction(x)))
                self.assertTrue(a.exp().log().contains(Fraction(x))) if x == '1' else None

    def test_monotone_and_bounds(self):
        for bits in (16, 128):
            a=Interval.bounds('0.1','0.2',bits)
            self.assertTrue(a.exp().lower > 1)
            self.assertTrue(Interval.bounds('1','2',bits).log().lower >= 0)
            self.assertTrue(Ball.point('1',bits).exp().lower > 2)

    def test_log_domain(self):
        with self.assertRaises(ValueError): Interval.bounds(0,1).log()
        with self.assertRaises(ValueError): Interval.bounds(-2,-1).log()

if __name__ == '__main__': unittest.main()
