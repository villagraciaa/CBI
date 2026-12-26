import unittest
from fractions import Fraction

from certified_intervals import (
    Interval, pi_interval, log2_interval,
    atan2_interval, extended_division, reciprocal_extended,
    euler_gamma_interval, catalan_interval, mpfi_constants,
)


class TestMPFISurface(unittest.TestCase):
    def test_elementary_parity(self):
        for bits in (24, 53, 96):
            x = Interval.point(Fraction(3,2), bits)
            self.assertTrue(x.log2().exp2().contains(Fraction(3,2)))
            self.assertTrue(Interval.point(100,bits).log10().contains(2))
            self.assertTrue(Interval.point(-8,bits).cbrt().contains(-2))
            h = Interval.point(Fraction(1,3),bits)
            self.assertTrue((h.sech()*h.cosh()).contains(1))
            self.assertTrue((h.csch()*h.sinh()).contains(1))
            self.assertTrue((h.coth()*h.tanh()).contains(1))

    def test_atan2(self):
        bits=64
        a=atan2_interval(Interval.point(1,bits),Interval.point(1,bits))
        p=pi_interval(bits)
        self.assertIsNotNone(a.intersect(p/4))
        b=atan2_interval(Interval.point(-1,bits),Interval.point(-1,bits))
        self.assertIsNotNone(b.intersect(-(p*3/4)))

    def test_interval_utilities(self):
        x=Interval.bounds(-2,3,32)
        self.assertEqual(x.magnitude,3)
        self.assertEqual(x.mignitude,0)
        self.assertEqual(x.width,5)
        a,b=x.bisect()
        self.assertEqual(a.lower,-2); self.assertEqual(b.upper,3)
        self.assertTrue(a.hull(b).contains_interval(x))
        self.assertTrue(x.increase(1).contains_interval(Interval.bounds(-3,4,32)))
        self.assertTrue(x.blow(Fraction(1,2)).contains_interval(x))
        self.assertTrue(x.scale_power_of_two(3).contains(24))

    def test_extended_division(self):
        bits=32
        q=extended_division(Interval.bounds(1,2,bits),Interval.bounds(-1,1,bits))
        self.assertEqual(len(q),2)
        self.assertTrue(q[0].contains(-1000))
        self.assertTrue(q[0].contains(-1))
        self.assertTrue(q[1].contains(1))
        self.assertTrue(q[1].contains(1000))
        whole=extended_division(Interval.bounds(-1,1,bits),Interval.bounds(-1,1,bits))
        self.assertEqual(len(whole),1)
        self.assertIsNone(whole[0].lower); self.assertIsNone(whole[0].upper)
        r=reciprocal_extended(Interval.bounds(0,2,bits))
        self.assertEqual(len(r),1)
        self.assertTrue(r[0].contains(1000))
        self.assertTrue(r[0].contains(Fraction(1,2)))

    def test_constants(self):
        for bits in (32,64,128):
            gamma=euler_gamma_interval(bits)
            catalan=catalan_interval(bits)
            self.assertTrue(gamma.contains(Fraction('0.57721566490153286060651209008240243104215933593992')))
            self.assertTrue(catalan.contains(Fraction('0.91596559417721901505460351493238411077414937428167')))
            c=mpfi_constants(bits)
            self.assertIsNotNone(c['pi'].intersect(pi_interval(bits)))
            self.assertIsNotNone(c['log2'].intersect(log2_interval(bits)))


if __name__=='__main__': unittest.main()
