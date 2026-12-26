import unittest, random
from fractions import Fraction
from math import isqrt
from certified_intervals import Interval, Ball

class TestCore(unittest.TestCase):
    def test_decimal(self):
        a = Interval.point('0.1', 128)
        self.assertTrue(a.contains(Fraction(1,10)))
        self.assertGreater(a.width,0)

    def test_random(self):
        r=random.Random(123456)
        for bits in (2,8,53,128,256):
            for _ in range(200):
                x=Fraction(r.randint(-1000,1000),r.randint(1,100))
                y=Fraction(r.randint(-1000,1000),r.randint(1,100))
                a=Interval.point(x,bits); b=Interval.point(y,bits)
                self.assertTrue((a+b).contains(x+y))
                self.assertTrue((a-b).contains(x-y))
                self.assertTrue((a*b).contains(x*y))
                self.assertTrue(a.square().contains(x*x))
                if not (b.lo <= 0 <= b.hi):
                    self.assertTrue((a/b).contains(x/y))
                if x>=0:
                    sq=a.sqrt()
                    self.assertLessEqual(sq.lower**2,x)
                    self.assertGreaterEqual(sq.upper**2,x)

    def test_negative_reciprocal(self):
        a=Interval.bounds('-3','-2',20)
        b=a.reciprocal()
        self.assertTrue(b.contains(Fraction(-1,3)))
        self.assertTrue(b.contains(Fraction(-1,2)))

    def test_errors(self):
        with self.assertRaises(ZeroDivisionError): Interval.bounds(-1,1).reciprocal()
        with self.assertRaises(ValueError): Interval.bounds(-1,2).sqrt()
        with self.assertRaises(ValueError): Interval.point(1,True)
        with self.assertRaises(ValueError): Interval.point(1,8)+Interval.point(2,9)

    def test_ball(self):
        a=Ball.point('0.1',128)
        b=Ball.point('0.2',128)
        self.assertTrue((a+b).enclosure.contains(Fraction(3,10)))
        self.assertEqual(a.midpoint-a.radius,a.lower)

if __name__=='__main__': unittest.main()
