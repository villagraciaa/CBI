from fractions import Fraction
import random

from certified_intervals import Interval
from certified_intervals.dyadic import Dyadic, DyadicInterval, DyadicBall, compare_dyadic


def _contains_fraction(iv, x):
    return iv.lower <= x <= iv.upper


def test_dyadic_normalization_and_ordering():
    assert Dyadic(12, -3) == Dyadic(3, -1)
    assert Dyadic(0, 999) == Dyadic(0, 0)
    values = [Dyadic(-3, 10), Dyadic(-1, -20), Dyadic(0), Dyadic(1, -100), Dyadic(7, 30)]
    for i, a in enumerate(values):
        for j, b in enumerate(values):
            assert (compare_dyadic(a, b) < 0) == (a.to_fraction() < b.to_fraction())
            assert (compare_dyadic(a, b) == 0) == (a.to_fraction() == b.to_fraction())


def test_point_rounding_contains_exact_fraction():
    for bits in (2, 3, 8, 16, 53, 128):
        for n in range(-25, 26):
            for d in (1, 2, 3, 5, 7, 11, 29):
                x = Fraction(n, d)
                iv = DyadicInterval.point(x, bits)
                assert _contains_fraction(iv, x)
                assert iv.lo.bit_length <= bits
                assert iv.hi.bit_length <= bits


def test_point_arithmetic_exact_enclosure():
    rng = random.Random(20261113)
    for bits in (3, 7, 16, 53, 128):
        for _ in range(300):
            a = Fraction(rng.randint(-10_000, 10_000), rng.randint(1, 997))
            b = Fraction(rng.randint(-10_000, 10_000), rng.randint(1, 997))
            A = DyadicInterval.point(a, bits)
            B = DyadicInterval.point(b, bits)
            C = A + B
            # A and B are already enclosures, so point arithmetic must contain
            # the exact source result as a weaker but useful differential check.
            assert _contains_fraction(C, a + b)
            C = A - B
            assert _contains_fraction(C, a - b)
            C = A * B
            assert _contains_fraction(C, a * b)
            if b != 0 and not (B.lower <= 0 <= B.upper):
                C = A / B
                assert _contains_fraction(C, a / b)


def test_interval_arithmetic_exact_corner_enclosure():
    rng = random.Random(71231)
    for bits in (4, 11, 32, 80):
        for _ in range(220):
            aa = sorted((Fraction(rng.randint(-100, 100), rng.randint(1, 31)),
                         Fraction(rng.randint(-100, 100), rng.randint(1, 31))))
            bb = sorted((Fraction(rng.randint(-100, 100), rng.randint(1, 31)),
                         Fraction(rng.randint(-100, 100), rng.randint(1, 31))))
            A = DyadicInterval.bounds(*aa, bits=bits)
            B = DyadicInterval.bounds(*bb, bits=bits)

            C = A + B
            assert C.lower <= aa[0] + bb[0]
            assert C.upper >= aa[1] + bb[1]

            C = A - B
            assert C.lower <= aa[0] - bb[1]
            assert C.upper >= aa[1] - bb[0]

            exact_products = (aa[0]*bb[0], aa[0]*bb[1], aa[1]*bb[0], aa[1]*bb[1])
            C = A * B
            assert C.lower <= min(exact_products)
            assert C.upper >= max(exact_products)

            if not (bb[0] <= 0 <= bb[1]) and not (B.lower <= 0 <= B.upper):
                exact_quot = (aa[0]/bb[0], aa[0]/bb[1], aa[1]/bb[0], aa[1]/bb[1])
                C = A / B
                assert C.lower <= min(exact_quot)
                assert C.upper >= max(exact_quot)


def test_sqrt_and_integer_roots():
    for bits in (3, 8, 32, 128):
        for n in range(0, 80):
            x = Fraction(n, 7)
            A = DyadicInterval.point(x, bits)
            R = A.sqrt()
            assert R.lower * R.lower <= A.lower
            assert R.upper * R.upper >= A.upper
        for degree in (3, 5, 7):
            for n in range(-40, 41):
                x = Fraction(n, 9)
                A = DyadicInterval.point(x, bits)
                R = A.root(degree)
                assert R.lower ** degree <= A.lower
                assert R.upper ** degree >= A.upper


def test_huge_and_tiny_exponents_do_not_expand_mantissa():
    bits = 128
    huge = DyadicInterval(Dyadic(1, 1_000_000), Dyadic(1, 1_000_000), bits)
    tiny = DyadicInterval(Dyadic(1, -1_000_000), Dyadic(1, -1_000_000), bits)
    assert huge.lo.bit_length == 1 and huge.hi.bit_length == 1
    assert tiny.lo.bit_length == 1 and tiny.hi.bit_length == 1

    prod = huge * tiny
    assert prod.contains(1)
    quot = huge / huge
    assert quot.contains(1)

    # Huge exponent gap addition must not materialize a million-bit alignment.
    s = huge + tiny
    assert compare_dyadic(s.lo, huge.lo) <= 0
    assert compare_dyadic(s.hi, huge.hi) >= 0
    assert s.lo.bit_length <= bits and s.hi.bit_length <= bits


def test_differential_against_fixed_reference_on_moderate_range():
    rng = random.Random(993)
    for bits in (8, 24, 53):
        for _ in range(150):
            a = Fraction(rng.randint(-4000, 4000), rng.randint(1, 127))
            b = Fraction(rng.randint(-4000, 4000), rng.randint(1, 127))
            A = DyadicInterval.point(a, bits)
            B = DyadicInterval.point(b, bits)
            FA = Interval.point(a, bits + 24)
            FB = Interval.point(b, bits + 24)
            for dres, fres in ((A+B, FA+FB), (A-B, FA-FB), (A*B, FA*FB)):
                assert dres.lower <= fres.lower <= fres.upper <= dres.upper or (
                    fres.lower <= dres.lower <= dres.upper <= fres.upper
                )
                # More importantly, both must enclose the exact operation point.
            assert (A+B).contains(a+b)
            assert (A-B).contains(a-b)
            assert (A*B).contains(a*b)


def test_dyadic_ball_smoke():
    b = DyadicBall.point(Fraction(2, 3), 80)
    r = (b*b + 1).sqrt()
    assert r.lower * r.lower <= Fraction(13, 9) <= r.upper * r.upper

def test_dyadic_interval_utilities():
    x = DyadicInterval.bounds(Fraction(1,3), Fraction(2,3), bits=40)
    y = x.scale_power_of_two(100000)
    assert y.lo.exponent - x.lo.exponent == 100000
    assert y.hi.exponent - x.hi.exponent == 100000
    z = x.increase(Fraction(1,10))
    assert z.lower <= Fraction(1,3) - Fraction(1,10)
    assert z.upper >= Fraction(2,3) + Fraction(1,10)
    b = x.blow(Fraction(1,2))
    assert b.lower <= x.lower and b.upper >= x.upper
