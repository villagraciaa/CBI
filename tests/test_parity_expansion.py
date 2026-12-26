import unittest
from fractions import Fraction

from certified_intervals import (
    Interval, Dyadic, DyadicInterval, Polynomial, Matrix,
    bernoulli_number, partition_number, barnes_g_integer,
    hyp0f1, hyp1f1, hyp2f1, polylog_integer, hurwitz_zeta, dirichlet_l,
    digamma_positive, polygamma, lower_incomplete_gamma, incomplete_beta,
    legendre_p, chebyshev_t, chebyshev_u,
    elliptic_k, elliptic_e, jacobi_theta3, airy_ai, bessel_j,
    carlson_rf, carlson_rd, carlson_rj, carlson_rc,
    integrate_segment, polynomial_root_count_rectangle,
    product_tree, multipoint_evaluate, lagrange_interpolate,
    fft, dft, log2_interval, euler_gamma_interval, pi_interval,
    mpfi_has_zero, mpfi_inf_p, mpfi_bounded_p, mpfi_is_empty, mpfi_put, mpfi_random_point,
    mpfi_reset_error, mpfi_set_error, mpfi_is_error, ExtendedInterval,
)


class TestParityExpansion(unittest.TestCase):
    def test_exact_combinatorial(self):
        self.assertEqual(bernoulli_number(0), Fraction(1))
        self.assertEqual(bernoulli_number(1), Fraction(-1,2))
        self.assertEqual(bernoulli_number(2), Fraction(1,6))
        self.assertEqual(partition_number(5), 7)
        self.assertEqual(partition_number(10), 42)
        self.assertEqual(barnes_g_integer(5), 12)

    def test_hypergeometric_zero(self):
        z=Interval.point(0,64)
        self.assertTrue(hyp0f1(1,z).contains(1))
        self.assertTrue(hyp1f1(2,3,z).contains(1))
        self.assertTrue(hyp2f1(1,2,3,z).contains(1))

    def test_polylog_li1_half_matches_log2(self):
        bits=64
        li=polylog_integer(1,Interval.point(Fraction(1,2),bits),tolerance_bits=24).enclosure
        self.assertIsNotNone(li.intersect(log2_interval(bits)))

    def test_hurwitz_and_dirichlet_overlap_zeta2(self):
        bits=48
        s=Interval.point(2,bits); a=Interval.point(1,bits)
        hz=hurwitz_zeta(s,a,tolerance_bits=18,max_terms=20000).enclosure
        dl=dirichlet_l(s,[1],tolerance_bits=18,max_terms=20000).enclosure
        # pi^2/6 independently supplies a reference enclosure.
        ref=pi_interval(bits).square()/6
        self.assertIsNotNone(hz.intersect(ref))
        self.assertIsNotNone(dl.intersect(ref))

    def test_digamma_and_polygamma_at_one(self):
        bits=48
        x=Interval.point(1,bits)
        psi=digamma_positive(x,tolerance_bits=18,max_terms=20000).enclosure
        self.assertIsNotNone(psi.intersect(-euler_gamma_interval(bits)))
        tri=polygamma(1,x,tolerance_bits=18,max_terms=20000).enclosure
        self.assertIsNotNone(tri.intersect(pi_interval(bits).square()/6))

    def test_incomplete_gamma_beta_simple(self):
        bits=48
        one=Interval.point(1,bits)
        x=Interval.point(Fraction(1,2),bits)
        g=lower_incomplete_gamma(one,x,tolerance_bits=16,max_depth=18)
        ref=one-(-x).exp()
        self.assertIsNotNone(g.intersect(ref))
        b=incomplete_beta(one,one,x,tolerance_bits=16,max_depth=18)
        self.assertTrue(b.contains(Fraction(1,2)))

    def test_orthogonal_polynomials(self):
        x=Interval.point(Fraction(1,2),64)
        self.assertTrue(legendre_p(2,x).contains(Fraction(-1,8)))
        self.assertTrue(chebyshev_t(2,x).contains(Fraction(-1,2)))
        self.assertTrue(chebyshev_u(2,x).contains(0))

    def test_elliptic_zero_parameter(self):
        bits=40
        m=Interval.point(0,bits)
        ref=pi_interval(bits)/2
        self.assertIsNotNone(elliptic_k(m,tolerance_bits=14,max_depth=12).intersect(ref))
        self.assertIsNotNone(elliptic_e(m,tolerance_bits=14,max_depth=12).intersect(ref))

    def test_theta3_q_zero(self):
        z=Interval.point(Fraction(1,3),48); q=Interval.point(0,48)
        self.assertTrue(jacobi_theta3(z,q,tolerance_bits=16).enclosure.contains(1))

    def test_airy_and_bessel(self):
        bits=40
        ai=airy_ai(Interval.point(0,bits),tolerance_bits=14).enclosure
        self.assertGreater(ai.lower,0)
        j0=bessel_j(0,Interval.point(0,bits),tolerance_bits=14)
        self.assertTrue(j0.contains(1))

    def test_carlson_unit_identities(self):
        bits=36; one=Interval.point(1,bits)
        for f,args in [
            (carlson_rf,(one,one,one)),
            (carlson_rd,(one,one,one)),
            (carlson_rj,(one,one,one,one)),
            (carlson_rc,(one,one)),
        ]:
            y=f(*args,tolerance_bits=12,max_depth=10)
            self.assertTrue(y.contains(1), (f.__name__,y))

    def test_complex_segment_integral(self):
        r=integrate_segment(lambda z:z,0,1,bits=48,tolerance_bits=18,max_depth=18)
        self.assertTrue(r.enclosure.real.contains(Fraction(1,2)))
        self.assertTrue(r.enclosure.imag.contains(0))

    def test_argument_principle_simple_root(self):
        p=Polynomial([-1,0,1],bits=48)
        c=polynomial_root_count_rectangle(p,Fraction(1,2),Fraction(3,2),Fraction(-1,2),Fraction(1,2),tolerance_bits=16,max_depth=22)
        self.assertEqual(c,1)

    def test_polynomial_algorithms(self):
        p=Polynomial([1,2,3],bits=48)
        pts=[0,1,2]
        vals=multipoint_evaluate(p,pts)
        q=lagrange_interpolate(pts,[v.lower for v in vals],bits=48)
        for x,v in zip(pts,vals):
            self.assertTrue(q(x).contains(v.lower))
        tree=product_tree(pts,bits=48)
        self.assertEqual(tree[-1][0].degree,3)

    def test_fft_contains_direct_dft(self):
        vals=[1,2,3,4]; bits=48
        a=fft(vals,bits=bits); b=dft(vals,bits=bits)
        for x,y in zip(a,b):
            self.assertIsNotNone(x.real.intersect(y.real))
            self.assertIsNotNone(x.imag.intersect(y.imag))

    def test_cholesky_and_exact_eigenvalues(self):
        A=Matrix([[4,1],[1,3]],bits=48)
        L=A.cholesky(); R=L@L.transpose()
        for i in range(2):
            for j in range(2):
                self.assertTrue(R[i,j].contains(A[i,j].lower))
        roots=A.exact_point_eigenvalue_intervals(bits=24)
        self.assertEqual(len(roots),2)

    def test_mpfi_remaining_utilities(self):
        import random
        x=Interval.bounds(-1,2,16)
        self.assertTrue(mpfi_has_zero(x))
        self.assertTrue(mpfi_bounded_p(x))
        self.assertTrue(mpfi_inf_p(ExtendedInterval.whole()))
        self.assertTrue(mpfi_is_empty(None))
        self.assertTrue(mpfi_put(x,3).contains(3))
        r=mpfi_random_point(x,random.Random(123))
        self.assertTrue(x.contains(r))
        mpfi_reset_error(); self.assertEqual(mpfi_is_error(),0)
        mpfi_set_error(7); self.assertEqual(mpfi_is_error(),7)
        mpfi_reset_error()

    def test_normalized_transcendentals(self):
        bits=64
        x=DyadicInterval(Dyadic(1,100000),Dyadic(1,100000),bits)
        lx=x.log()
        ref=log2_interval(bits+16)*100000
        self.assertLessEqual(lx.lower,ref.upper)
        self.assertGreaterEqual(lx.upper,ref.lower)
        e=DyadicInterval.point(1,bits).exp()
        ef=Interval.point(1,bits).exp()
        self.assertLessEqual(e.lower,ef.upper)
        self.assertGreaterEqual(e.upper,ef.lower)
        huge=DyadicInterval(Dyadic(1,20),Dyadic(1,20),bits).exp()
        self.assertGreater(huge.lo.exponent,1000000)


if __name__=='__main__': unittest.main()
