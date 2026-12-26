import unittest
from fractions import Fraction

from certified_intervals import (
    ComplexBall, Matrix, pi_interval,
    square_free_decomposition, isolate_exact_polynomial_root_clusters,
    certify_hermitian_eigenpair, certify_hermitian_invariant_subspace,
    gamma_complex_continued, hyp2f1_complex_connection,
    isolate_zeta_simple_root,
)


def _mul(a,b):
    out=[Fraction(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b): out[i+j]+=x*y
    return out


def _overlap(a,b):
    return a.lower<=b.upper and b.lower<=a.upper


class Parity10RootClusterTests(unittest.TestCase):
    def test_square_free_multiplicity_decomposition(self):
        p=[Fraction(1)]
        for _ in range(2): p=_mul(p,[-1,1])
        for _ in range(3): p=_mul(p,[2,1])
        d=square_free_decomposition(p)
        got={(tuple(f),m) for f,m in d}
        self.assertIn(((Fraction(-1),Fraction(1)),2),got)
        self.assertIn(((Fraction(2),Fraction(1)),3),got)

    def test_global_root_clusters_with_multiplicity(self):
        p=[Fraction(1)]
        for _ in range(2): p=_mul(p,[-1,1])
        for _ in range(3): p=_mul(p,[2,1])
        roots=isolate_exact_polynomial_root_clusters(p,bits=72)
        self.assertEqual(len(roots),2)
        by_mult={r.multiplicity:r for r in roots}
        self.assertTrue(by_mult[2].contains(1))
        self.assertTrue(by_mult[3].contains(-2))


class Parity10SpectralTests(unittest.TestCase):
    def test_hermitian_eigenpair_residual_certificate(self):
        bits=56; z=ComplexBall.point(0,0,bits)
        A=Matrix([[2,z],[z,5]],bits=bits,complex_=True)
        c=certify_hermitian_eigenpair(A,[1,Fraction(1,128)],separation_lower=Fraction(29,10))
        self.assertTrue(c.eigenvalue_enclosure.contains(2))
        self.assertGreater(c.residual_norm_upper,0)
        self.assertLess(c.angle_sin_upper,Fraction(1,50))

    def test_hermitian_invariant_subspace_exact(self):
        bits=48; z=ComplexBall.point(0,0,bits)
        A=Matrix([[2,z],[z,5]],bits=bits,complex_=True)
        Q=Matrix([[1],[0]],bits=bits,complex_=True)
        c=certify_hermitian_invariant_subspace(A,Q,spectral_gap_lower=3)
        self.assertEqual(c.residual_frobenius_upper,0)
        self.assertEqual(c.sin_theta_upper,0)
        self.assertTrue(c.projected_matrix[0,0].real.contains(2))


class Parity10ContinuationTests(unittest.TestCase):
    def test_gamma_negative_half_continuation(self):
        bits=48
        g=gamma_complex_continued(ComplexBall.point(Fraction(-1,2),0,bits),tolerance_bits=5,max_depth=12).enclosure
        ref=-2*pi_interval(bits).sqrt()
        self.assertTrue(_overlap(g.real,ref))
        self.assertTrue(g.imag.contains(0))

    def test_hyp2f1_infinity_connection_symmetry(self):
        bits=40; z=ComplexBall.point(3,1,bits)
        a=Fraction(1,2); b=1; c=Fraction(3,2)
        x=hyp2f1_complex_connection(a,b,c,z,tolerance_bits=8,max_depth=10).enclosure
        y=hyp2f1_complex_connection(b,a,c,z,tolerance_bits=8,max_depth=10).enclosure
        self.assertTrue(_overlap(x.real,y.real))
        self.assertTrue(_overlap(x.imag,y.imag))


class Parity10ZetaTests(unittest.TestCase):
    def test_adaptive_trivial_zero_isolation(self):
        c=isolate_zeta_simple_root(-2,Fraction(1,2048),target_radius=Fraction(1,8192),
                                   bits=64,tolerance_bits=18,N=20,max_order=48,max_iter=10)
        self.assertLessEqual(c.radius,Fraction(1,8192))
        self.assertTrue(c.box.real.contains(-2))
        self.assertTrue(c.box.imag.contains(0))


if __name__=='__main__':
    unittest.main()
