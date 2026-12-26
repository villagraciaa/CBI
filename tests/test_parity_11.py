import unittest
from fractions import Fraction

from certified_intervals import (
    ComplexBall, Matrix, Polynomial,
    certify_ball_polynomial_cluster, isolate_ball_polynomial_root_clusters,
    certify_nonnormal_eigenpair, certify_nonnormal_invariant_pair,
)


class InexactPolynomialClusters(unittest.TestCase):
    bits = 64

    def cb(self, re, im=0, eps=Fraction(1,10**10)):
        return ComplexBall.bounds(
            Fraction(re)-eps, Fraction(re)+eps,
            Fraction(im)-eps, Fraction(im)+eps,
            self.bits,
        )

    def test_repeated_root_cluster_under_uncertainty(self):
        p = Polynomial([self.cb(1), self.cb(-2), self.cb(1)], bits=self.bits, complex_=True)
        c = certify_ball_polynomial_cluster(p, (1,0), Fraction(1,32), 2)
        self.assertEqual(c.count, 2)
        self.assertGreater(c.rouche_margin, 0)
        self.assertTrue(c.contains(1,0))

    def test_global_two_simple_clusters(self):
        p = Polynomial([self.cb(-1), self.cb(0), self.cb(1)], bits=self.bits, complex_=True)
        cs = isolate_ball_polynomial_root_clusters(p)
        self.assertEqual(len(cs), 2)
        self.assertEqual(sum(c.count for c in cs), 2)
        self.assertTrue(any(c.contains(-1,0) for c in cs))
        self.assertTrue(any(c.contains(1,0) for c in cs))

    def test_complex_midpoint_roots(self):
        p = Polynomial([self.cb(1), self.cb(0), self.cb(1)], bits=self.bits, complex_=True)
        cs = isolate_ball_polynomial_root_clusters(p)
        self.assertEqual(len(cs), 2)
        self.assertTrue(any(c.contains(0,1) for c in cs))
        self.assertTrue(any(c.contains(0,-1) for c in cs))

    def test_large_uncertainty_fails_conservatively(self):
        eps=Fraction(1,10)
        p = Polynomial([self.cb(1,eps=eps), self.cb(-2,eps=eps), self.cb(1,eps=eps)], bits=self.bits, complex_=True)
        with self.assertRaises(ArithmeticError):
            certify_ball_polynomial_cluster(p,(1,0),Fraction(1,32),2)

    def test_global_requires_fixed_degree(self):
        lead=ComplexBall.bounds(-1,1,-1,1,self.bits)
        p=Polynomial([self.cb(-1),self.cb(0),lead],bits=self.bits,complex_=True)
        with self.assertRaises(ArithmeticError):
            isolate_ball_polynomial_root_clusters(p)


class NonnormalKrawczyk(unittest.TestCase):
    bits=64

    def setUp(self):
        self.A=Matrix([[1,10],[0,2]],bits=self.bits,complex_=True)

    def test_first_eigenpair(self):
        c=certify_nonnormal_eigenpair(
            self.A,[1,0],1,normalization_row=0,
            initial_radius=Fraction(1,256),max_tries=8,
        )
        self.assertTrue(c.strict_krawczyk_inclusion)
        self.assertTrue(c.eigenvalue.contains(1,0))
        self.assertTrue(c.basis[0,0].contains(1,0))
        self.assertTrue(c.basis[1,0].contains(0,0))

    def test_second_eigenpair(self):
        c=certify_nonnormal_eigenpair(
            self.A,[10,1],2,normalization_row=1,
            initial_radius=Fraction(1,256),max_tries=8,
        )
        self.assertTrue(c.eigenvalue.contains(2,0))
        self.assertTrue(c.basis[0,0].contains(10,0))
        self.assertTrue(c.basis[1,0].contains(1,0))

    def test_full_invariant_pair(self):
        X=Matrix.identity(2,bits=self.bits,complex_=True)
        c=certify_nonnormal_invariant_pair(
            self.A,X,self.A,normalization_rows=[0,1],
            initial_radius=Fraction(1,256),max_tries=8,
        )
        self.assertEqual(c.dimension,2)
        self.assertTrue(c.restriction[0,0].contains(1,0))
        self.assertTrue(c.restriction[0,1].contains(10,0))
        self.assertTrue(c.restriction[1,1].contains(2,0))

    def test_uniform_interval_matrix_family(self):
        e=Fraction(1,100000)
        A=Matrix([
            [ComplexBall.bounds(1-e,1+e,-e,e,self.bits),ComplexBall.bounds(10-e,10+e,-e,e,self.bits)],
            [ComplexBall.bounds(-e,e,-e,e,self.bits),ComplexBall.bounds(2-e,2+e,-e,e,self.bits)],
        ],bits=self.bits,complex_=True)
        c=certify_nonnormal_eigenpair(
            A,[1,0],1,normalization_row=0,
            initial_radius=Fraction(1,64),max_tries=10,
        )
        self.assertTrue(c.matrix_family_is_inexact)
        self.assertTrue(c.eigenvalue.contains(1,0))

    def test_bad_approximation_fails_conservatively(self):
        with self.assertRaises(ArithmeticError):
            certify_nonnormal_eigenpair(
                self.A,[1,1],50,normalization_row=0,
                initial_radius=Fraction(1,4096),max_tries=2,
            )


if __name__ == '__main__':
    unittest.main()
