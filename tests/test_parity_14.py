import unittest
from fractions import Fraction

from certified_intervals import Matrix, ComplexBall
from certified_intervals.rump_spectral import (
    approx_eig_implicit_qr, certify_eigencluster_rump,
    certify_multiple_spectrum_rump, group_approximate_eigenvalues, certify_multiple_spectrum_rump_auto,
)


class ImplicitQRTests(unittest.TestCase):
    def test_dense_simple_spectrum(self):
        F=Fraction
        A=Matrix([[F(1),F(-1,2),F(1,2)],
                  [F(3),F(-9,2),F(5,2)],
                  [F(15),F(-49,2),F(21,2)]],bits=96,complex_=True)
        ap=approx_eig_implicit_qr(A,tol=1e-13,maxiter=1000)
        self.assertTrue(ap.converged)
        self.assertEqual(sorted(round(z.real,8) for z in ap.eigenvalues),[1.0,2.0,4.0])
        self.assertLess(ap.residual_subdiagonal,1e-8)

    def test_upper_triangular_nonnormal(self):
        A=Matrix([[1,10,3],[0,2,4],[0,0,5]],bits=80,complex_=True)
        ap=approx_eig_implicit_qr(A,maxiter=200)
        self.assertTrue(ap.converged)
        self.assertEqual(sorted(round(z.real,8) for z in ap.eigenvalues),[1.0,2.0,5.0])


class RumpClusterTests(unittest.TestCase):
    def test_exact_jordan_cluster(self):
        A=Matrix([[1,1],[0,1]],bits=80,complex_=True)
        X=Matrix.identity(2,bits=80,complex_=True)
        c=certify_eigencluster_rump(A,1,X)
        self.assertTrue(c.strict_fixed_point_inclusion)
        self.assertEqual(c.at_least_count,2)
        self.assertTrue(c.cluster_enclosure.contains(1,0))
        # The restriction must contain the exact Jordan block.
        self.assertTrue(c.restriction[0,0].contains(1,0))
        self.assertTrue(c.restriction[0,1].contains(1,0))
        self.assertTrue(c.restriction[1,1].contains(1,0))

    def test_mixed_cluster_exact_counts(self):
        A=Matrix([[1,1,0],[0,1,0],[0,0,3]],bits=96,complex_=True)
        vals=(1+0j,1+0j,3+0j)
        vecs=((1+0j,0j,0j),(0j,1+0j,0j),(0j,0j,1+0j))
        cert=certify_multiple_spectrum_rump(A,vals,vecs,((0,1),(2,)))
        self.assertTrue(cert.exact_counts_by_disjointness)
        self.assertEqual(sorted(cert.multiplicities),[1,2])

    def test_interval_family_cluster(self):
        b=96; e=Fraction(1,10**10)
        def cb(x): return ComplexBall.bounds(Fraction(x)-e,Fraction(x)+e,-e,e,b)
        A=Matrix([[cb(1),cb(Fraction(1,100)),cb(0)],
                  [cb(0),cb(1),cb(0)],
                  [cb(0),cb(0),cb(3)]],bits=b,complex_=True)
        X=Matrix([[1,0],[0,1],[0,0]],bits=b,complex_=True)
        c=certify_eigencluster_rump(A,1,X,guard_bits=48)
        self.assertEqual(c.at_least_count,2)
        self.assertTrue(c.matrix_family_is_inexact)

    def test_auto_multiple_jordan(self):
        A=Matrix([[1,1,0],[0,1,0],[0,0,3]],bits=96,complex_=True)
        ap,groups,cert=certify_multiple_spectrum_rump_auto(A,maxiter=200)
        self.assertTrue(ap.converged)
        self.assertEqual(sorted(len(g) for g in groups),[1,2])
        self.assertEqual(sorted(cert.multiplicities),[1,2])

    def test_grouping_is_heuristic_only(self):
        g=group_approximate_eigenvalues([1+0j,1+1e-10j,3+0j],relative_threshold=1e-8)
        self.assertEqual(sorted(len(x) for x in g),[1,2])


if __name__=='__main__':
    unittest.main()
