import unittest
from fractions import Fraction

from certified_intervals import ComplexBall, Matrix, Polynomial
from certified_intervals.production_roots import (
    newton_polygon_initial_roots, approx_roots_wdk, kobel_root_inclusion,
    validate_root_candidates_kobel, find_roots_wdk_certified,
)
from certified_intervals.production_spectral import (
    approx_eig_hessenberg_qr, certify_simple_spectrum_hm,
    certify_spectrum_hm_auto, certify_spectrum_gershgorin_clusters,
)


class ProductionRootTests(unittest.TestCase):
    def test_degree16_roots_of_unity_certified(self):
        p=Polynomial([-1]+[0]*15+[1],bits=96,complex_=True)
        ap,cert=find_roots_wdk_certified(p,maxiter=500)
        self.assertTrue(ap.converged)
        self.assertTrue(cert.all_roots_isolated)
        self.assertEqual(cert.isolated_count,16)

    def test_newton_polygon_extreme_root_scales(self):
        p=Polynomial([1,-(Fraction(10**6)+Fraction(1,10**6)),1],bits=96,complex_=True)
        starts=newton_polygon_initial_roots(p)
        self.assertEqual(len(starts),2)
        ap,cert=find_roots_wdk_certified(p,maxiter=500)
        self.assertTrue(cert.all_roots_isolated)
        self.assertTrue(any(d.contains(Fraction(1,10**6),0) for d in cert.disks))
        self.assertTrue(any(d.contains(10**6,0) for d in cert.disks))

    def test_kobel_interval_coefficients(self):
        b=80; e=Fraction(1,10**18)
        def cb(x): return ComplexBall.bounds(Fraction(x)-e,Fraction(x)+e,-e,e,b)
        p=Polynomial([cb(-1),cb(0),cb(0),cb(0),cb(1)],bits=b,complex_=True)
        ap=approx_roots_wdk(p,maxiter=500)
        cert=validate_root_candidates_kobel(p,ap.roots)
        self.assertTrue(cert.all_roots_isolated)
        self.assertEqual(cert.isolated_count,4)
        self.assertTrue(all(d.derivative_lower>0 for d in cert.disks))

    def test_kobel_single_disk(self):
        p=Polynomial([-2,0,1],bits=80,complex_=True)
        d=kobel_root_inclusion(p,2**0.5)
        self.assertGreaterEqual(d.radius,0)
        self.assertGreater(d.derivative_lower,0)


class ProductionSpectralTests(unittest.TestCase):
    def test_dense_hessenberg_qr_and_hm_auto(self):
        F=Fraction
        A=Matrix([[F(1),F(-1,2),F(1,2)],
                  [F(3),F(-9,2),F(5,2)],
                  [F(15),F(-49,2),F(21,2)]],bits=96,complex_=True)
        ap,cert=certify_spectrum_hm_auto(A,maxiter=1000,tol=1e-13)
        self.assertTrue(ap.converged)
        self.assertTrue(cert.pairwise_disjoint)
        mids=sorted(round(float(z.real.midpoint),10) for z in cert.eigenvalue_boxes)
        self.assertEqual(mids,[1.0,2.0,4.0])
        self.assertGreater(cert.sigma,0)

    def test_hm_direct_exact_transform(self):
        A=Matrix([[1,10],[0,2]],bits=80,complex_=True)
        T=Matrix([[1,10],[0,1]],bits=80,complex_=True)
        c=certify_simple_spectrum_hm(A,T)
        self.assertTrue(c.pairwise_disjoint)
        self.assertEqual(len(c.eigenvalue_boxes),2)
        self.assertGreaterEqual(c.eigenvector_correction_bound,0)

    def test_gershgorin_defective_cluster(self):
        A=Matrix([[1,Fraction(1,100)],[0,1]],bits=80,complex_=True)
        T=Matrix.identity(2,bits=80,complex_=True)
        c=certify_spectrum_gershgorin_clusters(A,T)
        self.assertTrue(c.counts_sum_to_dimension)
        self.assertEqual(len(c.clusters),1)
        self.assertEqual(c.clusters[0].count,2)
        self.assertTrue(c.clusters[0].enclosure.contains(1,0))

    def test_gershgorin_interval_family_clusters(self):
        b=80; e=Fraction(1,10**6)
        def cb(x): return ComplexBall.bounds(Fraction(x)-e,Fraction(x)+e,-e,e,b)
        A=Matrix([[cb(1),cb(Fraction(1,100))],[cb(0),cb(1)]],bits=b,complex_=True)
        T=Matrix.identity(2,bits=b,complex_=True)
        c=certify_spectrum_gershgorin_clusters(A,T)
        self.assertEqual(sum(x.count for x in c.clusters),2)
        self.assertEqual(len(c.clusters),1)


if __name__=='__main__':
    unittest.main()
