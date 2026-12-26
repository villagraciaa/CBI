import unittest
from fractions import Fraction

from certified_intervals import Matrix, ComplexBall
from certified_intervals.adaptive_spectral import (
    balance_midpoint_power2, approx_eig_francis_qr, certify_simple_spectrum_adaptive,
)


class BalanceFrancisTests(unittest.TestCase):
    def test_power2_balance_changes_bad_scale(self):
        F=Fraction
        A=Matrix([[1,F(2)**20,0],[F(1,2**20),2,1],[0,1,4]],bits=80,complex_=True)
        b=balance_midpoint_power2(A)
        self.assertTrue(b.changed)
        self.assertTrue(any(e != 0 for e in b.exponents))

    def test_francis_dense_real(self):
        F=Fraction
        A=Matrix([[F(1),F(-1,2),F(1,2)],
                  [F(3),F(-9,2),F(5,2)],
                  [F(15),F(-49,2),F(21,2)]],bits=80,complex_=True)
        ap=approx_eig_francis_qr(A,tol=1e-12,maxiter=500,balance=True)
        self.assertTrue(ap.converged)
        self.assertTrue(ap.used_double_shift)
        self.assertEqual(sorted(round(z.real,7) for z in ap.eigenvalues),[1.0,2.0,4.0])

    def test_francis_dense_complex(self):
        F=Fraction
        A=Matrix([[complex(1,0.5),F(-1,2),F(1,2)],
                  [3,complex(-4.5,0.5),F(5,2)],
                  [15,F(-49,2),complex(10.5,0.5)]],bits=96,complex_=True)
        ap=approx_eig_francis_qr(A,tol=1e-12,maxiter=1000)
        self.assertTrue(ap.converged)
        self.assertTrue(ap.used_double_shift)
        vals=sorted((round(z.real,6),round(z.imag,6)) for z in ap.eigenvalues)
        self.assertEqual(vals,[(1.0,0.5),(2.0,0.5),(4.0,0.5)])

    def test_francis_complex_fallback_still_converges(self):
        A=Matrix([[complex(1,2),3,0],[0,complex(-2,1),1],[0,0,4]],bits=80,complex_=True)
        ap=approx_eig_francis_qr(A,maxiter=100)
        self.assertTrue(ap.converged)
        vals=sorted((round(z.real,6),round(z.imag,6)) for z in ap.eigenvalues)
        self.assertEqual(vals,[(-2.0,1.0),(1.0,2.0),(4.0,0.0)])


class AdaptiveCertifiedSpectrumTests(unittest.TestCase):
    def test_left_right_krawczyk_certificates(self):
        A=Matrix([[1,10],[0,2]],bits=80,complex_=True)
        c=certify_simple_spectrum_adaptive(A,initial_guard_bits=16,max_guard_bits=128,maxiter=200)
        self.assertEqual(len(c.eigenpairs),2)
        self.assertTrue(c.hm_certificate.pairwise_disjoint)
        for ep in c.eigenpairs:
            self.assertTrue(ep.biorthogonal_nonzero)
            # certified normalized left row times certified right column contains one
            s=ComplexBall.point(0,0,ep.right.work_bits)
            for j,x in enumerate([ep.right.basis[k,0] for k in range(A.nrows)]):
                s=s+ep.normalized_left_row[j]*x
            self.assertTrue(s.contains(1,0))

    def test_interval_family_simple_spectrum(self):
        b=80; e=Fraction(1,10**12)
        def cb(x): return ComplexBall.bounds(Fraction(x)-e,Fraction(x)+e,-e,e,b)
        A=Matrix([[cb(1),cb(Fraction(1,10))],[cb(0),cb(3)]],bits=b,complex_=True)
        c=certify_simple_spectrum_adaptive(A,initial_guard_bits=24,max_guard_bits=192,maxiter=300)
        self.assertEqual(len(c.eigenpairs),2)
        self.assertTrue(all(ep.right.matrix_family_is_inexact for ep in c.eigenpairs))


if __name__=='__main__':
    unittest.main()
