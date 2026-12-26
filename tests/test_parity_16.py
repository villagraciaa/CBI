import unittest
from fractions import Fraction

from certified_intervals import ComplexBall, Interval, Matrix, Polynomial
from certified_intervals.adaptive_spectral import certify_simple_spectrum_adaptive
from certified_intervals.elementary_validation import (
    validate_primary_sin_point, validate_primary_cos_point, validate_primary_atan_point,
)
from certified_intervals.production_roots import (
    approx_roots_wdk, kobel_root_inclusion, validate_root_candidates_kobel,
    _point, _raw_coefficients, _poly_value_derivative_point_raw, _poly_value_derivative,
)
from certified_intervals.validation import exp_certificate, log_certificate, verify_exp_certificate, verify_log_certificate


class PerformanceHardeningCorrectness(unittest.TestCase):
    def test_high_precision_exp_log_independent(self):
        bits=1024
        ex=Fraction(1,3); ly=Fraction(7,5)
        pe=Interval.point(ex,bits).exp(); ce=exp_certificate(ex,bits,20)
        pl=Interval.point(ly,bits).log(); cl=log_certificate(ly,bits,20)
        self.assertTrue(verify_exp_certificate(ce) and pe.lower<=ce.lower and ce.upper<=pe.upper)
        self.assertTrue(verify_log_certificate(cl) and pl.lower<=cl.lower and cl.upper<=pl.upper)

    def test_high_precision_trig_independent(self):
        bits=512; x=Fraction(1,3)
        self.assertTrue(validate_primary_sin_point(x,bits)[0])
        self.assertTrue(validate_primary_cos_point(x,bits)[0])
        self.assertTrue(validate_primary_atan_point(x,bits)[0])

    def test_fused_complex_matrix_product_matches_scalar_reference(self):
        b=96; e=Fraction(1,10**9)
        def cb(x): return ComplexBall.bounds(Fraction(x)-e,Fraction(x)+e,-e,e,b)
        A=Matrix([[cb(1),cb(2),cb(-1)],[cb(0),cb(3),cb(4)],[cb(2),cb(-2),cb(1)]],bits=b,complex_=True)
        B=Matrix([[cb(2),cb(0),cb(1)],[cb(-1),cb(1),cb(3)],[cb(4),cb(2),cb(0)]],bits=b,complex_=True)
        C=A@B
        z=ComplexBall.point(0,0,b)
        for i in range(3):
            for j in range(3):
                ref=z
                for k in range(3):
                    ref=ref+A[i,k]*B[k,j]
                self.assertGreaterEqual(C[i,j].real.lo, ref.real.lo)
                self.assertLessEqual(C[i,j].real.hi, ref.real.hi)
                self.assertGreaterEqual(C[i,j].imag.lo, ref.imag.lo)
                self.assertLessEqual(C[i,j].imag.hi, ref.imag.hi)

    def test_batched_kobel_matches_single_certificates(self):
        p=Polynomial([-1]+[0]*7+[1],bits=96,complex_=True)
        ap=approx_roots_wdk(p,maxiter=500)
        batch=validate_root_candidates_kobel(p,ap.roots)
        self.assertTrue(batch.all_roots_isolated)
        singles=[kobel_root_inclusion(p,z) for z in ap.roots]
        by_center={(d.center.real.lo,d.center.imag.lo):(d.radius,d.derivative_lower) for d in singles}
        for d in batch.disks:
            self.assertEqual((d.radius,d.derivative_lower),by_center[(d.center.real.lo,d.center.imag.lo)])


    def test_fused_kobel_horner_matches_compositional_reference(self):
        bits=130
        p=Polynomial([Fraction(1,7),Fraction(-2,5),Fraction(3,11),1],bits=bits,complex_=True)
        z=_point(complex(0.3,-0.2),bits)
        rawv,rawd=_poly_value_derivative_point_raw(_raw_coefficients(p),z.real.lo,z.imag.lo,bits)
        v,d=_poly_value_derivative(p,z)
        self.assertEqual(rawv,(v.real.lo,v.real.hi,v.imag.lo,v.imag.hi))
        self.assertEqual(rawd,(d.real.lo,d.real.hi,d.imag.lo,d.imag.hi))

    def test_fast_krawczyk_path_retains_certification(self):
        A=Matrix([[1,10],[0,2]],bits=80,complex_=True)
        c=certify_simple_spectrum_adaptive(A,initial_guard_bits=16,max_guard_bits=128,maxiter=200)
        self.assertEqual(len(c.eigenpairs),2)
        self.assertTrue(all(ep.biorthogonal_nonzero for ep in c.eigenpairs))
        self.assertTrue(all(ep.right.preconditioner == 'dyadic-float' for ep in c.eigenpairs))
        self.assertTrue(all(ep.left_adjoint.preconditioner == 'dyadic-float' for ep in c.eigenpairs))


if __name__=='__main__':
    unittest.main()
