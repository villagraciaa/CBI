import unittest
from fractions import Fraction

from certified_intervals import (
    Interval, ComplexBall, Polynomial, ComplexRootBox, Matrix,
    pi_interval, jacobi_theta3_complex, riemann_theta,
    eisenstein_e4, eisenstein_e6, weierstrass_invariants,
    hyp1f1_complex, hyp2f1_complex, gamma_complex, coulomb_f,
    riemann_zeta_complex, refine_polynomial_root_interval_newton,
    certify_global_eigenvalue_enclosure,
)


def overlap(a,b):
    return a.lower <= b.upper and b.lower <= a.upper


class Parity09Tests(unittest.TestCase):
    def test_complex_zeta_special_values(self):
        bits=40
        z0=riemann_zeta_complex(ComplexBall.point(0,0,bits),tolerance_bits=16,N=10).enclosure
        zm1=riemann_zeta_complex(ComplexBall.point(-1,0,bits),tolerance_bits=16,N=10).enclosure
        self.assertTrue(z0.real.contains(Fraction(-1,2)))
        self.assertTrue(z0.imag.contains(0))
        self.assertTrue(zm1.real.contains(Fraction(-1,12)))
        self.assertTrue(zm1.imag.contains(0))
        z2=riemann_zeta_complex(ComplexBall.point(2,0,bits),tolerance_bits=16,N=10).enclosure
        ref=pi_interval(bits).square()/6
        self.assertTrue(overlap(z2.real,ref))
        self.assertTrue(z2.imag.contains(0))

    def test_complex_hypergeom_1f1_exp_identity(self):
        bits=36
        z=ComplexBall.point(Fraction(1,3),Fraction(1,7),bits)
        h=hyp1f1_complex(1,1,z,tolerance_bits=12).enclosure
        e=z.exp()
        self.assertTrue(overlap(h.real,e.real))
        self.assertTrue(overlap(h.imag,e.imag))

    def test_hyp2f1_pfaff_continuation(self):
        bits=36
        z=ComplexBall.point(-2,0,bits)
        h=hyp2f1_complex(1,1,2,z,tolerance_bits=9).enclosure
        ref=(ComplexBall.point(3,0,bits).log())/2
        self.assertTrue(overlap(h.real,ref.real))
        self.assertTrue(h.imag.contains(0))

    def test_gamma_one(self):
        g=gamma_complex(ComplexBall.point(1,0,32),tolerance_bits=4,max_depth=12).enclosure
        self.assertTrue(g.real.contains(1))
        self.assertTrue(g.imag.contains(0))

    def test_coulomb_eta_zero(self):
        bits=36
        eta=Interval.point(0,bits); rho=Interval.point(Fraction(1,2),bits)
        f=coulomb_f(0,eta,rho,tolerance_bits=9).enclosure
        s=rho.sin()
        self.assertTrue(overlap(f.real,s))
        self.assertTrue(f.imag.contains(0))

    def test_theta_genus_one_matches_theta3(self):
        bits=36
        tau=ComplexBall.point(0,1,bits)
        z0=ComplexBall.point(0,0,bits)
        rt=riemann_theta([z0],[[tau]],tolerance_bits=7,max_radius=16).enclosure
        p=pi_interval(bits)
        q=ComplexBall((-p).exp(),Interval.point(0,bits))
        th=jacobi_theta3_complex(z0,q,tolerance_bits=7).enclosure
        self.assertTrue(overlap(rt.real,th.real))
        self.assertTrue(overlap(rt.imag,th.imag))

    def test_modular_q_zero(self):
        q=ComplexBall.point(0,0,32)
        self.assertTrue(eisenstein_e4(q,tolerance_bits=8).enclosure.contains(1,0))
        self.assertTrue(eisenstein_e6(q,tolerance_bits=8).enclosure.contains(1,0))

    def test_weierstrass_square_lattice_g3_zero(self):
        g2,g3=weierstrass_invariants(ComplexBall.point(0,1,32),tolerance_bits=6)
        self.assertGreater(g2.real.upper,0)
        self.assertTrue(g3.contains_zero())

    def test_complex_interval_newton(self):
        bits=48
        p=Polynomial([1,0,1],bits=bits,complex_=True)
        box=ComplexRootBox(Fraction(-1,10),Fraction(1,10),Fraction(9,10),Fraction(11,10),1)
        refined,cert=refine_polynomial_root_interval_newton(p,box,max_iter=8)
        self.assertTrue(cert)
        self.assertLess(refined.width,box.width)
        self.assertLess(refined.height,box.height)
        self.assertTrue(refined.imag_lower <= 1 <= refined.imag_upper)

    def test_global_eigenvalue_enclosure_diagonal(self):
        bits=40
        z=ComplexBall.point(0,0,bits)
        A=Matrix([[ComplexBall.point(1,0,bits),z],[z,ComplexBall.point(2,0,bits)]],bits=bits,complex_=True)
        R=Matrix.identity(2,bits=bits,complex_=True)
        c=certify_global_eigenvalue_enclosure(A,[1,2],R,R)
        self.assertEqual(c.radius,0)
        self.assertEqual(len(c.disks),2)


if __name__=='__main__': unittest.main()

class Parity09ExtendedTests(unittest.TestCase):
    def test_eta_and_lambda_square_lattice(self):
        bits=32
        tau=ComplexBall.point(0,1,bits)
        eta=__import__('certified_intervals',fromlist=['dedekind_eta']).dedekind_eta(tau,tolerance_bits=7).enclosure
        self.assertGreater(eta.real.lower,0)
        self.assertTrue(eta.imag.contains(0))
        lam=__import__('certified_intervals',fromlist=['modular_lambda']).modular_lambda(tau,tolerance_bits=6,max_radius=16)
        self.assertTrue(lam.real.contains(Fraction(1,2)))
        self.assertTrue(lam.imag.contains(0))

    def test_riemann_theta_odd_derivative_zero_symmetry(self):
        bits=32
        tau=ComplexBall.point(0,1,bits)
        zero=ComplexBall.point(0,0,bits)
        d=__import__('certified_intervals',fromlist=['riemann_theta']).riemann_theta([zero],[[tau]],derivative=[1],tolerance_bits=6,max_radius=16).enclosure
        self.assertTrue(d.contains_zero())

    def test_complex_erf_odd(self):
        from certified_intervals import erf_complex
        bits=32
        z=ComplexBall.point(Fraction(1,4),Fraction(1,7),bits)
        a=erf_complex(z,tolerance_bits=8).enclosure
        b=erf_complex(-z,tolerance_bits=8).enclosure
        s=a+b
        self.assertTrue(s.contains_zero())

    def test_complex_bessel_origin(self):
        from certified_intervals import bessel_j_integer_complex
        bits=32; z=ComplexBall.point(0,0,bits)
        self.assertTrue(bessel_j_integer_complex(0,z,tolerance_bits=6).enclosure.contains(1,0))
        self.assertTrue(bessel_j_integer_complex(1,z,tolerance_bits=6).enclosure.contains(0,0))

    def test_multiple_zeta_depth_one(self):
        from certified_intervals import multiple_zeta
        bits=36
        v=multiple_zeta([2],bits=bits,N=96)
        self.assertTrue(overlap(v,pi_interval(bits).square()/6))

    def test_multiple_polylog_depth_one(self):
        from certified_intervals import multiple_polylog, log2_interval
        bits=36
        v=multiple_polylog([1],[Fraction(1,2)],bits=bits,N=32)
        self.assertTrue(overlap(v,log2_interval(bits)))

    def test_epstein_positive(self):
        from certified_intervals import epstein_zeta
        v=epstein_zeta([[1,0],[0,1]],2,bits=32,N=5)
        self.assertGreater(v.lower,0)

    def test_trivial_zeta_zero_theorem(self):
        from certified_intervals import certify_trivial_zeta_zero, count_zeta_zeros_left_half_plane
        c=certify_trivial_zeta_zero(3)
        self.assertEqual(c.zero,-6)
        self.assertEqual(c.multiplicity,1)
        self.assertEqual(count_zeta_zeros_left_half_plane(-7,-1,-1,1),3)

class Parity09DirichletEllipticTests(unittest.TestCase):
    def test_complex_hurwitz_at_a1(self):
        from certified_intervals import hurwitz_zeta_complex
        bits=32; s=ComplexBall.point(2,0,bits)
        h=hurwitz_zeta_complex(s,1,tolerance_bits=9,N=8,max_order=16).enclosure
        self.assertTrue(overlap(h.real,pi_interval(bits).square()/6))
        self.assertTrue(h.imag.contains(0))

    def test_dirichlet_beta_at_two(self):
        from certified_intervals import dirichlet_l_complex, catalan_interval
        bits=32; s=ComplexBall.point(2,0,bits)
        L=dirichlet_l_complex(s,[1,0,-1,0],tolerance_bits=9,N=8,max_order=16).enclosure
        self.assertTrue(overlap(L.real,catalan_interval(bits)))
        self.assertTrue(L.imag.contains(0))

    def test_complex_complete_elliptic_zero(self):
        from certified_intervals import elliptic_k_complex, elliptic_e_complex
        bits=32; m=ComplexBall.point(0,0,bits); ref=pi_interval(bits)/2
        K=elliptic_k_complex(m,tolerance_bits=7).enclosure
        E=elliptic_e_complex(m,tolerance_bits=7).enclosure
        self.assertTrue(overlap(K.real,ref)); self.assertTrue(K.imag.contains(0))
        self.assertTrue(overlap(E.real,ref)); self.assertTrue(E.imag.contains(0))

    def test_complex_carlson_rf_unit(self):
        from certified_intervals import carlson_rf_complex
        bits=32; one=ComplexBall.point(1,0,bits)
        r=carlson_rf_complex(one,one,one,tolerance_bits=7,max_depth=8).enclosure
        self.assertTrue(r.contains(1,0))
