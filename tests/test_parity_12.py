import unittest
from fractions import Fraction

from certified_intervals import (
    ComplexBall, Matrix, Polynomial,
    certify_exact_jordan_structure, certify_exact_jordan_chain, find_exact_jordan_chains,
    approx_eig_qr, certify_simple_spectrum_similarity, certify_simultaneous_simple_eigenpairs, certify_spectrum_auto,
    isolate_ball_polynomial_root_clusters, isolate_ball_polynomial_root_clusters_agglomerated,
)


class ExactJordanCertification(unittest.TestCase):
    def test_single_jordan_block(self):
        A=Matrix([[2,1,0],[0,2,1],[0,0,2]],bits=64,complex_=True)
        s=certify_exact_jordan_structure(A,2)
        self.assertEqual(s.block_sizes,(3,))
        self.assertEqual(s.nullities,(1,2,3))
        self.assertTrue(s.defective)
        c=certify_exact_jordan_chain(A,2,[[1,0,0],[0,1,0],[0,0,1]])
        self.assertEqual(c.length,3)
        structure,chains=find_exact_jordan_chains(A,2)
        self.assertEqual(structure.block_sizes,(3,))
        self.assertEqual(tuple(x.length for x in chains),(3,))

    def test_mixed_jordan_blocks(self):
        A=Matrix([[3,1,0],[0,3,0],[0,0,3]],bits=64,complex_=True)
        s,chains=find_exact_jordan_chains(A,3)
        self.assertEqual(s.block_sizes,(2,1))
        self.assertEqual(s.geometric_multiplicity,2)
        self.assertEqual(sorted((c.length for c in chains),reverse=True),[2,1])

    def test_inexact_matrix_rejected_for_exact_jordan_claim(self):
        b=64; e=Fraction(1,10**6)
        A=Matrix([[ComplexBall.bounds(2-e,2+e,0,0,b),1],[0,2]],bits=b,complex_=True)
        with self.assertRaises(ValueError):
            certify_exact_jordan_structure(A,2)


class SimultaneousSpectrumCertification(unittest.TestCase):
    def setUp(self):
        self.A=Matrix([[1,10],[0,2]],bits=64,complex_=True)
        self.T=Matrix([[1,10],[0,1]],bits=64,complex_=True)

    def test_similarity_gershgorin_simple_spectrum(self):
        c=certify_simple_spectrum_similarity(self.A,self.T)
        self.assertTrue(c.pairwise_disjoint)
        self.assertEqual(len(c.disks),2)
        self.assertTrue(c.disks[0].center.contains(1,0))
        self.assertTrue(c.disks[1].center.contains(2,0))

    def test_simultaneous_eigenpairs(self):
        c=certify_simultaneous_simple_eigenpairs(
            self.A,self.T,eigenvalues0=[1,2],initial_radius=Fraction(1,256),max_tries=8,
        )
        self.assertTrue(c.certified_diagonalizable)
        self.assertTrue(c.eigenpairs[0].eigenvalue.contains(1,0))
        self.assertTrue(c.eigenpairs[1].eigenvalue.contains(2,0))
        self.assertIsNotNone(c.left_basis)

    def test_auto_qr_then_certificate(self):
        ap,c=certify_spectrum_auto(self.A,initial_radius=Fraction(1,64),max_tries=12)
        self.assertTrue(ap.converged)
        self.assertTrue(c.certified_diagonalizable)
        self.assertTrue(any(p.eigenvalue.contains(1,0) for p in c.eigenpairs))
        self.assertTrue(any(p.eigenvalue.contains(2,0) for p in c.eigenpairs))

    def test_interval_family_similarity_split(self):
        b=64; e=Fraction(1,10**7)
        A=Matrix([
            [ComplexBall.bounds(1-e,1+e,-e,e,b),ComplexBall.bounds(10-e,10+e,-e,e,b)],
            [ComplexBall.bounds(-e,e,-e,e,b),ComplexBall.bounds(2-e,2+e,-e,e,b)],
        ],bits=b,complex_=True)
        c=certify_simple_spectrum_similarity(A,self.T)
        self.assertTrue(c.matrix_family_is_inexact)
        self.assertTrue(c.pairwise_disjoint)


class AgglomeratedRootClusters(unittest.TestCase):
    def test_uncertainty_merges_close_roots(self):
        b=64; unc=Fraction(1,10**8)
        def cb(re,e=Fraction(0)):
            return ComplexBall.bounds(Fraction(re)-e,Fraction(re)+e,0,0,b)
        p=Polynomial([
            cb(Fraction(-1,10**8),unc), cb(0), cb(1)
        ],bits=b,complex_=True)
        with self.assertRaises(ArithmeticError):
            isolate_ball_polynomial_root_clusters(p)
        cs=isolate_ball_polynomial_root_clusters_agglomerated(p)
        self.assertEqual(len(cs),1)
        self.assertEqual(cs[0].count,2)
        self.assertGreater(cs[0].rouche_margin,0)
        self.assertTrue(cs[0].contains(0,0))

    def test_agglomerated_preserves_separated_roots(self):
        b=64; e=Fraction(1,10**12)
        def cb(re): return ComplexBall.bounds(Fraction(re)-e,Fraction(re)+e,0,0,b)
        p=Polynomial([cb(-1),cb(0),cb(1)],bits=b,complex_=True)
        cs=isolate_ball_polynomial_root_clusters_agglomerated(p)
        self.assertEqual(len(cs),2)
        self.assertEqual(sum(c.count for c in cs),2)


if __name__=='__main__':
    unittest.main()
