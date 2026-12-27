"""Certified binary interval, ball, complex and general validated numerical arithmetic."""
from .core import Interval, Ball, pi_interval, e_interval, log2_interval
from .dyadic import Dyadic, DyadicInterval, DyadicBall, compare_dyadic
from .complex import ComplexBall, argument_interval
from .polynomial import Polynomial, RootInterval, isolate_real_roots, sturm_root_count, square_free_part
from .linalg import Matrix
from .series import Series
from .calculus import (
    DualInterval, IntegralResult, NewtonResult,
    derivative_enclosure, integrate, interval_newton, interval_newton_ad,
)
from .transforms import dft, idft, cyclic_convolution
from .fft import fft, ifft
from .fast_convolution import (
    convolution_exact, convolution_ntt, convolution_method, certified_fft_convolution,
    convolution_range_exact, convolution_middle_exact,
)
from .fast_matrix import (
    matmul_int, matmul_strassen_int, matmul_blocked_int, matmul_waksman_int,
    interval_matmul_block_hull_raw, interval_matmul_midrad_raw, complex_interval_matmul_midrad_raw,
)
from .tuning import (PROFILE_SCHEMA_VERSION, PerformanceProfile, calibrate_performance, get_active_profile,
    set_active_profile, clear_active_profile)
from .poly_algorithms import polynomial_divmod, product_tree, multipoint_evaluate, lagrange_interpolate, taylor_shift
from .complex_calculus import (ComplexIntegralResult, integrate_segment, integrate_path, integrate_rectangle_boundary,
    polynomial_root_count_rectangle, ComplexRootBox, isolate_complex_roots, refine_polynomial_root_interval_newton)
from .mpfi_compat import (ExtendedInterval, atan2_interval, extended_division, reciprocal_extended, mpfi_constants,
    mpfi_has_zero, mpfi_nan_p, mpfi_inf_p, mpfi_bounded_p, mpfi_is_empty, mpfi_put, mpfi_random_point,
    mpfi_reset_error, mpfi_set_error, mpfi_is_error)
from .special_extended import (
    SeriesCertificate, bernoulli_number, bernoulli_numbers, partition_number, barnes_g_integer,
    hypergeometric_pfq, hyp0f1, hyp1f1, hyp2f1, polylog_integer, hurwitz_zeta, dirichlet_l,
    digamma_positive, polygamma, lower_incomplete_gamma, upper_incomplete_gamma, incomplete_beta,
    legendre_p, chebyshev_t, chebyshev_u, elliptic_k, elliptic_e, elliptic_f, elliptic_e_incomplete,
    jacobi_theta1, jacobi_theta2, jacobi_theta3, jacobi_theta4, dedekind_eta_q, airy_ai, airy_bi,
    bessel_j, bessel_i, exponential_integral_ei_positive, carlson_rf, carlson_rd, carlson_rj, carlson_rc,
)
from .special import (
    factorial_interval, gamma_integer, gamma_half_integer,
    erf, erf_point, erfc, zeta, ZetaResult, lambertw0_nonnegative,
    GammaResult, gamma_positive, beta_positive, bessel_j_integer,
    euler_gamma_interval, catalan_interval,
)
from .modular import (
    ComplexSeriesCertificate, jacobi_theta1_complex, jacobi_theta2_complex, jacobi_theta3_complex, jacobi_theta4_complex,
    eisenstein_e4, eisenstein_e6, modular_delta, modular_j, riemann_theta, dedekind_eta, modular_lambda,
)
from .weierstrass import weierstrass_invariants, weierstrass_p, weierstrass_p_prime, weierstrass_zeta, weierstrass_sigma
from .complex_special import (
    ComplexSpecialCertificate, hypergeometric_pfq_complex, hyp1f1_complex, hyp2f1_complex, gamma_complex, coulomb_f,
    erf_complex, bessel_j_integer_complex, bessel_i_integer_complex, airy_ai_complex, airy_bi_complex,
    gamma_complex_continued, hyp2f1_complex_connection,
)
from .zeta_complex import (ZetaComplexCertificate, riemann_zeta_complex, riemann_zeta_with_derivative, zeta_zero_count_rectangle,
    ZetaJet2Certificate, riemann_zeta_jet2, ZetaRootCertificate, certify_zeta_simple_root,
    TrivialZetaZeroCertificate, certify_trivial_zeta_zero, count_zeta_zeros_left_half_plane,
    hurwitz_zeta_complex, dirichlet_l_complex, ZetaIsolationCertificate, isolate_zeta_simple_root)
from .root_clusters import square_free_decomposition, RootDiskCertificate, certify_simple_root_disk, isolate_exact_polynomial_root_clusters
from .ball_root_clusters import (BallPolynomialClusterCertificate, certify_ball_polynomial_cluster, isolate_ball_polynomial_root_clusters, isolate_ball_polynomial_root_clusters_agglomerated)
from .nonnormal import (NonnormalInvariantPairCertificate, certify_nonnormal_invariant_pair, certify_nonnormal_eigenpair)
from .jordan import (JordanStructureCertificate, JordanChainCertificate, certify_exact_jordan_structure, certify_exact_jordan_chain, find_exact_jordan_chains)
from .eigen_clusters import (ApproxEigenResult, SimilarityEigenDisk, SimpleSpectrumCertificate, SimultaneousEigenpairCertificate, approx_eig_qr, certify_simple_spectrum_similarity, certify_simultaneous_simple_eigenpairs, certify_spectrum_auto)
from .production_roots import (WDKApproximation, KobelRootDisk, ValidatedRootSet, newton_polygon_initial_roots, approx_roots_wdk, kobel_root_inclusion, validate_root_candidates_kobel, find_roots_wdk_certified)
from .production_spectral import (HessenbergQRApproximation, HM2017Certificate, GershgorinMemberDisk, GershgorinSpectrumCluster, ClusteredSpectrumCertificate, approx_eig_hessenberg_qr, certify_simple_spectrum_hm, certify_spectrum_gershgorin_clusters, certify_spectrum_hm_auto)
from .rump_spectral import (ImplicitQRApproximation, RumpClusterCertificate, MultipleSpectrumRumpCertificate, approx_eig_implicit_qr, certify_eigencluster_rump, certify_multiple_spectrum_rump, group_approximate_eigenvalues, certify_multiple_spectrum_rump_auto)
from .adaptive_spectral import (BalanceResult, FrancisQRApproximation, CertifiedLeftRightEigenpair, AdaptiveSimpleSpectrumCertificate, balance_midpoint_power2, approx_eig_francis_qr, approx_eig_balanced_auto, certify_simple_spectrum_adaptive)
from .spectral import (EigenvalueDisk, GlobalEigenvalueEnclosure, certify_global_eigenvalue_enclosure,
    HermitianEigenpairCertificate, HermitianSubspaceCertificate, certify_hermitian_eigenpair, certify_hermitian_invariant_subspace)
from .mzeta import multiple_zeta, multiple_polylog, epstein_zeta
from .elliptic_complex import (elliptic_k_complex, elliptic_e_complex, elliptic_f_complex, elliptic_e_incomplete_complex,
    carlson_rf_complex, carlson_rd_complex, carlson_rj_complex)
from .solver_backends import SolverCapabilities, SolverBackendInfo, detect_solver_capabilities
from .solvers import (CertifiedLinearSolution, CertifiedNonlinearSolution, recommended_precision_bits,
    solve_linear_verified, solve_nonlinear_verified)
from .sparse_solvers import (RealIntervalCSR, SparseSolverDEVResult,
    solve_sparse_linear_dev, solve_tridiagonal_dev, solve_sparse_nonlinear_dev)
from .structured_solvers import (RealRectangularIntervalCSR, solve_minres_dev,
    solve_sparse_least_squares_dev, solve_banded_linear_dev)
from .factorization import (SparseSymbolicDEV, SparseFactorDEV, analyze_sparse_symmetric_dev,
    factor_sparse_symmetric_dev, solve_sparse_factor_dev, solve_sparse_factor_batch_mpi_dev)
from .distributed_sparse import solve_distributed_sparse_dev
from .newton_krylov import NewtonKrylovDEVResult, solve_newton_krylov_dev
from .multigrid import (GeometricMultigridDEV, AggregationMultigridDEV,
                            MultigridDEVResult, PoissonBarrierDEVResult)
from .hermitian_krylov import HermitianKrylovDEVResult, SparseEigenvalueDEVResult, solve_hermitian_krylov_dev, verify_sparse_hermitian_eigenvalue_dev
from .nonnormal_krylov import ArnoldiDEVResult, SparseGershgorinClusterDEV, NonnormalResidualDEVResult, solve_arnoldi_dev, sparse_gershgorin_clusters_dev, verify_sparse_nonnormal_residual_dev
from .periodic_fft import PeriodicFFTDEV, PeriodicFFTDEVResult, PeriodicFFTProofDEVResult
from .block_schur import BlockSchurDEVResult, BlockSchurProofDEVResult, solve_block_schur_dev, verify_block_schur_dev
from .taylor_ode import (PolynomialODEDEV, TaylorODEDEVResult, TaylorODECandidateDEVResult, integrate_polynomial_ode_dev, integrate_polynomial_ode_batch_dev, taylor_ode_candidates_dev)
from .sparse_gpu_proof import (GPUIntervalSpMVDEVResult, gpu_interval_csr_matvec_dev, solve_sparse_linear_gpu_dev)
from .generalized_hermitian import (GeneralizedHermitianDEVResult, GeneralizedEigenvalueDEVResult, solve_generalized_hermitian_dev, verify_sparse_generalized_eigenvalue_dev)
from .time_pde import (ExponentialActionDEVResult, LinearTimeProofDEVResult, propagate_exponential_dev, propagate_sparse_linear_interval_dev)
from .stiff_dae import (ImplicitDAEDEVResult, DissipativeDefectDEVResult, integrate_implicit_dae_dev, verify_dissipative_linear_trajectory_dev)
from .affine_wrapping import (AffineBoxDEV, AffineReconditionDEVResult, AffineLinearODEDEVResult, recondition_affine_dev, advance_affine_map_dev, propagate_affine_linear_ode_dev, propagate_affine_linear_ode_batch_dev)
from .complex_sparse_gpu import (ComplexIntervalCSR, ComplexSparseProductDEVResult, ComplexSparseLinearDEVResult, complex_interval_csr_matvec_dev, solve_complex_sparse_linear_dev)
from .distributed_proofs import (DistributedKrawczykDEVResult, solve_distributed_gram_dev, distributed_sparse_krawczyk_dev)
from .generalized_nonnormal import (GeneralizedNonnormalDEVResult, PencilResidualDEVResult, PencilExclusionDEVResult, solve_generalized_nonnormal_dev, verify_sparse_pencil_residual_dev, exclude_sparse_pencil_box_dev)
from .nonlinear_pde import (IMEXDEVResult, NonlinearDefectDEVResult, integrate_imex_dev, verify_nonlinear_trajectory_dev)
from .native_blas import (NativeBLASDEV, NativeBLASProofDEVResult, build_native_blas_dev, verify_native_gemm_dev)
from .native_lapack import (NativeLAPACKDEV, NativeLUDEV, NativeDenseSolveProofDEVResult, build_native_lapack_dev, verify_native_dense_solve_dev)
from .native_fft import (NativeFFTPlanDEV, NativeFFTProofDEVResult, build_native_fft_dev, verify_native_fft_dev)
from .distributed_native import (DistributedNativeGEMMDEVResult, DistributedNativeGEMMProofDEVResult, NativePeriodicFFTDEV, distributed_native_gemm_dev, verify_distributed_native_gemm_dev)
from .interpolation import (ApproximationDEVResult, NewtonInterpolationDEV, PiecewiseSplineDEV, ChebyshevApproximationDEV, RationalApproximationDEV)
from .quadrature import (CubatureDEVResult, integrate_box_dev, integrate_oscillatory_dev, integrate_box_mpi_dev)
from .dense_ode import (CubicHermiteSegmentDEV, RK45DEVResult, DenseSegmentProofDEV, DenseTrajectoryDEVResult, EventIsolationDEVResult, integrate_rk45_dev, verify_dense_segment_dev, verify_dense_trajectory_dev, isolate_dense_event_dev, verify_dae_algebraic_box_dev)

__all__ = ['CubicHermiteSegmentDEV', 'RK45DEVResult', 'DenseSegmentProofDEV', 'DenseTrajectoryDEVResult', 'EventIsolationDEVResult', 'integrate_rk45_dev', 'verify_dense_segment_dev', 'verify_dense_trajectory_dev', 'isolate_dense_event_dev', 'verify_dae_algebraic_box_dev', 'CubatureDEVResult', 'integrate_box_dev', 'integrate_oscillatory_dev', 'integrate_box_mpi_dev', 'ApproximationDEVResult', 'NewtonInterpolationDEV', 'PiecewiseSplineDEV', 'ChebyshevApproximationDEV', 'RationalApproximationDEV', 'DistributedNativeGEMMDEVResult', 'DistributedNativeGEMMProofDEVResult', 'NativePeriodicFFTDEV', 'distributed_native_gemm_dev', 'verify_distributed_native_gemm_dev', 'NativeFFTPlanDEV', 'NativeFFTProofDEVResult', 'build_native_fft_dev', 'verify_native_fft_dev', 'NativeLAPACKDEV', 'NativeLUDEV', 'NativeDenseSolveProofDEVResult', 'build_native_lapack_dev', 'verify_native_dense_solve_dev', 'NativeBLASDEV', 'NativeBLASProofDEVResult', 'build_native_blas_dev', 'verify_native_gemm_dev', 'IMEXDEVResult', 'NonlinearDefectDEVResult', 'integrate_imex_dev', 'verify_nonlinear_trajectory_dev', 'GeneralizedNonnormalDEVResult', 'PencilResidualDEVResult', 'PencilExclusionDEVResult', 'solve_generalized_nonnormal_dev', 'verify_sparse_pencil_residual_dev', 'exclude_sparse_pencil_box_dev', 'DistributedKrawczykDEVResult', 'solve_distributed_gram_dev', 'distributed_sparse_krawczyk_dev', 'ComplexIntervalCSR', 'ComplexSparseProductDEVResult', 'ComplexSparseLinearDEVResult', 'complex_interval_csr_matvec_dev', 'solve_complex_sparse_linear_dev', 'AffineBoxDEV', 'AffineReconditionDEVResult', 'AffineLinearODEDEVResult', 'recondition_affine_dev', 'advance_affine_map_dev', 'propagate_affine_linear_ode_dev', 'propagate_affine_linear_ode_batch_dev', 'ImplicitDAEDEVResult', 'DissipativeDefectDEVResult', 'integrate_implicit_dae_dev', 'verify_dissipative_linear_trajectory_dev', 'ExponentialActionDEVResult', 'LinearTimeProofDEVResult', 'propagate_exponential_dev', 'propagate_sparse_linear_interval_dev', 'GeneralizedHermitianDEVResult', 'GeneralizedEigenvalueDEVResult', 'solve_generalized_hermitian_dev', 'verify_sparse_generalized_eigenvalue_dev', 'GPUIntervalSpMVDEVResult', 'gpu_interval_csr_matvec_dev', 'solve_sparse_linear_gpu_dev', 'PolynomialODEDEV', 'TaylorODEDEVResult', 'TaylorODECandidateDEVResult', 'integrate_polynomial_ode_dev', 'integrate_polynomial_ode_batch_dev', 'taylor_ode_candidates_dev', 'BlockSchurDEVResult', 'BlockSchurProofDEVResult', 'solve_block_schur_dev', 'verify_block_schur_dev', 'PeriodicFFTDEV', 'PeriodicFFTDEVResult', 'PeriodicFFTProofDEVResult', 'ArnoldiDEVResult', 'SparseGershgorinClusterDEV', 'NonnormalResidualDEVResult', 'solve_arnoldi_dev', 'sparse_gershgorin_clusters_dev', 'verify_sparse_nonnormal_residual_dev', 'HermitianKrylovDEVResult', 'SparseEigenvalueDEVResult', 'solve_hermitian_krylov_dev', 'verify_sparse_hermitian_eigenvalue_dev', 'Interval', 'Ball', 'Dyadic', 'DyadicInterval', 'DyadicBall', 'compare_dyadic', 'ComplexBall', 'argument_interval', 'pi_interval', 'e_interval', 'log2_interval', 'Polynomial', 'Series', 'RootInterval', 'isolate_real_roots', 'sturm_root_count', 'square_free_part', 'Matrix', 'dft', 'idft', 'cyclic_convolution', 'fft', 'ifft', 'convolution_exact', 'convolution_ntt', 'convolution_method', 'certified_fft_convolution', 'convolution_range_exact', 'convolution_middle_exact', 'matmul_int', 'matmul_strassen_int', 'matmul_blocked_int', 'matmul_waksman_int', 'interval_matmul_block_hull_raw', 'interval_matmul_midrad_raw', 'complex_interval_matmul_midrad_raw', 'PROFILE_SCHEMA_VERSION', 'PerformanceProfile', 'calibrate_performance', 'get_active_profile', 'set_active_profile', 'clear_active_profile', 'polynomial_divmod', 'product_tree', 'multipoint_evaluate', 'lagrange_interpolate', 'taylor_shift', 'ComplexIntegralResult', 'integrate_segment', 'integrate_path', 'integrate_rectangle_boundary', 'polynomial_root_count_rectangle', 'ComplexRootBox', 'isolate_complex_roots', 'refine_polynomial_root_interval_newton', 'square_free_decomposition', 'RootDiskCertificate', 'certify_simple_root_disk', 'isolate_exact_polynomial_root_clusters', 'BallPolynomialClusterCertificate', 'certify_ball_polynomial_cluster', 'isolate_ball_polynomial_root_clusters', 'isolate_ball_polynomial_root_clusters_agglomerated', 'NonnormalInvariantPairCertificate', 'certify_nonnormal_invariant_pair', 'certify_nonnormal_eigenpair', 'JordanStructureCertificate', 'JordanChainCertificate', 'certify_exact_jordan_structure', 'certify_exact_jordan_chain', 'find_exact_jordan_chains', 'ApproxEigenResult', 'SimilarityEigenDisk', 'SimpleSpectrumCertificate', 'SimultaneousEigenpairCertificate', 'approx_eig_qr', 'certify_simple_spectrum_similarity', 'certify_simultaneous_simple_eigenpairs', 'certify_spectrum_auto', 'WDKApproximation', 'KobelRootDisk', 'ValidatedRootSet', 'newton_polygon_initial_roots', 'approx_roots_wdk', 'kobel_root_inclusion', 'validate_root_candidates_kobel', 'find_roots_wdk_certified', 'HessenbergQRApproximation', 'HM2017Certificate', 'GershgorinMemberDisk', 'GershgorinSpectrumCluster', 'ClusteredSpectrumCertificate', 'approx_eig_hessenberg_qr', 'certify_simple_spectrum_hm', 'certify_spectrum_gershgorin_clusters', 'certify_spectrum_hm_auto', 'ImplicitQRApproximation', 'RumpClusterCertificate', 'MultipleSpectrumRumpCertificate', 'approx_eig_implicit_qr', 'certify_eigencluster_rump', 'certify_multiple_spectrum_rump', 'group_approximate_eigenvalues', 'certify_multiple_spectrum_rump_auto', 'BalanceResult', 'FrancisQRApproximation', 'CertifiedLeftRightEigenpair', 'AdaptiveSimpleSpectrumCertificate', 'balance_midpoint_power2', 'approx_eig_francis_qr', 'approx_eig_balanced_auto', 'certify_simple_spectrum_adaptive', 'DualInterval', 'IntegralResult', 'NewtonResult', 'derivative_enclosure', 'integrate', 'interval_newton', 'interval_newton_ad', 'factorial_interval', 'gamma_integer', 'gamma_half_integer', 'erf', 'erf_point', 'erfc', 'zeta', 'ZetaResult', 'lambertw0_nonnegative', 'GammaResult', 'gamma_positive', 'beta_positive', 'bessel_j_integer', 'euler_gamma_interval', 'catalan_interval', 'SeriesCertificate', 'bernoulli_number', 'bernoulli_numbers', 'partition_number', 'barnes_g_integer', 'hypergeometric_pfq', 'hyp0f1', 'hyp1f1', 'hyp2f1', 'polylog_integer', 'hurwitz_zeta', 'dirichlet_l', 'digamma_positive', 'polygamma', 'lower_incomplete_gamma', 'upper_incomplete_gamma', 'incomplete_beta', 'legendre_p', 'chebyshev_t', 'chebyshev_u', 'elliptic_k', 'elliptic_e', 'elliptic_f', 'elliptic_e_incomplete', 'jacobi_theta1', 'jacobi_theta2', 'jacobi_theta3', 'jacobi_theta4', 'dedekind_eta_q', 'airy_ai', 'airy_bi', 'bessel_j', 'bessel_i', 'exponential_integral_ei_positive', 'carlson_rf', 'carlson_rd', 'carlson_rj', 'carlson_rc', 'ExtendedInterval', 'atan2_interval', 'extended_division', 'reciprocal_extended', 'mpfi_constants', 'mpfi_has_zero', 'mpfi_nan_p', 'mpfi_inf_p', 'mpfi_bounded_p', 'mpfi_is_empty', 'mpfi_put', 'mpfi_random_point', 'mpfi_reset_error', 'mpfi_set_error', 'mpfi_is_error', 'ComplexSeriesCertificate', 'jacobi_theta1_complex', 'jacobi_theta2_complex', 'jacobi_theta3_complex', 'jacobi_theta4_complex', 'eisenstein_e4', 'eisenstein_e6', 'modular_delta', 'modular_j', 'riemann_theta', 'dedekind_eta', 'modular_lambda', 'weierstrass_invariants', 'weierstrass_p', 'weierstrass_p_prime', 'weierstrass_zeta', 'weierstrass_sigma', 'ComplexSpecialCertificate', 'hypergeometric_pfq_complex', 'hyp1f1_complex', 'hyp2f1_complex', 'gamma_complex', 'coulomb_f', 'erf_complex', 'bessel_j_integer_complex', 'bessel_i_integer_complex', 'airy_ai_complex', 'airy_bi_complex', 'gamma_complex_continued', 'hyp2f1_complex_connection', 'ZetaComplexCertificate', 'riemann_zeta_complex', 'riemann_zeta_with_derivative', 'zeta_zero_count_rectangle', 'ZetaJet2Certificate', 'riemann_zeta_jet2', 'ZetaRootCertificate', 'certify_zeta_simple_root', 'TrivialZetaZeroCertificate', 'certify_trivial_zeta_zero', 'count_zeta_zeros_left_half_plane', 'hurwitz_zeta_complex', 'dirichlet_l_complex', 'ZetaIsolationCertificate', 'isolate_zeta_simple_root', 'EigenvalueDisk', 'GlobalEigenvalueEnclosure', 'certify_global_eigenvalue_enclosure', 'HermitianEigenpairCertificate', 'HermitianSubspaceCertificate', 'certify_hermitian_eigenpair', 'certify_hermitian_invariant_subspace', 'multiple_zeta', 'multiple_polylog', 'epstein_zeta', 'elliptic_k_complex', 'elliptic_e_complex', 'elliptic_f_complex', 'elliptic_e_incomplete_complex', 'carlson_rf_complex', 'carlson_rd_complex', 'carlson_rj_complex', 'SolverCapabilities', 'SolverBackendInfo', 'detect_solver_capabilities', 'CertifiedLinearSolution', 'CertifiedNonlinearSolution', 'recommended_precision_bits', 'solve_linear_verified', 'solve_nonlinear_verified', 'RealIntervalCSR', 'SparseSolverDEVResult', 'solve_sparse_linear_dev', 'solve_tridiagonal_dev', 'solve_sparse_nonlinear_dev', 'RealRectangularIntervalCSR', 'solve_minres_dev', 'solve_sparse_least_squares_dev', 'solve_banded_linear_dev', 'SparseSymbolicDEV', 'SparseFactorDEV', 'analyze_sparse_symmetric_dev', 'factor_sparse_symmetric_dev', 'solve_sparse_factor_dev', 'solve_sparse_factor_batch_mpi_dev', 'solve_distributed_sparse_dev', 'NewtonKrylovDEVResult', 'solve_newton_krylov_dev', 'GeometricMultigridDEV', 'AggregationMultigridDEV', 'MultigridDEVResult', 'PoissonBarrierDEVResult']
__version__ = '1.0.0'
