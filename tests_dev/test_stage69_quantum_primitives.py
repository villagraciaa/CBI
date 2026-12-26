"""Deferred fixtures. No runtime execution until authorized."""
from fractions import Fraction as Q
import os
from certified_intervals import (Interval, Matrix, ComplexBall, solve_fermi_occupations_dev,
    density_matrix_dev, grid_density_dev, interval_density_matrix_dev, interval_grid_density_dev,
    verify_electron_count_dev, gaussian_s_integrals_dev, NativeBLASDEV, build_native_blas_dev)


def main():
    import numpy as np
    for e in ([0,0],[-1,1],[Interval.bounds(-2,-1),Interval.bounds(1,2)]):
        f=solve_fermi_occupations_dev(e,1,Q(1,10))
        assert f.chemical_potential.contains(0) and f.electron_count.contains(1)
        assert all(0<=x.lower<=x.upper<=1 for x in f.occupations)
        assert not f.verification_certified
    f=solve_fermi_occupations_dev([-1,1],1,Q(1,10))
    assert f.width_met and f.chemical_potential.width<=Q('1e-20')
    extreme=solve_fermi_occupations_dev([-1000000,1000000],1,1)
    assert extreme.chemical_potential.contains(0) and extreme.electron_count.contains(1)
    for bad in [0,2,3]:
        try:solve_fermi_occupations_dev([0,1],bad,1)
        except ValueError:pass
        else:raise AssertionError('invalid target accepted')
    C=np.array([[1,1j],[1j,1]],dtype=np.complex128);w=np.array([2.,.5])
    ref=(C*w)@C.conj().T
    assert np.allclose(density_matrix_dev(C,w,band_tile=1),ref)
    assert np.allclose(grid_density_dev(C,w,band_tile=1),ref.diagonal().real)
    M=Matrix([[ComplexBall.point(z.real,z.imag) for z in row] for row in C.tolist()]); S=Matrix.identity(2,complex_=True)
    P=interval_density_matrix_dev(M,[2,Q(1,2)])
    for i in range(2):
        for j in range(2):assert P[i,j].contains(complex(ref[i,j]))
    assert all(v.contains(Q(5,2)) for v in interval_grid_density_dev(M,[2,Q(1,2)]))
    proof=verify_electron_count_dev(M,S,[2,Q(1,2)])
    assert proof.electron_count.contains(5) and proof.imaginary_trace.contains(0) and proof.max_metric_component_error==1
    ov,ke=gaussian_s_integrals_dev(1,1,[0,0,0],[0,0,0])
    assert ov.contains(1) and ke.contains(Q(3,2))
    ov,ke=gaussian_s_integrals_dev(1,1,[0,0,0],[1000000,0,0]);assert ov.lower>=0 and ov.upper<=Q(1,2**128)
    if os.environ.get('CBI_TEST_NATIVE')=='1':
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            lib=build_native_blas_dev(Path(d)/'libcbi.so');blas=NativeBLASDEV(library=lib)
            assert np.allclose(density_matrix_dev(C,w,blas=blas,band_tile=1),ref)
    if os.environ.get('CBI_TEST_CUDA')=='1':
        import cupy as cp
        blas=NativeBLASDEV(backend='gpu')
        assert np.allclose(cp.asnumpy(density_matrix_dev(C,w,backend='gpu',blas=blas,band_tile=1)),ref)
        assert np.allclose(cp.asnumpy(grid_density_dev(C,w,backend='gpu')),ref.diagonal().real)

if __name__=='__main__':main()
