"""Deferred numerical fixtures, not executed during source development."""
import numpy as np
import pytest
from fractions import Fraction as Q
from certified_intervals import (Matrix, CrankNicolsonDEV, SplitOperatorQuantumDEV,
    verify_quantum_cn_step_dev, quantum_expectation_dev, pauli_matrices_dev,
    reduced_density_pure_dev, interval_reduced_density_pure_dev)


def test_cn_two_level_and_exact_bound():
    H=np.array([[0,1],[1,0]],dtype=complex);x=np.array([1,0],dtype=complex)
    h=0.125;plan=CrankNicolsonDEV(H,step=h);y=plan.step(x)
    assert np.linalg.norm(y)==pytest.approx(1)
    proof=verify_quantum_cn_step_dev(Matrix(H.tolist(),complex_=True),x,y,step=Q(1,8))
    assert not proof.verification_certified
    exact=np.array([np.cos(h),-1j*np.sin(h)])
    assert np.linalg.norm(exact-y)<=float(proof.total_error_upper)+1e-14
    assert proof.residual_norm_upper<Q(1,10**12)
    assert proof.time_error_upper>=0
    assert all(z.contains(complex(v)) for z,v in zip(proof.enclosure,exact))


def test_split_plane_wave_and_reverse():
    n=32;dx=0.25;h=0.01;x=np.exp(2j*np.pi*np.arange(n)/n)/np.sqrt(n)
    p=SplitOperatorQuantumDEV(np.zeros(n),dx=dx,step=h)
    y=p.step(x);k=2*np.pi/(n*dx)
    assert np.allclose(y,x*np.exp(-1j*h*k*k/2),atol=1e-13)
    assert np.allclose(SplitOperatorQuantumDEV(np.zeros(n),dx=dx,step=-h).step(y),x,atol=1e-13)


def test_spin_and_bipartite_gram():
    sx,sy,sz=pauli_matrices_dev()
    assert quantum_expectation_dev(sz,[1,0]).expectation.contains(1)
    assert quantum_expectation_dev(sy,[1,1j]).expectation.contains(1)
    C=np.eye(2)/np.sqrt(2)
    assert np.allclose(reduced_density_pure_dev(C),np.eye(2)/2)
    box=interval_reduced_density_pure_dev(Matrix([[Q(1,2),0],[0,Q(1,2)]]))
    assert box[0,0].contains(Q(1,4)) and box[0,1].contains(0)


def test_reject_invalid_hamiltonian_and_zero_state():
    with pytest.raises(ValueError): CrankNicolsonDEV([[0,1],[0,0]],step=.1)
    with pytest.raises(ValueError): verify_quantum_cn_step_dev(Matrix([[0,1],[0,0]]),[1,0],[1,0],step=1)
    with pytest.raises(ArithmeticError): quantum_expectation_dev(Matrix([[1]]),[0])
    with pytest.raises(MemoryError): SplitOperatorQuantumDEV([0,0],dx=1,step=1,max_points=1)
