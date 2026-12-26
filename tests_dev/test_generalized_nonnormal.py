"""Deferred Stage57 fixtures. No tests executed during source development."""
import os
from fractions import Fraction
import pytest
from certified_intervals import (Interval, ComplexBall, ComplexIntervalCSR,
    verify_sparse_pencil_residual_dev, exclude_sparse_pencil_box_dev,
    solve_generalized_nonnormal_dev)


def test_exact_pencil_bound_and_exclusion():
    b=128
    H=ComplexIntervalCSR((0,2,3),(0,1,1),(2+2j,4,6-3j),b)
    S=ComplexIntervalCSR((0,1,2),(0,1),(2,3),b)
    r=verify_sparse_pencil_residual_dev(H,S,[1,0],1+1j)
    assert r.singular_value_upper==0 and not r.verification_certified
    r=verify_sparse_pencil_residual_dev(H,S,[1,0],0)
    assert r.singular_value_upper**2>=8
    z=ComplexBall(Interval.bounds(-4,-3,b),Interval.bounds(-1,1,b))
    e=exclude_sparse_pencil_box_dev(H,S,z)
    assert e.exclusion_condition_met and not e.excluded
    assert not exclude_sparse_pencil_box_dev(H,S,1+1j).exclusion_condition_met
    with pytest.raises(ValueError):verify_sparse_pencil_residual_dev(H,S,[0,0],0)


def test_uncertain_pencil_residual():
    b=128
    H=ComplexIntervalCSR((0,1),(0,),(ComplexBall(Interval.bounds(1,2,b),Interval.bounds(-1,1,b)),),b)
    S=ComplexIntervalCSR((0,1),(0,),(1,),b)
    r=verify_sparse_pencil_residual_dev(H,S,[1],Fraction(3,2))
    assert r.singular_value_upper**2>=Fraction(5,4)
    assert not r.eigenvalue_distance_certified


@pytest.mark.parametrize('backend',['cpu','gpu'])
def test_candidate_full_basis(backend):
    import numpy as np
    if backend=='gpu':
        if os.environ.get('CBI_TEST_CUDA')!='1':pytest.skip('CUDA opt-in')
        xp=pytest.importorskip('cupy')
    else:xp=np
    h=xp.asarray([[2+2j,4],[0,6-3j]],dtype=xp.complex128);s=xp.diag(xp.asarray([2.,3.]))
    r=solve_generalized_nonnormal_dev(lambda x:h@x,lambda x:s@x,lambda x:xp.linalg.solve(s,x),
        lambda x:h.conj().T@x,lambda x:s.conj().T@x,lambda x:xp.linalg.solve(s.conj().T,x),
        xp.eye(2),xp.eye(2),k=2,max_basis=3,backend=backend)
    assert r.converged and not r.verification_certified
    assert np.allclose(sorted(r.values,key=lambda x:x.real),[1+1j,2-1j])
    assert r.biorthogonality_defect<1e-10


def test_mpi_pencil():
    if os.environ.get('CBI_TEST_MPI')!='1':pytest.skip('MPI opt-in')
    import numpy as np
    MPI=pytest.importorskip('mpi4py.MPI');c=MPI.COMM_WORLD
    rank=c.Get_rank();n=c.Get_size();x=np.eye(n,dtype=complex)[rank:rank+1];d=complex(rank+1,rank/4)
    r=solve_generalized_nonnormal_dev(lambda v:d*v,lambda v:v,lambda v:v,
      lambda v:d.conjugate()*v,lambda v:v,lambda v:v,x,x,k=n,max_basis=n+1,comm=c)
    assert r.converged and r.biorthogonality_defect<1e-10
