"""Deferred Stage49 runtime gate. Not run during development."""
from fractions import Fraction
import pytest
from certified_intervals import (Interval,PolynomialODEDEV,integrate_polynomial_ode_dev,
    integrate_polynomial_ode_batch_dev,taylor_ode_candidates_dev)


def test_constant_backward_and_forward():
    s=PolynomialODEDEV((((2,()),),),bits=128)
    for end in (1,-1):
        r=integrate_polynomial_ode_dev(s,[Interval.bounds(1,2)],0,end)
        assert r.time==end and not r.verification_certified
        assert r.enclosure[0].contains(1+2*end) and r.enclosure[0].contains(2+2*end)


def test_quadratic_exact():
    s=PolynomialODEDEV((((1,(0,0)),),))
    r=integrate_polynomial_ode_dev(s,[1],0,Fraction(1,4))
    assert r.time==Fraction(1,4) and r.enclosure[0].contains(Fraction(4,3))


def test_step_limit_and_budget():
    s=PolynomialODEDEV((((1,(0,0)),),))
    r=integrate_polynomial_ode_dev(s,[1],0,1,initial_step=1,min_step=1,max_step=1,tube_iterations=1)
    assert r.time==0 and r.status=='DEV_ODE_STEP_LIMIT'
    with pytest.raises(MemoryError):integrate_polynomial_ode_dev(s,[1],0,1,max_jet_entries=1)


def test_batch_cpu():
    np=pytest.importorskip('numpy');s=PolynomialODEDEV((((2,()),),))
    r=taylor_ode_candidates_dev(s,[[1],[3]],0,1,steps=4)
    np.testing.assert_allclose(r.values,[[3],[5]])
    assert not r.verification_certified
    assert len(list(integrate_polynomial_ode_batch_dev(s,[[1],[3]],0,1)))==2


def test_mpi_rank_local():
    MPI=pytest.importorskip('mpi4py.MPI');comm=MPI.COMM_WORLD
    s=PolynomialODEDEV((((2,()),),));rank=comm.Get_rank()
    r=list(integrate_polynomial_ode_batch_dev(s,[[rank]],0,1,comm=comm))[0]
    assert r[0]==rank and r[2].enclosure[0].contains(rank+2)


def test_gpu_candidate():
    cp=pytest.importorskip('cupy')
    if not cp.cuda.runtime.getDeviceCount():pytest.skip('no CUDA device')
    s=PolynomialODEDEV((((2,()),),))
    r=taylor_ode_candidates_dev(s,[[1],[3]],0,1,steps=4,backend='gpu')
    cp.testing.assert_allclose(r.values,cp.asarray([[3],[5]]))
