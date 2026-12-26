"""Deferred Stage71J fixtures. Do not execute until certification is authorized."""
import os
from fractions import Fraction as Q
import numpy as np
import pytest
from certified_intervals import (Interval, RegularSolutionDEV, verify_reaction_system_dev,
    TabulatedEOSDEV, PeriodicHeatDEV, verify_periodic_heat_step_dev)


def test_regular_solution():
    m=RegularSolutionDEV([0,0],[[0,2],[2,0]])
    mu=m.chemical_potentials([1,1],1,1)
    expected=Interval.point(Q(1,2),128).log()+Q(1,2)
    assert all(x.lo<=expected.hi and x.hi>=expected.lo for x in mu)
    ideal=RegularSolutionDEV([0,0,0],[[0]*3 for _ in range(3)])
    X=[Interval.bounds(Q(-1,64),Q(1,64),128)]*2
    k=verify_reaction_system_dev(ideal,[1,1,1],[[-1,1,0],[-1,0,1]],1,1,X,[[Q(5,8),Q(-5,16)],[Q(-5,16),Q(5,8)]])
    assert k.strict_inclusion and k.contraction_below_one and all(a.contains(0) for a in k.image)
    assert not k.verification_certified


def test_table():
    t=TabulatedEOSDEV([1,2],[1,3],[[3,5],[5,7]])
    assert t.evaluate(Q(3,2),2).contains(5)
    assert t.evaluate(2,3).contains(7)
    a=t.evaluate(Interval.bounds(1,2,128),Interval.bounds(1,3,128));assert a.lower==3 and a.upper==7
    with pytest.raises(ValueError):t.evaluate(3,1)
    a=TabulatedEOSDEV([1,2],[1,2],[[1,1],[4,4]]).evaluate(Q(3,2),1,derivative_bounds=(2,0));assert a.contains(Q(9,4))


def test_heat_constant_and_variable():
    sh=(8,6);kw=dict(spacing=(.5,1.),conductivity=(2.,1.),step=.125)
    x=np.cos(2*np.pi*np.arange(8)/8)[:,None]*np.ones(sh)
    h=PeriodicHeatDEV(sh,capacity=2.,**kw);r=h.step(x)
    ref=x/(1+4*.125*2/(2*.5**2)*np.sin(np.pi/8)**2)
    assert r.converged and np.max(abs(r.candidate-ref))<1e-11
    C=1+np.arange(48).reshape(sh)/48;h=PeriodicHeatDEV(sh,capacity=C,**kw);r=h.step(x,rtol=1e-12)
    p=verify_periodic_heat_step_dev(x,r.candidate,C,sh,**kw)
    assert r.converged and p.error_inf<Q(1,10**10) and p.energy_balance_defect<Q(1,10**9)
    assert not p.verification_certified
    z=np.ones(sh);p=verify_periodic_heat_step_dev(z,2*z,2,sh,source=16*z,**kw)
    assert p.error_inf==p.energy_balance_defect==0
    with pytest.raises(ValueError):PeriodicHeatDEV(sh,capacity=2,**kw,max_workspace_bytes=1)


@pytest.mark.skipif(os.environ.get('CBI_TEST_CUDA')!='1',reason='deferred GPU')
def test_gpu_parity():
    sh=(8,6);kw=dict(spacing=(1,1),conductivity=(1,2),step=.25,capacity=1+np.arange(48).reshape(sh)/48)
    x=np.arange(48,dtype=float).reshape(sh)
    a=PeriodicHeatDEV(sh,**kw).step(x);b=PeriodicHeatDEV(sh,**kw,backend='gpu').step(x)
    assert a.converged and b.converged and np.max(abs(a.candidate-b.candidate))<1e-8


@pytest.mark.skipif(os.environ.get('CBI_TEST_MPI')!='1',reason='deferred MPI')
def test_mpi_parity():
    from mpi4py import MPI
    c=MPI.COMM_WORLD
    if c.size!=2:pytest.skip('two rank fixture')
    sh=(8,6);sl=slice(4*c.rank,4*(c.rank+1));C=1+np.arange(48).reshape(sh)/48;x=np.arange(48,dtype=float).reshape(sh)
    kw=dict(spacing=(1,1),conductivity=(1,2),step=.25)
    a=PeriodicHeatDEV(sh,capacity=C,**kw).step(x)
    backend='gpu' if os.environ.get('CBI_TEST_CUDA')=='1' else 'cpu'
    b=PeriodicHeatDEV(sh,capacity=C[sl],comm=c,backend=backend,**kw).step(x[sl])
    assert a.converged and b.converged and np.max(abs(a.candidate[sl]-b.candidate))<1e-8
    p=verify_periodic_heat_step_dev(x[sl],b.candidate,C[sl],sh,comm=c,**kw)
    assert p.error_inf<Q(1,10**7)
