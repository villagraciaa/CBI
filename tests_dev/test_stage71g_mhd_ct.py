"""Deferred Stage71G fixtures; execute only in the authorized test campaign."""
import numpy as np
import pytest
from certified_intervals import PeriodicMHDCTDEV, verify_mhd_ct_invariants_dev


def uniform(shape):
    U=np.zeros(shape+(5,),dtype=np.float64);B=np.zeros(shape+(3,),dtype=np.float64)
    U[...,0]=1;U[...,4]=2;B[...,0]=.25
    return U,B


def nonuniform(shape):
    U,B=uniform(shape)
    x=np.arange(shape[0])*2*np.pi/shape[0]
    U[...,0]+= .05*np.sin(x)[:,None,None]
    U[...,2]=.05*np.cos(x)[:,None,None]
    B[...,1]=.02*np.sin(x)[:,None,None]
    return U,B


@pytest.mark.parametrize('order',[1,2])
def test_uniform(order):
    U,B=uniform((8,4,4));p=PeriodicMHDCTDEV((1,1,1),order=order)
    r=p.step(U,B,dt_max=.01)
    assert np.allclose(r.conserved,U,rtol=0,atol=1e-14)
    assert np.allclose(r.magnetic,B,rtol=0,atol=1e-14)
    v=verify_mhd_ct_invariants_dev(U,B,r.conserved,r.magnetic,(1,1,1))
    assert v.divergence_drift_upper==0 and not v.verification_certified


def test_nonuniform_dissipative():
    U,B=nonuniform((8,4,4));p=PeriodicMHDCTDEV((1,1,1),viscosity=.01,resistivity=.02)
    r=p.step(U,B,dt_max=.02)
    v=verify_mhd_ct_invariants_dev(U,B,r.conserved,r.magnetic,(1,1,1))
    assert r.minimum_pressure>0 and r.minimum_density>0
    assert float(v.divergence_drift_upper)<1e-12
    assert max(map(abs,v.conserved_integral_drift))<1e-10
    assert max(map(abs,v.magnetic_integral_drift))<1e-10


def test_gpu_parity():
    cp=pytest.importorskip('cupy')
    if cp.cuda.runtime.getDeviceCount()<1:pytest.skip('no CUDA device')
    U,B=nonuniform((8,4,4));params=dict(viscosity=.01,resistivity=.02)
    a=PeriodicMHDCTDEV((1,1,1),**params).step(U,B,dt_max=.02)
    b=PeriodicMHDCTDEV((1,1,1),backend='gpu',**params).step(cp.asarray(U),cp.asarray(B),dt_max=.02)
    assert np.allclose(a.conserved,cp.asnumpy(b.conserved),rtol=0,atol=1e-12)
    assert np.allclose(a.magnetic,cp.asnumpy(b.magnetic),rtol=0,atol=1e-12)


def test_mpi_parity():
    MPI=pytest.importorskip('mpi4py.MPI');comm=MPI.COMM_WORLD;n=comm.Get_size();r=comm.Get_rank()
    if n<2:pytest.skip('requires mpiexec -n 2 or more')
    U,B=nonuniform((4*n,4,4));s=slice(4*r,4*(r+1));params=dict(viscosity=.01,resistivity=.02)
    a=PeriodicMHDCTDEV((1,1,1),**params).step(U,B,dt_max=.02)
    b=PeriodicMHDCTDEV((1,1,1),comm=comm,**params).step(U[s],B[s],dt_max=.02)
    assert a.dt==b.dt
    assert np.allclose(a.conserved[s],b.conserved,rtol=0,atol=1e-12)
    assert np.allclose(a.magnetic[s],b.magnetic,rtol=0,atol=1e-12)
    v=verify_mhd_ct_invariants_dev(U[s],B[s],b.conserved,b.magnetic,(1,1,1),comm=comm)
    assert float(v.divergence_drift_upper)<1e-12


def test_memory_and_invalid_states():
    U,B=uniform((4,4,4))
    with pytest.raises(ValueError):PeriodicMHDCTDEV((1,1,1),max_workspace_bytes=1).step(U,B,dt_max=.1)
    U[...,0]=-1
    with pytest.raises(ValueError):PeriodicMHDCTDEV((1,1,1)).step(U,B,dt_max=.1)
