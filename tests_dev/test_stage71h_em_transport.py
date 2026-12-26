"""Deferred numerical fixtures; do not execute before certification campaign."""
import os
from fractions import Fraction
import numpy as np
import pytest
from certified_intervals import (TransverseMaxwellDEV, matched_absorber_1d_dev,
 rectangular_waveguide_cutoff_dev, verify_transverse_em_step_dev,
 electrostatic_pic_1d_dev, verify_pic_continuity_dev)


def test_pec_ade_replay():
    e=np.array([0.,1.,0.,-1.]);h=np.zeros(4);p=h.copy();j=h.copy()
    opts=dict(dx=1,dt=Fraction(1,8),epsilon=2,mu=1,omega0=1,plasma_strength=1,damping=1,sigma_e=1,sigma_m=1,boundary='pec')
    solver=TransverseMaxwellDEV(4,**opts);r=solver.step(e,h,polarization=p,polarization_current=j)
    assert r.electric[0]==0 and max(verify_transverse_em_step_dev(e,h,p,j,r,**opts))<Fraction(1,10**12)
    se,sm=matched_absorber_1d_dev(16,4,rate=2,epsilon=2,mu=1)
    assert se[0]==4 and sm[8]==0
    f=rectangular_waveguide_cutoff_dev(2,1,1,0)
    from certified_intervals import pi_interval
    assert f.intersect(pi_interval()/2) is not None
    with pytest.raises(ValueError):rectangular_waveguide_cutoff_dev(2,1,1,0,mode='TM')


def test_pic_continuity():
    e=np.zeros(8);x=np.array([.125,7.875]);v=np.array([-.5,.5]);q=np.ones(2)
    r=electrostatic_pic_1d_dev(x,v,e,q,1,dx=1,dt=.5,background=-.25)
    cont,g0,g1,drift,charge=verify_pic_continuity_dev(e,r,dx=1,dt=.5)
    assert max(cont,drift,charge)<Fraction(1,10**12)
    assert g0>0 and g1>0 # inconsistent initial Gauss is not silently cleaned
    with pytest.raises(ValueError):electrostatic_pic_1d_dev(x,v,e,q,1,dx=1,dt=4)


def test_gpu_parity():
    if os.environ.get('CBI_TEST_CUDA')!='1':pytest.skip('GPU deferred')
    import cupy as cp
    e=np.arange(8,dtype=float);h=np.zeros(8)
    a=TransverseMaxwellDEV(8,dx=1,dt=.125).step(e,h)
    b=TransverseMaxwellDEV(8,dx=1,dt=.125,backend='gpu').step(e,h)
    np.testing.assert_allclose(a.electric,cp.asnumpy(b.electric),atol=1e-12,rtol=1e-12)


def test_mpi_parity():
    if os.environ.get('CBI_TEST_MPI')!='1':pytest.skip('MPI deferred')
    from mpi4py import MPI
    c=MPI.COMM_WORLD;rank=c.Get_rank();size=c.Get_size()
    e=np.arange(4*size,dtype=float);h=np.zeros_like(e);sl=slice(4*rank,4*(rank+1))
    for boundary in ('periodic','pec'):
        opts=dict(dx=1,dt=.125,boundary=boundary)
        a=TransverseMaxwellDEV(len(e),**opts).step(e,h)
        b=TransverseMaxwellDEV(4,comm=c,**opts).step(e[sl],h[sl])
        np.testing.assert_allclose(a.electric[sl],b.electric,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(a.magnetic_h[sl],b.magnetic_h,rtol=1e-12,atol=1e-12)
    x=np.arange(size,dtype=float)+.125;v=np.full(size,.2);q=np.ones(size);E=np.zeros(max(2,size))
    opts=dict(dx=1,dt=.125,background=-size/len(E))
    a=electrostatic_pic_1d_dev(x,v,E,q,1,**opts)
    b=electrostatic_pic_1d_dev(x[rank:rank+1],v[rank:rank+1],E,q[rank:rank+1],1,comm=c,**opts)
    np.testing.assert_allclose(a.electric,b.electric,atol=1e-12,rtol=1e-12)
