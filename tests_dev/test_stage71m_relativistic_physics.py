"""Deferred fixtures; not executed during source development."""
import os
from fractions import Fraction as Q
import numpy as np
import pytest
from certified_intervals import (srmhd_conserved_dev,srmhd_recover_dev,verify_srmhd_recovery_dev,
    kerr_schild_metric_dev,polarized_transfer_dev,verify_polarized_segment_dev,grrt_flux_dev)


def test_recovery_exact_rest():
    c=srmhd_conserved_dev(1,1,[0,0,0],[2,0,0],gamma=2)
    assert c.density==1 and c.tau==3 and np.all(c.momentum==0)
    r=srmhd_recover_dev(c.density,c.momentum,c.tau,[2,0,0],2,5,gamma=2)
    assert np.allclose(r.pressure,1) and np.allclose(r.velocity,0)
    p=verify_srmhd_recovery_dev(1,[0,0,0],3,[2,0,0],2,5,gamma=2)
    assert p.z.lower<=3<=p.z.upper and p.pressure.lower<=1<=p.pressure.upper
    assert p.strict_sign_change and not p.verification_certified
    with pytest.raises(ValueError):verify_srmhd_recovery_dev(1,[0,0,0],3,[2,0,0],4,5,gamma=2)


def test_metric_and_transfer():
    k=kerr_schild_metric_dev([4,0,0],mass=1,spin=0)
    assert np.allclose(k.null_covector,[1,1,0,0]) and k.H==.25
    eta=np.diag([-1,1,1,1]);l=k.null_covector;g=eta+2*k.H*np.outer(l,l);lu=eta@l
    assert np.allclose(g@(eta-2*k.H*np.outer(lu,lu)),np.eye(4))
    with pytest.raises(ValueError):kerr_schild_metric_dev([1,0,0])
    v=polarized_transfer_dev([2,1,0,0],[([0,0,0,0],0,np.pi/2,1)])
    assert np.allclose(v,[2,0,1,0],atol=1e-12)
    p=verify_polarized_segment_dev([1,0,0,0],[2,1,0,0],0,0,2)
    assert all(x.lower<=y<=x.upper for x,y in zip(p,[5,2,0,0]))
    p=verify_polarized_segment_dev([2,1,0,0],[0,0,0,0],0,1,1)
    assert p[1].lower>0 and p[2].lower>0
    assert np.allclose(grrt_flux_dev([[1,0,0,0],[2,0,0,0]],[1,2],observer_frequency=2),[40,0,0,0])


def _parallel(backend,comm=None):
    xp=np if backend=='cpu' else pytest.importorskip('cupy')
    v=xp.tile(xp.asarray([.3,.1,.2]),(8,1));b=xp.tile(xp.asarray([.1,.2,.3]),(8,1))
    c=srmhd_conserved_dev(1,1,v,b,backend=backend,comm=comm)
    r=srmhd_recover_dev(c.density,c.momentum,c.tau,b,2,10,backend=backend,comm=comm)
    assert bool(xp.allclose(r.velocity,v)) and bool(xp.allclose(r.pressure,1))
    s=polarized_transfer_dev(xp.tile(xp.asarray([2,1,0,0]),(8,1)),[([0,0,0,0],0,np.pi/2,1)],backend=backend,comm=comm)
    f=grrt_flux_dev(s,1,backend=backend,comm=comm)
    assert np.allclose(f,np.array([16,0,8,0])*(comm.Get_size() if comm else 1),atol=1e-11)


def test_cpu_batch():_parallel('cpu')

@pytest.mark.skipif(os.getenv('CBI_TEST_CUDA')!='1',reason='explicit GPU authorization')
def test_gpu_candidate():_parallel('gpu')

@pytest.mark.skipif(os.getenv('CBI_TEST_MPI')!='1',reason='explicit MPI authorization')
def test_mpi_parity():
    from mpi4py import MPI
    _parallel('gpu' if os.getenv('CBI_TEST_CUDA')=='1' else 'cpu',MPI.COMM_WORLD)
