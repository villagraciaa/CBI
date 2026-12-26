"""Deferred runtime fixtures; no tests executed during development."""
import os
from fractions import Fraction as Q
import numpy as np
import pytest
from certified_intervals import partition_tail_dev, sample_hmc_replica_dev, sample_ising_wolff_dev, Interval


def test_partition_tail_geometric():
    # E_n=n and analytic Z=1/(1-exp(-1)), higher precision reference.
    z=partition_tail_dev(range(16),1,first_omitted_lower=16,energy_gap=1,bits=128)
    exact=-(1-(-Interval.point(1,192)).exp()).log()
    assert z.log_partition.lower<=exact.lower<=exact.upper<=z.log_partition.upper
    assert z.omitted_probability.upper>=(-Interval.point(16,192)).exp().lower
    assert not z.verification_certified
    with pytest.raises(ArithmeticError):
        partition_tail_dev([0],1,first_omitted_lower=1,energy_gap=Q(1,100),degeneracy_degree=4)


def _hmc(backend='cpu',comm=None):
    xp=np if backend=='cpu' else pytest.importorskip('cupy')
    return sample_hmc_replica_dev(lambda x:xp.sum(x*x,axis=1)/2,lambda x:x,
        xp.zeros((8,3,2)),[0.5,1,2],step=0.15,leapfrog_steps=8,sweeps=1200,burnin=200,thin=2,seed=77,backend=backend,comm=comm)


def test_hmc_candidate():
    r=_hmc();assert r.samples_per_beta==4000
    assert np.all((r.hmc_acceptance>=0)&(r.hmc_acceptance<=1))
    assert np.all((r.swap_acceptance>=0)&(r.swap_acceptance<=1))
    # Broad statistical smoke tolerance, not an interval or confidence claim.
    assert np.allclose(r.mean_potential,[2,1,.5],rtol=.25)
    assert not r.verification_certified


def test_wolff_candidate():
    r=sample_ising_wolff_dev(np.ones((4,4,4),dtype=np.int8),1,.2,steps=50,burnin=10,seed=3)
    assert r.samples==160 and -2<=r.mean_energy_per_spin<=2 and 1<=r.mean_cluster_size<=16
    assert set(np.unique(r.final_spins))<={-1,1}
    with pytest.raises(ValueError):sample_ising_wolff_dev(np.ones((1,4,4)),1,1,max_workspace_bytes=1)


@pytest.mark.skipif(os.getenv('CBI_TEST_CUDA')!='1',reason='explicit GPU authorization')
def test_gpu_candidate():
    r=_hmc('gpu');assert r.samples_per_beta==4000
    assert np.allclose(r.mean_potential,[2,1,.5],rtol=.25)


@pytest.mark.skipif(os.getenv('CBI_TEST_MPI')!='1',reason='explicit MPI authorization')
def test_mpi_parity():
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;r=_hmc('gpu' if os.getenv('CBI_TEST_CUDA')=='1' else 'cpu',comm)
    assert r.samples_per_beta==4000*comm.size
    assert np.allclose(r.mean_potential,[2,1,.5],rtol=.25)
    w=sample_ising_wolff_dev(np.ones((2,4,4)),1,1,steps=20,burnin=5,comm=comm)
    assert w.samples==30*comm.size
