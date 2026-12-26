"""Deferred numerical fixtures. No runtime execution at development gate."""
from fractions import Fraction as Q
import pytest
from certified_intervals import (Interval,finite_ensemble_dev,statistical_occupation_dev,
    ising_ring_ensemble_dev,sample_ising_ring_dev)


def test_degenerate_and_shift():
    r=finite_ensemble_dev([1000000,1000000],1,degeneracies=[1,3])
    assert r.mean_energy.contains(1000000)
    assert r.effective_energy_variance.contains(0)
    assert r.probabilities[0].contains(Q(1,4))
    assert r.probabilities[1].contains(Q(3,4))
    assert not r.verification_certified
    big=finite_ensemble_dev([0,0],1,degeneracies=[2**1000,2**1000])
    assert big.probabilities[0].contains(Q(1,2))
    assert big.probabilities[0].width==0


def test_two_level_and_grand():
    a=finite_ensemble_dev([0,1],1)
    x=Interval.point(1).exp();p=1/(1+x)
    assert a.mean_energy.lower<=p.upper and a.mean_energy.upper>=p.lower
    b=finite_ensemble_dev([0,2],1,particle_numbers=[0,1],chemical_potential=2)
    assert b.mean_particles.contains(Q(1,2)) and b.mean_energy.contains(1)
    assert b.effective_heat_response.contains(0)


def test_occupation_domains():
    assert statistical_occupation_dev(0,0,1).contains(Q(1,2))
    assert statistical_occupation_dev(0,0,1,statistics='maxwell').contains(1)
    assert statistical_occupation_dev(100000,0,1,statistics='bose').lower>=0
    with pytest.raises(ValueError):statistical_occupation_dev(0,0,1,statistics='bose')
    with pytest.raises(ValueError):finite_ensemble_dev([0],0)


def test_ising_exact_and_sampling():
    r=ising_ring_ensemble_dev(4,0,1)
    assert r.mean_energy.contains(0) and r.effective_heat_response.contains(0)
    assert r.log_partition.lower<=Interval.point(16).log().upper
    assert sum(p.lower for p in r.probabilities)<=1<=sum(p.upper for p in r.probabilities)
    a=sample_ising_ring_dev(4,0,1,chains=2,sweeps=4,burnin=1,seed=7)
    assert a.samples==6 and a.acceptance_fraction==1 and a.mean_energy_per_spin==0
    assert not a.verification_certified
