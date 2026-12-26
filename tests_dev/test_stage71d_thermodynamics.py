"""Deferred runtime fixtures; not executed during development."""
from fractions import Fraction as Q
import pytest
from certified_intervals import (Interval, VanDerWaalsHelmholtzDEV,
    thermodynamic_state_dev, verify_phase_coexistence_dev)


def test_ideal_gas():
    eos=VanDerWaalsHelmholtzDEV(1,Q(3,2));s=thermodynamic_state_dev(eos.free_energy,eos.gradient,2,4)
    assert s.pressure.contains(Q(1,2)) and s.internal_energy.contains(3)
    assert s.cv.contains(Q(3,2)) and s.cp.contains(Q(5,2))
    assert s.compressibility.contains(2) and s.expansion.contains(Q(1,2))
    assert s.maxwell_residual.contains(0) and s.local_stability=='LOCALLY_STABLE'
    assert not s.verification_certified


def test_vdw_critical_and_domain():
    eos=VanDerWaalsHelmholtzDEV(1,2,1,1)
    assert eos.critical_point()==(Q(8,27),Q(3),Q(1,27))
    s=thermodynamic_state_dev(eos.free_energy,eos.gradient,Q(1,8),3)
    assert s.local_stability=='LOCALLY_UNSTABLE'
    with pytest.raises(ValueError):thermodynamic_state_dev(eos.free_energy,eos.gradient,1,1)
    with pytest.raises(ValueError):verify_phase_coexistence_dev(eos.free_energy,eos.gradient,1,Interval.bounds(2,3),Interval.bounds(3,4))


def test_exact_double_well_coexistence():
    # f=(v-1)^2(v-3)^2-T^2, stable common tangent at v=1,3.
    def f(t,v):return (v-1)**2*(v-3)**2-t**2
    def grad(t,v):return (-2*t,2*(v-1)*(v-3)**2+2*(v-3)*(v-1)**2)
    r=verify_phase_coexistence_dev(f,grad,1,Interval.bounds('0.999','1.001'),Interval.bounds('2.999','3.001'))
    assert r.local_root_conditions and r.locally_stable_branches
    assert r.pressure.contains(0) and r.latent_heat.contains(0) and r.clapeyron_slope.contains(0)
    assert not r.verification_certified and not r.global_phase_stability
