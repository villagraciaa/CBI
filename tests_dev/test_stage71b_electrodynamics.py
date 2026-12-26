"""Deferred fixtures; not executed during source-only development."""
from fractions import Fraction
import numpy as np
import pytest
from certified_intervals import (maxwell_yee_step_dev,verify_maxwell_yee_step_dev,
    boris_velocity_step_dev,verify_boris_velocity_step_dev)


def test_constant_field_and_cfl():
    e=np.ones((3,4,3,2)); b=np.zeros_like(e)
    r=maxwell_yee_step_dev(e,b,dt=.125,inverse_spacing=(1,1,1))
    p=verify_maxwell_yee_step_dev(e,b,r.electric,r.magnetic,dt=.125,inverse_spacing=(1,1,1))
    assert p.electric_error_upper==p.magnetic_error_upper==p.exact_discrete_energy_balance==0
    with pytest.raises(ValueError):maxwell_yee_step_dev(e,b,dt=1,inverse_spacing=(1,1,1))


def test_nonuniform_and_source():
    e=np.arange(72).reshape(3,4,3,2)/16; b=e[::-1].copy(); j=np.roll(e,1,axis=1)/8
    r=maxwell_yee_step_dev(e,b,dt=.125,inverse_spacing=(1,2,1),current=j)
    p=verify_maxwell_yee_step_dev(e,b,r.electric,r.magnetic,dt=.125,inverse_spacing=(1,2,1),current=j)
    assert p.exact_discrete_energy_balance==0 and p.electric_error_upper==p.magnetic_error_upper==0


def test_charge_continuity():
    e=np.zeros((3,4,1,1)); j=e.copy(); j[0,:,0,0]=[1,0,-1,0]; rho=np.zeros((4,1,1)); rho1=rho-.125*(j[0]-np.roll(j[0],1,axis=0))
    r=maxwell_yee_step_dev(e,e,dt=.125,inverse_spacing=(1,1,1),current=j)
    p=verify_maxwell_yee_step_dev(e,e,r.electric,r.magnetic,dt=.125,inverse_spacing=(1,1,1),current=j,charge_initial=rho,charge_final=rho1)
    assert p.electric_gauss_initial==p.electric_gauss_candidate==p.continuity_residual==0


def test_boris():
    v=np.array([[1.,0,0]]); e=np.zeros_like(v); b=np.array([[0.,0,2.]])
    r=boris_velocity_step_dev(v,e,b,dt=1,charge_to_mass=1)
    p=verify_boris_velocity_step_dev(v,e,b,r,dt=1,charge_to_mass=1)
    assert p.velocity_error_upper==p.max_speed_squared_drift==0 and p.pure_magnetic
    assert np.array_equal(r,[[0,-1,0]])
    e[0,0]=1; b[:]=0
    r=boris_velocity_step_dev(v,e,b,dt=Fraction(1,4),charge_to_mass=2)
    assert np.array_equal(r,[[1.5,0,0]])
