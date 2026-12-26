"""Deferred Stage 71F numerical fixtures. Not executed at this development gate."""
from fractions import Fraction as Q
import pytest
import numpy as np
from certified_intervals import (Interval,Matrix,ComplexBall,implicit_midpoint_dev,verify_implicit_midpoint_dev,
    periodic_euler_split_dev,verify_euler_split_dev,constrained_induction_step_dev,verify_constrained_induction_dev,
    material_maxwell_step_dev,verify_material_maxwell_dev,fresnel_normal_dev,schrodinger_dirichlet_1d_dev,
    rectangular_barrier_dev,lindblad_rhs_dev,amplitude_damping_qubit_dev,ideal_mixture_chemical_potentials_dev,
    verify_ideal_reaction_bracket_dev,harmonic_oscillator_ensemble_dev,microcanonical_window_dev,autocorrelation_ess_dev,
    relativistic_boris_momentum_dev,VanDerWaalsHelmholtzDEV,verify_vdw_global_coexistence_dev)


def test_midpoint_oscillator():
    z=implicit_midpoint_dev([1,0],lambda x:np.array([x[1],-x[0]]),lambda x:[[0,1],[-1,0]],step=.1)
    assert abs(np.linalg.norm(z.state)-1)<1e-12
    box=[Interval.bounds(Q(99,100),1),Interval.bounds(Q(-11,100),Q(-9,100))]
    p=verify_implicit_midpoint_dev([1,0],box,lambda x:(x[1],-x[0]),lambda x:((0,1),(-1,0)),step=Q(1,10))
    assert p.strict_inclusion and p.contraction_below_one and not p.verification_certified


def test_uniform_euler_and_ct():
    U=np.zeros((2,3,5));U[...,0]=1;U[...,4]=2
    r=periodic_euler_split_dev(U,[1,1],dt=.01)
    assert np.array_equal(r.state,U)
    out,err=verify_euler_split_dev(U,[1,1],r.sweep_steps,r.sweep_speeds,candidate=r.state)
    assert err< Q(1,10**25)
    B=np.zeros((3,2,2,2));E=np.arange(24).reshape(B.shape).astype(float)
    C=constrained_induction_step_dev(B,E,dt=.125,inverse_spacing=[1,1,1])
    assert verify_constrained_induction_dev(B,E,C,dt=.125,inverse_spacing=[1,1,1])==(0,0)


def test_material_maxwell_and_fresnel():
    E=np.arange(24).reshape(3,2,2,2).astype(float)/16;B=np.zeros_like(E)
    e=np.ones_like(E)*2;m=np.ones_like(B)*4
    X,Y=material_maxwell_step_dev(E,B,e,m,dt=.125,inverse_spacing=[1,1,1])
    assert verify_material_maxwell_dev(E,B,e,m,X,Y,dt=.125,inverse_spacing=[1,1,1])==(0,0,0,0,0)
    r,t,R,T=fresnel_normal_dev(1,1,4,1)
    assert r.contains(Q(-1,3)) and t.contains(Q(2,3)) and R.contains(Q(1,9)) and T.contains(Q(8,9))


def test_quantum():
    A=schrodinger_dirichlet_1d_dev([0,0,0],1)
    assert A.n==3 and A.data[0].contains(1) and A.data[1].contains(Q(-1,2))
    T,R=rectangular_barrier_dev(2,2,1)
    assert T.contains(Q(1,2)) and R.contains(Q(1,2))
    with pytest.raises(ValueError):rectangular_barrier_dev(Interval.bounds(1,3),2,1)
    rho=Matrix([[0,0],[0,1]])
    out=amplitude_damping_qubit_dev(rho,1,0)
    assert out.rows[1][1].contains(1)
    L=np.array([[0,1],[0,0]],dtype=complex);r=np.diag([0.,1.])
    assert np.array_equal(lindblad_rhs_dev(r,np.zeros((2,2)),[L]),np.diag([1.,-1.]))
    u=np.array([[1.,2.,3.]]);z=np.zeros_like(u);B=np.array([[0.,0.,1.]])
    v=relativistic_boris_momentum_dev(u,z,B,dt=.1,charge_to_mass=1,light_speed=1)
    assert abs(np.sum(v*v)-14)<1e-12


def test_thermo_stats():
    mu=ideal_mixture_chemical_potentials_dev([1,1],[0,0],1,2)
    assert all(a.contains(0) for a in mu)
    r=verify_ideal_reaction_bracket_dev([1,2],[-1,1],[0,0],1,1,[Q(-3,4),0])
    assert r.contains(Q(-1,2))
    # Known analytic ideal oscillator: mean energy between half gap and 2 gaps at kT=gap.
    logZ,F,U,S,Cv=harmonic_oscillator_ensemble_dev(1,1)
    assert U.lower>Q(1,2) and U.upper<2 and Cv.lower>0
    count,S,E=microcanonical_window_dev([0,1,2],0,1,degeneracies=[1,3,2]);assert count==4 and E.contains(Q(3,4))
    assert autocorrelation_ess_dev([0,1,0,-1,0,1,0,-1])[1]>0
    with pytest.raises(ValueError):verify_vdw_global_coexistence_dev(VanDerWaalsHelmholtzDEV(1,1),1,Interval.bounds(1,2),Interval.bounds(3,4))
