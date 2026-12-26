"""Deferred runtime fixtures; no numerical execution during source development."""
import os
from fractions import Fraction as Q
import numpy as np
import pytest
from certified_intervals import (Interval,verify_affine_symplectic_dev,harmonic_action_angle_dev,
    verify_harmonic_action_dev,forced_rigid_body_step_dev,verify_forced_body_work_dev,
    planar_impact_step_dev,verify_rattle_step_dev)


def test_affine_and_action():
    assert verify_affine_symplectic_dev([[1,Q(1,3)],[0,1]]).exactly_symplectic
    assert verify_affine_symplectic_dev([[2,0],[0,1]]).defect_upper==1
    a=verify_harmonic_action_dev(1,2,2,1)
    assert a.lower<=2<=a.upper
    r=harmonic_action_angle_dev([1,0],[0,0],1,1,step=np.pi/2)
    assert np.allclose(r.position,[0,0],atol=1e-12)
    assert np.allclose(r.momentum,[-1,0],atol=1e-12)
    assert np.isnan(r.angle[1]) and not r.verification_certified
    with pytest.raises(ValueError):harmonic_action_angle_dev([1],[0],1,1,max_workspace_bytes=1)


def test_forced_and_impact():
    r=forced_rigid_body_step_dev([1,0,0,0],[0,0,1],[2,2,2],[0,0,1],step=.1)
    assert np.allclose(r.momentum_body,[0,0,1.1]) and abs(np.dot(r.quaternion,r.quaternion)-1)<1e-12
    d=verify_forced_body_work_dev([0,0,1],[0,0,Q(11,10)],[2,2,2],[0,0,1],step=Q(1,10))
    assert d.lower<=0<=d.upper
    c=planar_impact_step_dev([1,0],[-2,1],1,[2,0],0,step=1,restitution=Q(1,2))
    assert c.impact_time==Q(1,2) and c.position==(Q(1,2),1) and c.momentum==(1,1) and c.energy_loss==Q(3,2)
    with pytest.raises(ValueError):planar_impact_step_dev([-1],[1],1,[1],0,step=1)


def test_rattle_step_proof():
    r=verify_rattle_step_dev([1,0],[0,0],[1,1],[Interval.bounds(Q(-1,100),Q(1,100),128)],
        lambda q:(0,0),lambda q:(q[0].square()+q[1].square()-1,),lambda q:((2*q[0],2*q[1]),),step=Q(1,10))
    assert r.positions[0].lower<=1<=r.positions[0].upper
    assert all(a.lower<=0<=a.upper for a in r.momenta)
    assert r.position_contraction<1 and r.velocity_contraction<1 and not r.verification_certified


def _parallel(backend,comm=None):
    xp=np if backend=='cpu' else pytest.importorskip('cupy')
    r=harmonic_action_angle_dev(xp.ones(32),xp.zeros(32),1,2,step=np.pi/4,backend=backend,comm=comm)
    assert bool(xp.allclose(r.position,0,atol=1e-12)) and bool(xp.allclose(r.momentum,-2))
    b=forced_rigid_body_step_dev(xp.tile(xp.asarray([1,0,0,0]),(16,1)),xp.zeros((16,3)),[2,2,2],[0,0,1],step=.1,backend=backend,comm=comm)
    assert bool(xp.allclose(b.momentum_body[:,2],.1))


@pytest.mark.skipif(os.getenv('CBI_TEST_CUDA')!='1',reason='explicit GPU authorization')
def test_gpu_candidate():_parallel('gpu')


@pytest.mark.skipif(os.getenv('CBI_TEST_MPI')!='1',reason='explicit MPI authorization')
def test_mpi_parity():
    from mpi4py import MPI
    _parallel('gpu' if os.getenv('CBI_TEST_CUDA')=='1' else 'cpu',MPI.COMM_WORLD)
