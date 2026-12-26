"""Deferred numerical fixtures. Execute only after explicit authorization."""
import os
from fractions import Fraction
import numpy as np
from certified_intervals import (PeriodicFluidDEV, PeriodicFFTDEV, Interval,
    project_periodic_velocity_dev, verify_periodic_projection_dev)


def reject(fn):
    try:fn()
    except (ValueError,MemoryError):return
    raise AssertionError('expected fail-closed rejection')


def test_fluid(backend='cpu'):
    xp=np if backend=='cpu' else __import__('cupy')
    host=lambda a:a if backend=='cpu' else xp.asnumpy(a)
    for model,bx,row in [('euler',0,[1,.125,0,0,2]),('mhd',.5,[1,.125,0,0,2,.25,-.125])]:
        solver=PeriodicFluidDEV('1/8',gamma='5/3',model=model,bx=bx,backend=backend)
        U=np.tile(row,(8,1));r=solver.step(xp.asarray(U),dt_max=.01)
        np.testing.assert_allclose(host(r.candidate),U,atol=1e-14,rtol=0)
        p=solver.verify_step(U,r.dt,r.wave_bound,candidate=host(r.candidate))
        assert p.minimum_density>0 and p.minimum_pressure>0 and p.cfl<=1
        assert p.candidate_error_upper<Fraction('1e-12') and not p.verification_certified
        U[0,0]=1.125;U[1,4]=2.25;r=solver.step(xp.asarray(U),dt_max=.01);C=host(r.candidate)
        p=solver.verify_step(U,r.dt,r.wave_bound,candidate=C)
        assert p.candidate_error_upper<Fraction('1e-11')
        assert all(a.magnitude<Fraction('1e-12') for a in p.candidate_conservation_drift)
        reject(lambda:solver.verify_step(U,r.dt,.01))
        reject(lambda:solver.verify_step(U,1,r.wave_bound))
        bad=U.copy();bad[0,0]=0
        reject(lambda:solver.step(xp.asarray(bad),dt_max=.01))
        reject(lambda:solver.verify_step(bad,r.dt,r.wave_bound))
        reject(lambda:solver.verify_step(U,r.dt,r.wave_bound,max_cells=4))


def test_projection(backend='cpu'):
    xp=np if backend=='cpu' else __import__('cupy');host=lambda a:a if backend=='cpu' else xp.asnumpy(a)
    shape=(4,6);s=(2,4);plan=PeriodicFFTDEV(shape,weights=(4,16),backend=backend)
    # Exact gradient of a periodic dyadic potential plus constant flow.
    phi=np.arange(24,dtype=float).reshape(shape)/32
    u=np.stack([.5+s[0]*(np.roll(phi,-1,axis=0)-phi),-.25+s[1]*(np.roll(phi,-1,axis=1)-phi)])
    r=project_periodic_velocity_dev(plan,xp.asarray(u),s)
    C=host(r.velocity);np.testing.assert_allclose(C[0],.5,atol=1e-12,rtol=0);np.testing.assert_allclose(C[1],-.25,atol=1e-12,rtol=0)
    p=verify_periodic_projection_dev(plan,u,host(r.potential),C,s)
    assert p.velocity_error_upper<Fraction('1e-10') and p.divergence_inf_exact<Fraction('1e-10')
    assert not p.verification_certified
    reject(lambda:project_periodic_velocity_dev(plan,xp.asarray(u),(1,4)))


if __name__=='__main__':
    test_fluid();test_projection()
    if os.environ.get('CBI_TEST_CUDA')=='1':test_fluid('gpu');test_projection('gpu')
    print('Stage71 deferred fixtures passed')
