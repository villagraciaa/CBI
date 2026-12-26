"""Deferred numerical fixtures; run only when DEV runtime campaign is authorized."""
import os, math
from fractions import Fraction as F
import numpy as np
from certified_intervals import (Interval, NewtonianGravityDEV, KerrNullRayDEV,
    grrt_transfer_interval_dev, grrt_transfer_constant_dev, grrt_frequency_dev,
    grrt_observed_intensity_dev, verify_kerr_segment_dev, grrt_verified_segment_dev)


def rejects(fn):
    try:fn()
    except (ValueError,ArithmeticError):return
    raise AssertionError('expected fail-closed rejection')


def run(backend='cpu',gpu_device=None):
    g=NewtonianGravityDEV([2,3],G=1,backend=backend,gpu_device=gpu_device,tile=1)
    q=[[0,0,0],[2,0,0]];p=[[0,0,0],[0,0,0]]
    f,u=g.evaluate(q);f=np.asarray(f if backend=='cpu' else f.get())
    np.testing.assert_allclose(f,[[1.5,0,0],[-1.5,0,0]],rtol=0,atol=1e-14);assert u==-3
    iv,iu=g.interval_evaluate([0,0,0,2,0,0]);assert iv[0].contains(F(3,2)) and iu.contains(-3)
    assert g.minimum_separation([0,0,0,2,0,0]).contains(2)
    jf,jac=g.interval_callbacks();assert jac(None,tuple(map(lambda x:Interval.point(x),[0,0,0,2,0,0]+[0]*6))).n==12
    rejects(lambda:g.interval_evaluate([0]*6));assert g.minimum_separation([0]*6).contains(0)
    out=g.integrate(q,p,step=0.001,steps=4);assert out.steps==4 and not out.verification_certified
    # Schwarzschild ingoing radial ray, r(gamma)=r0/(1+r0 gamma), affine dr/dlambda=-E.
    ray=KerrNullRayDEV(M=1,a=0,E=1,L=0,Q=0)
    init=ray.initial_enclosure(4,1,radial_sign=-1);assert init[4].contains(-16) and init[5].contains(0)
    v=ray.interval_field(None,init);assert v[0].contains(32) and v[4].contains(128) and v[6].contains(16)
    assert all(x.contains(0) for x in ray.constraint_residuals(init))
    assert ray.interval_jacobian(None,init).n==7
    segments=[];res=ray.trace([float(x.midpoint) for x in init],backend=backend,gpu_device=gpu_device,t1=.001,initial_step=.001,max_step=.001,atol=1e-10,rtol=1e-10,on_accept=segments.append)
    assert res.completed and abs(res.candidate[1]-4/(1+.004))<1e-9
    # Conditional proof, not presumed to meet arbitrary narrow tolerances.
    proof=verify_kerr_segment_dev(ray,segments[0],init,tube_radius='0.1',subcells=32)
    assert not proof.verification_certified
    if proof.proof.inclusion_met:
        assert proof.proof.endpoint[1].contains(4/(1+F(4)*segments[0].t1))
        tr=grrt_verified_segment_dev(ray,proof,1,lambda T,Y:(1/(1-2/Y[1]).sqrt(),0,0,0),lambda T,Y,nu:(0,0))
        assert tr.intensity.contains(1)
    # Kerr nonzero spin, equatorial-near coordinate and turning-point-safe ODE.
    k=KerrNullRayDEV(1,F(1,2),1,2,3);y=k.initial_enclosure(8,F(3,2));assert all(z.contains(0) for z in k.constraint_residuals(y))
    rejects(lambda:ray.initial_enclosure(2,1));rejects(lambda:ray.initial_enclosure(4,0))


def transfer():
    # Vacuum, pure emission, equilibrium source function, thick and thin regimes.
    for i,j,a,h,ref in [(2,0,0,1,2),(2,3,0,2,8),(2,6,3,1000,2),(2,6,3,1,2)]:
        r=grrt_transfer_interval_dev(i,j,a,h);assert r.intensity.contains(ref) and not r.verification_certified
    r=grrt_transfer_interval_dev(2,3,4,F(1,2));v=grrt_transfer_constant_dev(2,3,4,.5)
    assert abs(float(r.intensity.midpoint)-v)<1e-14
    r=grrt_transfer_interval_dev(Interval.bounds(1,2),Interval.bounds(2,3),Interval.bounds(0,1),Interval.bounds(0,1));assert r.intensity.contains(1) and r.intensity.contains(5)
    r=grrt_transfer_interval_dev(0,1,F(1,2**300),1,bits=128);assert r.intensity.upper>=F(1)-F(1,2**300)
    assert grrt_frequency_dev((-2,0,0,0),(1,0,0,0)).contains(2)
    assert grrt_observed_intensity_dev(3,2).contains(24)
    rejects(lambda:grrt_transfer_interval_dev(1,1,-1,1));rejects(lambda:grrt_frequency_dev((1,0,0,0),(1,0,0,0)))

if __name__=='__main__':
    run();transfer()
    if os.getenv('CBI_TEST_CUDA')=='1':run('gpu',0)
    print('Stage70 deferred fixtures PASS')
