from fractions import Fraction as F
from dataclasses import replace
import random
import pytest
from certified_intervals.stage71_two_phase_construct_dev import (construct_two_phase_stefan_barriers_dev as construct,verify_constructed_two_phase_stefan_barriers_dev as verify)
from test_stage71_dev125_two_phase_barriers import fixture
from test_stage71_dev123_stefan_barriers import add,mul,scale,der,val,bern


def test_manufactured_directions():
    rng=random.Random(126);directions=set();count=0
    for i in range(60):
        gl=(F(rng.randint(2,8),4),F(rng.randint(0,4),4));gr=(F(rng.randint(2,8),4),F(rng.randint(0,4),4))
        _,k,S,gl,gr=fixture(s0=F(4),D=F(10),gl=gl,gr=gr,al=F(rng.randint(1,4),4),ar=F(rng.randint(1,4),4),L=F(2),T=F(1,2))
        r=construct(**k);assert r.trials==1 and verify(r,**k)
        f=val(S,1);directions.add((f>S[0])-(f<S[0]));assert r.certificate.final_front.lower<=f<=r.certificate.final_front.upper
        for x,I in zip(k['positions'],r.certificate.final_temperatures):
            u=k['melting_temperature']+val(gl if x<=f else gr,1)*(f-x);assert I.lower<=u<=I.upper;count+=1
    assert {-1,1}<=directions and count==540


def test_curved_both_phases():
    for al,ar in ((F(1),F(1,2)),(F(1,2),F(1))):
        D=F(10);s0=F(4);T=F(1,2);L=F(2)
        gl=(F(1),F(1));gr=(F(1),F(1));hl=F(1,8);hr=F(-1,8)
        vel=scale(add(scale(gl,al),scale(gr,-ar)),T/L);S=(s0,vel[0],vel[1]/2);sd=der(S)
        def source(g,h,a):
            z=add(der(g),scale(sd,2*h))
            return bern(scale(add(add(mul(z,S),mul(g,sd)),(-2*a*h*T,)),1/T)),bern(scale(z,-1/T))
        def profile(g,h,d):
            b=mul(g,d);c=scale(mul(d,d),h)
            return tuple(zip(bern(add(b,c),4),bern(scale(b,F(1,2)),4),(F(0),)*5))
        vl=profile(gl,hl,S);vr=profile(gr,hr,add(S,(-D,)));fl0,fl1=source(gl,hl,al);fr0,fr1=source(gr,hr,ar)
        k=dict(length=D,initial_front=s0,initial_liquid=vl[0],initial_solid=vr[0],left_boundary=tuple(v[0] for v in vl),right_boundary=tuple(v[0] for v in vr),liquid_source_constant=fl0,liquid_source_linear=fl1,solid_source_constant=fr0,solid_source_linear=fr1,liquid_diffusivity=al,solid_diffusivity=ar,latent_heat=L,duration=T,positions=tuple(F(i,10) for i in range(101)))
        r=construct(**k);assert verify(r,**k);sf=val(S,1)
        assert r.certificate.final_front.lower<=sf<=r.certificate.final_front.upper
        for x,I in zip(k['positions'],r.certificate.final_temperatures):
            g,h=(gl,hl) if x<=sf else (gr,hr);d=sf-x;assert I.lower<=val(g,1)*d+h*d*d<=I.upper


def source_free():
    D=F(6);s0=F(3);al=F(1);ar=F(1,2);L=F(10);T=F(1);hl=F(1,40);hr=F(1,20)
    ul=(s0+hl*s0*s0,s0/2,F(0));d=s0-D;ur=(d+hr*d*d,d/2,F(0))
    return dict(length=D,initial_front=s0,initial_liquid=ul,initial_solid=ur,left_boundary=(ul[0],ul[0]+F(1,20)),right_boundary=(ur[0],ur[0]+F(1,20)),liquid_source_constant=(0,),liquid_source_linear=(0,),solid_source_constant=(0,),solid_source_linear=(0,),liquid_diffusivity=al,solid_diffusivity=ar,latent_heat=L,duration=T,positions=(0,1,2,3,4,5,6))


def test_source_free():
    k=source_free();r=construct(**k);assert verify(r,**k);print('SOURCE_FREE',r.trials,r.certificate.final_front,r.certificate.final_front.width)
    assert r.certificate.final_front.width<F(1,4)


def test_stationary_refinement_and_guards():
    _,k,S,*_=fixture(gl=(F(1),F(0)),gr=(F(1),F(0)),al=F(1),ar=F(1));r=construct(**k,refinement_bits=10);rr=construct(**k,refinement_bits=20)
    assert verify(r,**k) and verify(rr,**k) and r.certificate.final_front.width/rr.certificate.final_front.width==1024
    assert construct(**k,max_work=1).status=='LIMIT'
    assert not verify(replace(r,trials=0),**k)
    assert not verify(replace(r,certificate=replace(r.certificate,flux_margins=(F(0),F(0)))),**k)
    for key,v in [('length',0),('positions',(-1,)),('liquid_diffusivity',0),('initial_solid',(1,0)),('max_workspace_bytes',1),('max_trials',0)]:
        with pytest.raises((ValueError,MemoryError)):construct(**dict(k,**{key:v}))
    assert construct(**dict(k,initial_liquid=(k['initial_liquid'][0],F(1,2),F(1,4),0))).status=='UNSUPPORTED'
    # Full admitted position count and replay budget at 4096.
    wide=dict(k,positions=(F(0),)*4096);rw=construct(**wide);assert verify(rw,**wide)
    assert construct(**source_free(),max_trials=1).status=='LIMIT'
