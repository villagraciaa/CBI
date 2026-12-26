from fractions import Fraction as F
from dataclasses import replace
import random
import pytest
from certified_intervals.stage71_stefan_construct_dev import (
    construct_stefan_barriers_dev as construct, verify_constructed_stefan_barriers_dev as verify)
from test_stage71_dev123_stefan_barriers import fixture, val, bern


def test_exact_family_recovery():
    rng=random.Random(124)
    for _ in range(36):
        _,k,S,g,h=fixture(s0=F(rng.randrange(8,17),4),g0=F(rng.randrange(2,9),4),g1=F(rng.randrange(1,9),4),a=F(rng.randrange(1,5),4),L=F(rng.randrange(2,9),4),T=F(rng.randrange(1,5),4),h=F(rng.randrange(0,5),8))
        r=construct(**k)
        assert r.status=='CONDITIONAL_ENCLOSURE' and r.trials==1 and verify(r,**k)
        I=r.certificate.final_front;s=val(S,F(1));assert I.lower<=s<=I.upper
        for x,I in zip(k['positions'],r.certificate.final_temperatures):
            d=max(F(0),s-x);u=k['melting_temperature']+val(g,F(1))*d+h*d*d
            assert I.lower<=u<=I.upper
        assert not verify(replace(r,certificate=replace(r.certificate,flux_margins=(F(0),F(0)))),**k)


def source_free():
    return dict(initial_front=2,initial_temperature=(3,1,0),boundary_temperature=(3,F(13,4)),source_constant=(0,),source_linear=(0,),diffusivity=1,latent_heat=2,duration=F(1,2),positions=(0,1,2,F(11,4),3))


def test_source_free_refinement_and_replay():
    k=source_free();r=construct(**k);assert verify(r,**k)
    assert r.certificate.final_front.width<F(15,16)
    assert r.trials<=64
    assert not verify(replace(r,barriers=(r.barriers[0],((0,0),),*r.barriers[2:])),**k)
    # Elevated initial degree does not alter physical data.
    k['initial_temperature']=bern((F(3),F(-4),F(1)),4)
    assert verify(construct(**k),**k)


def test_limits_and_unsupported():
    k=source_free();r=construct(**k,max_work=1);assert r.status=='LIMIT' and r.trials==0 and not verify(r,**k)
    r=construct(**k,max_trials=1);assert r.status=='LIMIT' and r.trials==1 and not verify(r,**k)
    k2=dict(k,initial_temperature=(3,2,1,0,0));assert construct(**k2).status=='UNSUPPORTED'
    r=construct(**dict(k,source_constant=(100000,)),max_trials=8);assert r.certificate is None and not verify(r,**k)
    for name,v in [('initial_front',0),('max_trials',129),('refinement_bits',21),('positions',(-1,)),('diffusivity',True),('boundary_temperature',(4,)),('max_workspace_bytes',1)]:
        with pytest.raises((ValueError,TypeError,MemoryError)):construct(**dict(k,**{name:v}))


def test_large_position_replay_budget():
    k=fixture()[1];k['positions']=(0,)*1501
    r=construct(**k);assert r.certificate is not None and verify(r,**k)
    assert not verify(r,**k,max_work=1)
    assert not verify(r,**k,max_workspace_bytes=1)

def test_exact_refinement_floor():
    k=fixture()[1];r=construct(**k,refinement_bits=20)
    assert verify(r,**k) and r.trials==1
    assert r.certificate.final_front.width==F(5,2**20)
