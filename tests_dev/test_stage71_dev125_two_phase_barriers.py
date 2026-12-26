from fractions import Fraction as F
from dataclasses import replace
import random
import pytest
from certified_intervals.stage71_two_phase_barriers_dev import (
    certify_two_phase_stefan_barriers_dev as cert,
    verify_two_phase_stefan_barriers_dev as verify)
from test_stage71_dev123_stefan_barriers import add, mul, scale, der, val, bern


def fixture(s0=F(2), D=F(8), gl=(F(2),F(1)), gr=(F(1),F(1,2)),
            al=F(1), ar=F(1,2), L=F(2), T=F(1), gap=F(1,16), speedgap=F(1,32)):
    # Exact physical fields g_phase(tau)*(s(tau)-x); both slopes nonnegative.
    vel=scale(add(scale(gl,al),scale(gr,-ar)),T/L)
    S=(s0,vel[0],vel[1]/2)
    sd=der(S)
    def source(g):return bern(scale(add(mul(der(g),S),mul(g,sd)),1/T)),bern(scale(der(g),-1/T))
    def make(p):
        W=add((D,),scale(p,-1))
        bl=bern(mul(gl,p),3);br=bern(scale(mul(gr,W),-1),3)
        return bern(p),tuple((v,F(0)) for v in bl),tuple((v,F(0)) for v in br)
    args=make(add(S,(-gap,-speedgap)))+make(add(S,(gap,speedgap)))
    f=val(S,1); fl0,fl1=source(gl);fr0,fr1=source(gr)
    pts=(F(0),f/2,f-gap-speedgap,f-gap/2,f,f+gap/2,f+gap+speedgap,(f+D)/2,D)
    kw=dict(length=D,initial_front=s0,initial_liquid=(gl[0]*s0,0),initial_solid=(-gr[0]*(D-s0),0),left_boundary=bern(mul(gl,S)),right_boundary=bern(mul(gr,add(S,(-D,)))), liquid_source_constant=fl0,liquid_source_linear=fl1,solid_source_constant=fr0,solid_source_linear=fr1,liquid_diffusivity=al,solid_diffusivity=ar,latent_heat=L,duration=T,positions=pts,melting_temperature=F(273),bits=128)
    return args,kw,S,gl,gr


def test_exact_manufactured_both_directions():
    rng=random.Random(125); directions=set(); count=0
    for i in range(60):
        gl=(F(rng.randint(2,8),4),F(rng.randint(0,4),4));gr=(F(rng.randint(2,8),4),F(rng.randint(0,4),4))
        args,kw,S,gl,gr=fixture(s0=F(4),D=F(10),gl=gl,gr=gr,al=F(rng.randint(1,4),4),ar=F(rng.randint(1,4),4),L=F(2),T=F(1,2))
        r=cert(*args,**kw); assert verify(r,*args,**kw)
        f=val(S,1); directions.add((f>S[0])-(f<S[0]))
        assert r.final_front.lower<=f<=r.final_front.upper
        for x,I in zip(kw['positions'],r.final_temperatures):
            u=kw['melting_temperature']+val(gl if x<=f else gr,1)*(f-x)
            assert I.lower<=u<=I.upper;count+=1
        assert not verify(replace(r,flux_margins=(F(0),F(0))),*args,**kw)
    assert {-1,1}<=directions and count==540


def test_independent_physical_residuals_and_jump():
    # Independent physical formulas, no use of certificate residual algebra.
    for al,ar in ((F(1),F(2)),(F(2),F(1)),(F(1,3),F(1,5)),(F(1),F(1))):
        args,k,S,gl,gr=fixture(s0=F(4),D=F(10),al=al,ar=ar,T=F(1,2));r=cert(*args,**k)
        for sign in (-1,1):
            for j in range(11):
                t=F(j,10);p=val(S,t)+sign*(F(1,16)+F(1,32)*t);dp=val(der(S),t)+sign*F(1,32)
                for i in range(11):
                    q=F(i,10)
                    for ph,g in enumerate((gl,gr)):
                        B=p if ph==0 else k['length']-p
                        x=B*q if ph==0 else k['length']-B*q
                        u_t=(val(der(g),t)*(p-x)+val(g,t)*dp)/k['duration']
                        f=(val(der(g),t)*(val(S,t)-x)+val(g,t)*val(der(S),t))/k['duration']
                        assert sign*(u_t-f)*k['duration']*B*B>=r.heat_margins[(sign+1)//2][ph]>=0
                jump=k['latent_heat']*dp-k['duration']*(al*val(gl,t)-ar*val(gr,t))
                assert sign*jump*p*(k['length']-p)>=r.flux_margins[(sign+1)//2]>0


def test_refinement_stationary_and_one_phase_limit():
    a,k,S,*_=fixture();r=cert(*a,**k)
    aa,kk,*_=fixture(gap=F(1,65536),speedgap=F(1,65536));rr=cert(*aa,**kk)
    assert r.final_front.width/rr.final_front.width==3072
    # Stationary source-free exact solution; both phases conduct.
    for gr in ((F(1),F(0)),(F(0),F(0))):
        a,k,S,*_=fixture(gl=(F(1),F(0)),gr=gr,al=F(1),ar=F(1));r=cert(*a,**k)
        assert r.final_front.lower<=val(S,1)<=r.final_front.upper
        assert verify(r,*a,**k)
        if gr[0]:assert S[1:]==(0,0) and all(x==0 for x in k['liquid_source_constant']+k['solid_source_constant'])


def test_invalid_controls_and_tamper():
    a,k,*_=fixture();r=cert(*a,**k)
    for name,value in [('length',1),('initial_front',0),('liquid_diffusivity',0),('solid_diffusivity',0),('latent_heat',0),('duration',0),('initial_solid',(1,0)),('initial_liquid',(-1,0)),('right_boundary',(0,)),('positions',(-1,)),('positions',(9,)),('max_work',1),('max_workspace_bytes',1),('solid_source_constant',(100,)),('liquid_source_constant',(-100,)),('latent_heat',F(1,100))]:
        with pytest.raises((ValueError,MemoryError)):cert(*a,**dict(k,**{name:value}))
    for idx,v in ((0,(0,)),(2,((1,0),)),(5,((-1,-1),)),(3,(9,))):
        bad=list(a);bad[idx]=v
        with pytest.raises(ValueError):cert(*bad,**k)
    assert not verify(replace(r,status='CERTIFIED'),*a,**k)
    assert not verify(replace(r,initial_front_gaps=(F(0),F(0))),*a,**k)
    assert not verify(r,*a,**dict(k,max_work=1))


def test_curved_phases_and_independent_nonzero_diffusion():
    # Both fields curved, with unequal diffusivities. Use manufactured affine
    # sources from power basis and check all residual margins in physical x.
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
        def make(p):return bern(p),profile(gl,hl,p),profile(gr,hr,add(p,(-D,)))
        gap=F(1,32);e=F(1,64);args=make(add(S,(-gap,-e)))+make(add(S,(gap,e)))
        vl=profile(gl,hl,S);vr=profile(gr,hr,add(S,(-D,)));fl0,fl1=source(gl,hl,al);fr0,fr1=source(gr,hr,ar)
        k=dict(length=D,initial_front=s0,initial_liquid=vl[0],initial_solid=vr[0],left_boundary=tuple(v[0] for v in vl),right_boundary=tuple(v[0] for v in vr),liquid_source_constant=fl0,liquid_source_linear=fl1,solid_source_constant=fr0,solid_source_linear=fr1,liquid_diffusivity=al,solid_diffusivity=ar,latent_heat=L,duration=T,positions=tuple(F(i,10) for i in range(101)))
        r=cert(*args,**k);assert verify(r,*args,**k)
        sf=val(S,1)
        for x,I in zip(k['positions'],r.final_temperatures):
            g,h=(gl,hl) if x<=sf else (gr,hr);d=sf-x;u=val(g,1)*d+h*d*d;assert I.lower<=u<=I.upper
        for sign in (-1,1):
            for j in range(11):
                t=F(j,10);st=val(S,t);v=val(sd,t);p=st+sign*(gap+e*t);dp=v+sign*e
                for i in range(11):
                    q=F(i,10)
                    for ph,(g,h,a) in enumerate(((gl,hl,al),(gr,hr,ar))):
                        B=p if ph==0 else D-p;x=B*q if ph==0 else D-B*q;d=p-x;d0=st-x
                        resid=(val(der(g),t)*d+(val(g,t)+2*h*d)*dp-val(der(g),t)*d0-(val(g,t)+2*h*d0)*v)/T
                        assert sign*resid*T*B*B>=r.heat_margins[(sign+1)//2][ph]>=0
    assert not verify(r,*args,**dict(k,max_workspace_bytes=1))


def test_source_free_nonequilibrium_conditional_enclosure():
    # Initial Stefan speed 1/20, both initial phase curvatures compatible
    # with the interface heat equation. No evolving exact solution supplied.
    D=F(6);s0=F(3);al=F(1);ar=F(1,2);L=F(10);T=F(1)
    hl=F(1,40);hr=F(1,20);gap=F(1,16)
    def phase(d,h):
        c=scale(mul(d,d),h)
        return tuple(zip(bern(add(d,c),2),bern(scale(d,F(1,2)),2),(F(0),)*3))
    def make(p):return bern(p),phase(p,hl),phase(add(p,(-D,)),hr)
    a=make((s0-gap,))+make((s0+gap,F(1,8)))
    vl=phase((s0,),hl);vr=phase((s0-D,),hr)
    kw=dict(length=D,initial_front=s0,initial_liquid=vl[0],initial_solid=vr[0],left_boundary=(vl[0][0],vl[0][0]+F(1,20)),right_boundary=(vr[0][0],vr[0][0]+F(1,20)),liquid_source_constant=(0,),liquid_source_linear=(0,),solid_source_constant=(0,),solid_source_linear=(0,),liquid_diffusivity=al,solid_diffusivity=ar,latent_heat=L,duration=T,positions=(0,1,2,3,4,5,6))
    assert 2*al*hl==2*ar*hr==(al-ar)/L
    r=cert(*a,**kw);assert verify(r,*a,**kw)
    assert r.final_front.lower==F(47,16) and r.final_front.upper==F(51,16)
    assert all(x>0 for m in r.heat_margins for x in m)
    assert all(x>0 for x in r.flux_margins)
