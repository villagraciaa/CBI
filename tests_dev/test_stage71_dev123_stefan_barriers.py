from fractions import Fraction as F
from math import comb
from dataclasses import replace
import random
import pytest
from certified_intervals.stage71_stefan_barriers_dev import (
    certify_stefan_barriers_dev as cert, verify_stefan_barriers_dev as verify,
    _restrict)

# Independent power-basis fixture and exact physical evaluation.
def add(a,b):
    return tuple((a[i] if i<len(a) else 0)+(b[i] if i<len(b) else 0) for i in range(max(len(a),len(b))))
def mul(a,b):
    c=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):c[i+j]+=x*y
    return tuple(c)
def scale(a,s):return tuple(s*x for x in a)
def der(a):return tuple(i*a[i] for i in range(1,len(a))) or (F(0),)
def val(a,t):return sum((x*t**i for i,x in enumerate(a)),F(0))
def bern(a,d=None):
    if d is None:d=len(a)-1
    return tuple(sum((F(comb(i,j),comb(d,j))*a[j] for j in range(min(i,len(a)-1)+1)),F(0)) for i in range(d+1))
def fixture(s0=F(2),g0=F(1),g1=F(1),a=F(1),L=F(2),T=F(1),h=F(1,3),gap=F(1,8),speedgap=F(1,16)):
    g=(g0,g1);S=(s0,a*T*g0/L,a*T*g1/(2*L));sd=der(S)
    # u=g(t)(S-x)+h(S-x)^2. Exact Stefan and PDE, spatially affine source.
    term=add(der(g),scale(sd,2*h))
    f0=scale(add(add(mul(term,S),mul(g,sd)),(-2*a*h*T,)),1/T)
    f1=scale(term,-1/T)
    left=add(mul(g,S),scale(mul(S,S),h))
    init=(left[0],-g0*s0-2*h*s0*s0,h*s0*s0)
    def barrier(sign):
        p=add(S,(sign*gap,sign*speedgap));b=mul(g,p);c=scale(mul(p,p),h)
        z0=bern(add(b,c),4);z1=bern(scale(b,F(1,2)),4)
        return bern(p),tuple((x,y,F(0)) for x,y in zip(z0,z1))
    lower,lv=barrier(-1);upper,uv=barrier(1)
    final=val(S,F(1));pts=(F(0),final/2,final-gap/2,final,final+gap/2,upper[-1],upper[-1]+1)
    args=(lower,lv,upper,uv)
    kw=dict(initial_front=s0,initial_temperature=bern(init),boundary_temperature=bern(left),source_constant=bern(f0),source_linear=bern(f1),diffusivity=a,latent_heat=L,duration=T,positions=pts,melting_temperature=F(273),bits=128)
    return args,kw,S,g,h


def test_nonsimilarity_exact_manufactured():
    rng=random.Random(123)
    for i in range(36):
        a,kw,S,g,h=fixture(s0=F(rng.randrange(8,17),4),g0=F(rng.randrange(2,9),4),g1=F(rng.randrange(1,9),4),a=F(rng.randrange(1,5),4),L=F(rng.randrange(2,9),4),T=F(rng.randrange(1,5),4),h=F(rng.randrange(0,5),8),gap=F(1,16),speedgap=F(1,64))
        r=cert(*a,**kw)
        assert r.status=='CONDITIONAL_ENCLOSURE' and verify(r,*a,**kw)
        s=val(S,F(1));assert r.final_front.lower<=s<=r.final_front.upper
        assert all(x>=0 for x in r.heat_margins) and all(x>0 for x in r.flux_margins)
        for x,I in zip(kw['positions'],r.final_temperatures):
            d=max(F(0),s-x);u=kw['melting_temperature']+val(g,F(1))*d+h*d*d
            assert I.lower<=u<=I.upper
        assert not verify(replace(r,heat_margins=(F(0),F(0))),*a,**kw)


def test_refinement_and_rejections():
    a,k,*_=fixture();r=cert(*a,**k)
    a2,k2,*_=fixture(gap=F(1,1024),speedgap=F(1,1024));r2=cert(*a2,**k2)
    assert r2.final_front.width<r.final_front.width/90
    for name,value in [('initial_front',0),('diffusivity',0),('latent_heat',0),('duration',0),('initial_temperature',(1,1)),('boundary_temperature',(0,)),('positions',(-1,)),('max_work',1),('max_workspace_bytes',1)]:
        with pytest.raises((ValueError,MemoryError)):cert(*a,**dict(k,**{name:value}))
    with pytest.raises(ValueError,match='nesting'):cert((k['initial_front'],),a[1],a[2],a[3],**k)
    with pytest.raises(ValueError,match='melting trace'):cert(a[0],((1,1),),a[2],a[3],**k)
    with pytest.raises(ValueError,match='heat barrier'):cert(*a,**dict(k,source_constant=(100,)))
    with pytest.raises(ValueError,match='strict Stefan'):cert(*a,**dict(k,latent_heat=F(1,100)))
    assert not verify(replace(r,status='CERTIFIED'),*a,**k)


def test_restriction_exact():
    from certified_intervals.stage71_heat_residual_dev import _eval
    rng=random.Random(1231)
    for _ in range(100):
        p=tuple(F(rng.randrange(-10,11),7) for _ in range(rng.randrange(1,6)))
        end=F(rng.randrange(11),10)
        for j in range(11):
            q=F(j,10);assert _eval(_restrict(p,end),q)==_eval(p,end*q)


def test_source_free_conditional_enclosure():
    # Heat equation without source. Initial curvature satisfies front compatibility
    # 2*a*h = a*g^2/L. The exact evolving solution is not supplied.
    s0=F(2);g=F(1);h=F(1,4);a=F(1);L=F(2);T=F(1,2)
    def make(S):
        b=scale(S,g);c=scale(mul(S,S),h)
        return bern(S),tuple(zip(bern(add(b,c),2),bern(scale(b,F(1,2)),2),(F(0),)*3))
    sm,vm=make((F(7,4),F(1,16)));sp,vp=make((F(9,4),F(1,2)))
    kw=dict(initial_front=s0,initial_temperature=(F(3),F(1),F(0)),boundary_temperature=(F(3),F(13,4)),source_constant=(F(0),),source_linear=(F(0),),diffusivity=a,latent_heat=L,duration=T,positions=(0,1,2,F(11,4),3))
    # Initial profile u=(2-x)+(2-x)^2/4; midpoint Bernstein coefficient 1.
    r=cert(sm,vm,sp,vp,**kw)
    assert r.final_front.lower==F(29,16) and r.final_front.upper==F(11,4)
    assert all(x>0 for x in r.heat_margins+r.flux_margins)
    assert r.final_temperatures[-1].lower==r.final_temperatures[-1].upper==0
    assert verify(r,sm,vm,sp,vp,**kw)


def test_signed_residual_independent_physical_points():
    # Independent analytic evaluation of the exact physical residual and jump.
    for h in (F(0),F(1,8),F(1,3),F(1)):
        args,k,S,g,h=fixture(h=h)
        r=cert(*args,**k)
        a,L,T=k['diffusivity'],k['latent_heat'],k['duration']
        for idx,sign in enumerate((-1,1)):
            p=add(S,(sign*F(1,8),sign*F(1,16)))
            for i in range(11):
                t=F(i,10);s=val(p,t);sref=val(S,t);sp=val(der(p),t);srp=val(der(S),t);gg=val(g,t);gp=val(der(g),t)
                assert sign*s*(L*sp-T*a*gg)>=r.flux_margins[idx]
                for j in range(11):
                    x=s*F(j,10);d=s-x;dref=sref-x
                    f=(gp*dref+gg*srp+2*h*dref*srp)/T-2*a*h
                    resid=(gp*d+gg*sp+2*h*d*sp)/T-2*a*h-f
                    assert sign*T*s*s*resid>=r.heat_margins[idx]
