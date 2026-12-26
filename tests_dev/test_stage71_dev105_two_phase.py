from fractions import Fraction as F
import pytest
from random import Random
from certified_intervals.core import Interval
from certified_intervals.stage71_two_phase_stefan_dev import solve_two_phase_stefan_dev as solve, verify_two_phase_stefan_bracket_dev as verify
from certified_intervals.stage71_stefan_similarity_dev import solve_one_phase_stefan_dev


def test_two_phase_reference():
    import mpmath
    mp=mpmath.mp.clone();mp.dps=115
    def m(q):return mp.mpf(q.numerator)/q.denominator
    def contains(iv,x):return m(iv.lower)<=x<=m(iv.upper)
    rng=Random(105)
    for i in range(24):
        hot=F(rng.randrange(1,11),3);cold=-F(rng.randrange(0,11),4);latent=F(rng.randrange(1,8),2)
        a=F(rng.randrange(1,8),3);c=F(rng.randrange(1,8),3);t=F(rng.randrange(1,9),4)
        b=256 if i==0 else 64
        if i==1:hot=F(1,1<<40);latent=F(1);cold=F(-1)
        if i==2:hot=F(10**6);cold=F(-100);latent=F(1);a=c=F(1)
        ratio=mp.sqrt(m(c/a));ste=m(hot/latent);sub=m(-cold/latent)
        lo=mp.mpf(0);hi=min(mp.mpf(4),mp.mpf('3.99')*ratio)
        for _ in range(360):
            x=(lo+hi)/2
            g=mp.sqrt(mp.pi)*x*mp.exp(x*x)*mp.erf(x)+sub*ratio*mp.exp(x*x-(x/ratio)**2)*mp.erf(x)/mp.erfc(x/ratio)
            if g<ste:lo=x
            else:hi=x
        lam=(lo+hi)/2;front=2*lam*mp.sqrt(m(a*t))
        xs=tuple(F(int(x*10**32),10**32) for x in [mp.mpf(0),front/2,front*mp.mpf('.999'),front*mp.mpf('1.001'),front*2,mp.mpf(100)])
        z=solve(hot,0,cold,latent,a,c,t,xs,bits=b)
        assert z.status=='CERTIFIED' and contains(z.similarity_parameter,lam) and contains(z.interface_position,front),(i,z)
        assert verify(hot,0,cold,latent,a,c,z.similarity_parameter)
        for x,v in zip(xs,z.temperatures):
            if m(x)<=front:temp=m(hot)*(1-mp.erf(m(x)/(2*mp.sqrt(m(a*t))))/mp.erf(lam))
            else:temp=m(cold)*(1-mp.erfc(m(x)/(2*mp.sqrt(m(c*t))))/mp.erfc(lam/ratio))
            assert contains(v,temp),(i,x,v,temp)


def test_limits_and_one_phase():
    z=solve(1,0,-1,1,1,1,1,(0,1,8),bits=32,max_bisections=1)
    assert z.status=='LIMIT' and verify(1,0,-1,1,1,1,z.similarity_parameter)
    assert not verify(1,0,-1,1,1,1,Interval.bounds(1,2,64))
    a=solve(1,0,0,1,1,1,1,(0,F(1,2),2),bits=64)
    b=solve_one_phase_stefan_dev(1,0,1,1,1,(0,F(1,2),2),bits=64)
    assert a.similarity_parameter==b.similarity_parameter
    assert a.temperatures==b.temperatures
    for args in [(1,0,1,1,1,1,1),(1,0,-1,1,0,1,1),(1,0,-1,1,1,100,1),(1,0,-1,1,1,1,0)]:
        with pytest.raises(ValueError):solve(*args,())
    with pytest.raises(MemoryError):solve(1,0,-1,1,1,1,1,(),max_workspace_bytes=1)
    with pytest.raises(ValueError):solve(1,0,-1,1,1,1,1,(-1,))
