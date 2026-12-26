from fractions import Fraction as F
import random
import pytest
from certified_intervals.stage71_moving_candidate_dev import solve_moving_transmission_heat_dev
from test_stage71_dev101_moving_mixed_heat import moving,contains
from certified_intervals import continuum_moving_heat_residual_dev

def test_moving_candidate_manufactured():
    rng=random.Random(102)
    for _ in range(16):
        b=tuple(F(rng.randrange(5,19),10) for _ in range(rng.randrange(2,4)))
        T=F(rng.randrange(1,5),2);a=F(rng.randrange(1,5),2);c=F(rng.randrange(-3,5),2)
        p=moving(b,T,a,c);p.pop('candidates')
        r=solve_moving_transmission_heat_dev(**p,time_degree=len(b)-1,space_degree=3,tolerance=F(1,10**7),max_iterations=100)
        assert r.status=='CERTIFIED',r.certificate.error_bound
        assert r.certificate==continuum_moving_heat_residual_dev(r.candidates,**p)
        for x,iv in zip(p['positions'],r.certificate.final_values):assert contains(iv,c*x/a if x<=b[-1] else c*(x+b[-1])/(2*a))

def test_moving_candidate_limits():
    p=moving((F(1),F(3,2)),F(2),F(1),F(2));p.pop('candidates')
    with pytest.raises(ValueError):solve_moving_transmission_heat_dev(**dict(p,interfaces=((0,),(1,4),(3,))))
    with pytest.raises(ValueError):solve_moving_transmission_heat_dev(**dict(p,initials=((0,3),p['initials'][1])))
    with pytest.raises(MemoryError):solve_moving_transmission_heat_dev(**p,max_workspace_bytes=1)
    with pytest.raises(ValueError):solve_moving_transmission_heat_dev(**p,max_work=1)

def test_moving_and_variable_diffusivity():
    # b=1+s/2, aL=1+s/4, aR=2-s/4, T=1.
    # uL=aR*x, uR=aR*b+aL*(x-b). Direct physical differentiation.
    from math import comb
    def power_to_bern(z):
        d=len(z)-1;return tuple(sum((F(z[j])*F(comb(i,j),comb(d,j)) for j in range(i+1)),F(0)) for i in range(d+1))
    # trace aR*b = 2+3s/4-s²/8; outer uR = 4+3s/4-s²/4
    left_trace=power_to_bern((2,F(3,4),F(-1,8)))
    right_trace=power_to_bern((4,F(3,4),F(-1,4)))
    # fL=-x/4, x=b*q; fR=aR'*b+(aR-aL)b'+aL'*(3-b)*q
    fL=((0,F(-1,4)),(0,F(-3,8)))
    fR=((F(1,4),F(3,4)),(F(-1,8),F(1,4)))
    p=dict(diffusivities=(((1,),(F(5,4),)),((2,),(F(7,4),))),sources=(fL,fR),initials=((0,2),(2,4)),positions=(0,F(3,2),3),duration=1,interfaces=((0,),(1,F(3,2)),(3,)),left=(0,),right=right_trace)
    r=solve_moving_transmission_heat_dev(**p,time_degree=2,space_degree=3,tolerance=F(1,10**7))
    assert r.status=='CERTIFIED',r.certificate.error_bound
    for iv,v in zip(r.certificate.final_values,(0,left_trace[-1],right_trace[-1])):assert contains(iv,v)
