from fractions import Fraction as F
import random
import pytest
from certified_intervals.stage71_variable_transmission_dev import solve_variable_transmission_heat_dev,solve_spatial_adaptive_heat_dev
from certified_intervals.stage71_heat_multidim_dev import continuum_heat_piecewise_dev


def contains(iv,x):return F(iv.lo,1<<iv.bits)<=x<=F(iv.hi,1<<iv.bits)

def test_variable_interface_manufactured():
    rng=random.Random(9901)
    for i in range(24):
        a,b=rng.randint(1,5),rng.randint(1,5);da,db=rng.randint(0,3),rng.randint(0,3);L,R=rng.randint(1,3),rng.randint(1,3)
        # slopes a_plus, a_minus; a_minus*a_plus is common flux.
        p=dict(diffusivities=(((a,),(a+da,)),((b,),(b+db,))),sources=(((0,L*db),),((L*db,L*db+R*da),)),initials=((0,L*b),(L*b,L*b+R*a)),positions=(0,L,F(L)+F(R,2),L+R),duration=1,breakpoints=(0,L,L+R),left=(0,),right=(L*b+R*a,L*(b+db)+R*(a+da)))
        r=solve_variable_transmission_heat_dev(**p,time_degree=2,space_degree=3)
        assert r.status=='CERTIFIED',r.certificate.error_bound
        assert r.certificate==continuum_heat_piecewise_dev(r.candidates,**p)
        assert all(contains(v,x) for v,x in zip(r.certificate.final_values,(0,L*(b+db),L*(b+db)+F(R,2)*(a+da),L*(b+db)+R*(a+da))))


def test_variable_interface_nonpolynomial_and_controls():
    p=dict(diffusivities=(((1,),(2,),(3,)),((2,),(3,),(4,))),sources=(((0,),),((0,),)),initials=((0,0,0),(0,0,0)),positions=(0,1,2),duration=1,breakpoints=(0,1,2),left=(0,),right=(0,))
    r=solve_variable_transmission_heat_dev(**p,time_degree=2,space_degree=3)
    assert r.status=='CERTIFIED' and r.certificate.error_bound==0
    # True quadratic interface coefficients exceed degree one.
    bad=dict(p,diffusivities=(((1,),(2,),(4,)),((2,),(3,),(5,))))
    with pytest.raises(ValueError,match='degree too small'):solve_variable_transmission_heat_dev(**bad,time_degree=1,space_degree=3)
    with pytest.raises(ValueError,match='initial interface'):solve_variable_transmission_heat_dev(**dict(p,initials=((0,1),(1,0))),time_degree=2,space_degree=3)
    with pytest.raises(ValueError,match='work admission'):solve_variable_transmission_heat_dev(**p,max_work=1)
    with pytest.raises(MemoryError):solve_variable_transmission_heat_dev(**p,max_workspace_bytes=100)


def test_spatial_refinement_replay():
    p=dict(diffusivities=(((1,),(2,)),),sources=(((0,),),),initials=((0,F(1,2),0),),positions=(0,F(1,4),F(1,2),1),duration=F(1,10),breakpoints=(0,1),left=(0,),right=(0,))
    r=solve_spatial_adaptive_heat_dev(**p,time_degree=2,space_degree=3,max_cells=4,tolerance=F(1,10**12),max_iterations=100)
    assert r.status=='LIMIT';assert len(r.trials)==3;assert r.result.certificate.error_bound==min(x[1] for x in r.trials)
    assert r.result.certificate==continuum_heat_piecewise_dev(r.result.candidates,r.diffusivities,r.sources,r.initials,p['positions'],p['duration'],r.breakpoints,left=p['left'],right=p['right'])
    assert r.result.certificate.initial_bound==0
    print('spatial trials',[(c,float(e)) for c,e in r.trials])
