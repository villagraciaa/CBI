from fractions import Fraction as F
import pytest
from certified_intervals.stage71_mixed_candidate_dev import solve_continuum_mixed_heat_3d_dev
from certified_intervals import continuum_mixed_heat_3d_residual_dev
from test_stage71_dev101_moving_mixed_heat import mixed,contains,c3,c4

def test_mixed_candidate_exact_neumann_and_robin():
    p=mixed();p.pop('candidate');r=solve_continuum_mixed_heat_3d_dev(**p,degrees=(1,1,1,1),tolerance=F(1,10**8))
    assert r.status=='CERTIFIED',r.certificate.error_bound
    assert r.exact_constraint_rank>0
    assert r.certificate==continuum_mixed_heat_3d_residual_dev(r.candidate,**p)
    for xyz,iv in zip(p['positions'],r.certificate.final_values):assert contains(iv,xyz[0]+2*xyz[1]+3*xyz[2]+2)

def test_mixed_candidate_limits():
    p=mixed();p.pop('candidate')
    # Inconsistent initial flux cannot be hidden by a small LS residual.
    faces=list(p['faces']);faces[2]=(c3(0),c3(1),c3(0))
    with pytest.raises(ValueError,match='Neumann'):solve_continuum_mixed_heat_3d_dev(**dict(p,faces=tuple(faces)),degrees=(1,1,1,1))
    with pytest.raises(ValueError,match='work'):solve_continuum_mixed_heat_3d_dev(**p,max_work=1)
    with pytest.raises(MemoryError):solve_continuum_mixed_heat_3d_dev(**p,max_workspace_bytes=1)
    r=solve_continuum_mixed_heat_3d_dev(**dict(p,source=c4(F(101,100))),degrees=(1,1,1,1),tolerance=F(1,10**12))
    assert r.status=='LIMIT' and r.certificate.error_bound>0

def test_variable_tensor_pure_flux():
    # u=x+y+z+t on unit cube. A=diag(1,2+s,3), cross xy=s/4.
    # y flux = ±(2+5s/4); beta=1+s, g=beta*flux.
    import numpy as np
    from test_stage71_dev101_moving_mixed_heat import tup
    initial=tup(np.array([[[F(x+y+z) for z in range(2)] for y in range(2)] for x in range(2)],dtype=object))
    faces=[]
    for i in range(3):
        for j in range(2):
            if i==1:
                sign=2*j-1;faces.append((c3(0),(((F(1),),),((F(2),),)),tuple(((sign*v,),) for v in (F(2),F(29,8),F(13,2)))))
            else:
                g=tup(np.array([[[F(t+j+x+y) for y in range(2)] for x in range(2)] for t in range(2)],dtype=object));faces.append((c3(1),c3(0),g))
    p=dict(diagonal=(c4(1),((((F(2),),),),(((F(3),),),)),c4(3)),cross=(((((F(0),),),),(((F(1,4),),),)),c4(0),c4(0)),source=c4(1),initial=initial,positions=((0,0,0),(1,1,1)),duration=1,lengths=(1,1,1),faces=tuple(faces))
    r=solve_continuum_mixed_heat_3d_dev(**p,degrees=(1,1,1,1),tolerance=F(1,10**8))
    assert r.status=='CERTIFIED',r.certificate.error_bound
    assert r.certificate==continuum_mixed_heat_3d_residual_dev(r.candidate,**p)
    assert contains(r.certificate.final_values[0],1) and contains(r.certificate.final_values[1],4)
