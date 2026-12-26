from fractions import Fraction as F
import random
import numpy as np
import pytest
from certified_intervals import continuum_moving_heat_residual_dev,continuum_mixed_heat_3d_residual_dev


def contains(iv,x):return F(iv.lo,1<<iv.bits)<=x<=F(iv.hi,1<<iv.bits)
def tup(a):return tuple(tup(x) for x in a) if isinstance(a,np.ndarray) else a

def moving(b,T,a,c):
    # Fixed outer endpoints 0, 3, moving interface b(s).
    # u_left=c*x/a, u_right=c*x/(2*a)+c*b/(2*a).
    # Exact PDE f_right=c*b_s/(2*a*T), flux c on both cells.
    v=(tuple((0,c*x/a) for x in b),tuple((c*x/a,c*(3+x)/(2*a)) for x in b))
    f=( ((0,),),tuple((c*(len(b)-1)*(y-x)/(2*a*T),) for x,y in zip(b,b[1:])))
    return dict(candidates=v,diffusivities=(((a,),),((2*a,),)),sources=f,initials=tuple(x[0] for x in v),positions=(0,b[-1]/2,b[-1],(b[-1]+3)/2,3),duration=T,interfaces=((0,),b,(3,)),left=(0,),right=tuple(r[-1] for r in v[1]))


def test_moving_material_manufactured():
    rng=random.Random(101)
    for _ in range(40):
        b=tuple(F(rng.randrange(4,20),10) for _ in range(rng.randrange(2,6)));T=F(rng.randrange(1,8),4);a=F(rng.randrange(1,8),3);c=F(rng.randrange(-6,7),4)
        p=moving(b,T,a,c);cert=continuum_moving_heat_residual_dev(**p)
        assert cert.error_bound==0 and cert.final_breakpoints==(0,b[-1],3)
        assert cert.length_lower_bounds==(min(b),3-max(b))
        for x,iv in zip(p['positions'],cert.final_values):assert contains(iv,c*x/a if x<=b[-1] else c*(x+b[-1])/(2*a))


def test_moving_residual_and_controls():
    p=moving((F(1),F(3,2)),F(2),F(1),F(2));e=F(1,20)
    cert=continuum_moving_heat_residual_dev(**p,initial_tail_bound=e);assert cert.error_bound==e
    # A deliberately incorrect source creates an exact physical residual -T*e.
    ff=p['sources'];bad=dict(p,sources=(ff[0],tuple((r[0]+e,) for r in ff[1])))
    cert=continuum_moving_heat_residual_dev(**bad);assert cert.residual_bound>=2*e
    with pytest.raises(ValueError,match='length'):continuum_moving_heat_residual_dev(**dict(p,interfaces=((0,),(1,4),(3,))))
    with pytest.raises(ValueError,match='outer endpoints'):continuum_moving_heat_residual_dev(**dict(p,interfaces=((0,F(1,10)),p['interfaces'][1],(3,))))
    with pytest.raises(ValueError,match='flux'):continuum_moving_heat_residual_dev(**dict(p,diffusivities=(((1,),),((3,),))))
    with pytest.raises(ValueError,match='temperature trace'):continuum_moving_heat_residual_dev(**dict(p,left=(1,)))
    with pytest.raises(MemoryError):continuum_moving_heat_residual_dev(**p,max_workspace_bytes=1)
    with pytest.raises(ValueError,match='work admission'):continuum_moving_heat_residual_dev(**p,max_work=1)


def c4(a):return ((((F(a),),),),)
def c3(a):return (((F(a),),),)

def mixed():
    # u=x+2y+3z+t, physical lengths 2,3,4, T=2.
    L=(2,3,4);T=2;v=np.array([[[[F(2*s+2*x+6*y+12*z) for z in range(2)] for y in range(2)] for x in range(2)] for s in range(2)],dtype=object)
    A=((F(2),F(1,4),F(-1,3)),(F(1,4),F(3),F(1,2)),(F(-1,3),F(1,2),F(4)))
    flux=[sum(a*k for a,k in zip(row,(1,2,3))) for row in A];faces=[]
    for i in range(3):
        for j,sign in ((0,-1),(-1,1)):
            q=v.take(j,axis=i+1);normal=sign*flux[i]
            if i==0 and j==0:
                # alpha=1+s, beta=2-s. Product in degree-2 time Bernstein.
                B=q[0];g=np.stack((B+2*normal,F(3,2)*B+1+F(3,2)*normal,2*B+4+normal))
                faces.append(((((F(1),),),((F(2),),)),(((F(2),),),((F(1),),)),tup(g)))
            elif i==1:faces.append((c3(0),c3(1),c3(normal)))
            elif i==2:faces.append((c3(1),c3(0),tup(q)))
            else:faces.append((c3(2),c3(3),tup(2*q+3*normal)))
    return dict(candidate=tup(v),diagonal=tuple(c4(A[i][i]) for i in range(3)),cross=tuple(c4(A[i][j]) for i,j in ((0,1),(0,2),(1,2))),source=c4(1),initial=tup(v[0]),positions=((0,0,0),(1,1,1),(2,3,4)),duration=T,lengths=L,faces=tuple(faces))


def test_mixed_3d_exact_flux_and_variable_robin():
    p=mixed();cert=continuum_mixed_heat_3d_residual_dev(**p);assert cert.error_bound==0
    for xyz,iv in zip(p['positions'],cert.final_values):assert contains(iv,xyz[0]+2*xyz[1]+3*xyz[2]+2)
    # Boundary defect bound: on x+ alpha=2; add 1/5 to g.
    a,b,g=p['faces'][1];bad=list(p['faces']);bad[1]=(a,b,tup(np.array(g,dtype=object)+F(1,5)))
    cert=continuum_mixed_heat_3d_residual_dev(**dict(p,faces=tuple(bad)),initial_tail_bound=F(1,20));assert cert.error_bound==cert.boundary_bound==F(1,10)
    # Independent forcing perturbation yields normalized residual T/20.
    cert=continuum_mixed_heat_3d_residual_dev(**dict(p,source=c4(F(21,20))));assert cert.error_bound==F(1,10)


def test_mixed_3d_invalid_faces():
    p=mixed();a,b,g=p['faces'][2];bad=list(p['faces']);bad[2]=(a,b,c3(0))
    with pytest.raises(ValueError,match='flux'):continuum_mixed_heat_3d_residual_dev(**dict(p,faces=tuple(bad)))
    bad[2]=(c3(0),c3(0),g)
    with pytest.raises(ValueError,match='Robin'):continuum_mixed_heat_3d_residual_dev(**dict(p,faces=tuple(bad)))
    with pytest.raises(ValueError,match='positive-definite'):continuum_mixed_heat_3d_residual_dev(**dict(p,cross=(c4(10),c4(0),c4(0))))
    with pytest.raises(MemoryError):continuum_mixed_heat_3d_residual_dev(**p,max_workspace_bytes=1)
    with pytest.raises(ValueError,match='work admission'):continuum_mixed_heat_3d_residual_dev(**p,max_work=1)
