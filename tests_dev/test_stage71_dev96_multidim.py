from fractions import Fraction as F
import pytest
from certified_intervals.stage71_heat_multidim_dev import (continuum_heat_robin_dev,continuum_heat_2d_residual_dev,solve_continuum_heat_2d_dev,_prod,_tensor,_diff,_sum)


def contains(x,q):return F(x.lo,1<<x.bits)<=q<=F(x.hi,1<<x.bits)


def test_robin_exact_and_defect():
    # u=1+x+t, a=2, f=1; left u-2= t-1, right u+2=4+t.
    v=((1,2),(2,3));p=dict(candidate=v,diffusivity=((2,),),source=((1,),),initial=(1,2),positions=(0,F(1,2),1),duration=1,length=1,left=(1,1,(-1,0)),right=(1,1,(4,5)))
    r=continuum_heat_robin_dev(**p);assert r.error_bound==0
    assert all(contains(x,q) for x,q in zip(r.final_values,(2,F(5,2),3)))
    r=continuum_heat_robin_dev(**dict(p,left=(1,1,(0,1))));assert r.boundary_bound==1 and r.error_bound==1
    assert continuum_heat_robin_dev(**dict(p,left=(0,1,(-2,)),right=(0,1,(2,)))).error_bound==0
    with pytest.raises(ValueError):continuum_heat_robin_dev(**dict(p,left=(0,1,(-1,))))
    with pytest.raises(ValueError):continuum_heat_robin_dev(**dict(p,right=(-1,1,(4,5))))


def test_tensor_exact_manufactured():
    # v=(1+t)x(1-x)y(1-y); a_x=1+t,a_y=2; derive f independently in Bernstein controls.
    X=(0,F(1,2),0);u=tuple(tuple(x*y for y in X) for x in X);v=tuple(tuple(tuple(k*z for z in row) for row in u) for k in (1,2))
    # v_t = u; v_xx = -2(1+t)y(1-y), v_yy=-2(1+t)x(1-x).
    # (1+t)^2 controls 1,2,4; (1+t) elevated controls 1,3/2,2.
    f=tuple(tuple(tuple(u[i][j]+2*k*X[j]+4*h*X[i] for j in range(3)) for i in range(3)) for k,h in zip((1,2,4),(1,F(3,2),2)))
    a=(((1,),),((2,),));c=(((2,),),)
    r=continuum_heat_2d_residual_dev(v,a,c,f,u,((F(1,2),F(1,2)),(0,1)),1,(1,1));assert r.error_bound==0
    assert contains(r.final_values[0],F(1,8)) and contains(r.final_values[1],0)
    r=solve_continuum_heat_2d_dev(a,c,f,u,((F(1,2),F(1,2)),),1,(1,1),degrees=(2,3,3));assert r.status=='CERTIFIED' and contains(r.certificate.final_values[0],F(1,8))
    assert r.certificate==continuum_heat_2d_residual_dev(r.candidate,a,c,f,u,((F(1,2),F(1,2)),),1,(1,1))
    with pytest.raises(ValueError):continuum_heat_2d_residual_dev(v,(((0,),),),c,f,u,(),1,(1,1))
    with pytest.raises(MemoryError):solve_continuum_heat_2d_dev(a,c,f,u,(),1,(1,1),max_workspace_bytes=100)


def test_tensor_nonpolynomial_enclosure():
    import mpmath as mp
    # Initial polynomial x(1-x)y(1-y), exact separable sine heat series.
    X=(0,F(1,2),0);u=tuple(tuple(x*y for y in X) for x in X);zero=(((0,),),);one=(((1,),),)
    p=((F(1,3),F(2,5)),);r=solve_continuum_heat_2d_dev(one,one,zero,u,p,F(1,10),(1,1),degrees=(3,4,4),tolerance=F(1,10**14))
    assert r.status=='LIMIT'
    with mp.workdps(60):
        def z(x):return sum(8/(mp.pi*k)**3*mp.exp(-mp.pi**2*k*k/10)*mp.sin(mp.pi*k*x) for k in range(1,51,2))
        ref=z(mp.mpf(1)/3)*z(mp.mpf(2)/5);iv=r.certificate.final_values[0];assert mp.mpf(iv.lo)/2**iv.bits<=ref<=mp.mpf(iv.hi)/2**iv.bits


def test_piecewise_transmission():
    from certified_intervals.stage71_heat_multidim_dev import continuum_heat_piecewise_dev
    # u=2x+t on [0,1], u=x+1+t on [1,3], a=1 then 2. Both fluxes =2.
    p=dict(candidates=(((0,2),(1,3)),((2,4),(3,5))),diffusivities=(((1,),),((2,),)),sources=(((1,),),((1,),)),initials=((0,2),(2,4)),positions=(0,1,2,3),duration=1,breakpoints=(0,1,3),left=(0,1),right=(4,5))
    r=continuum_heat_piecewise_dev(**p);assert r.error_bound==0 and all(contains(iv,q) for iv,q in zip(r.final_values,(1,3,4,5)))
    with pytest.raises(ValueError,match='flux'):continuum_heat_piecewise_dev(**dict(p,diffusivities=(((1,),),((1,),))))
    with pytest.raises(ValueError,match='trace'):continuum_heat_piecewise_dev(**dict(p,candidates=(p['candidates'][0],((3,5),(4,6)))))
    r=continuum_heat_piecewise_dev(**dict(p,sources=(((0,),),((1,),)),initial_tail_bound=F(1,10)));assert r.error_bound==F(11,10)


def test_random_tensor_products():
    import random,numpy as np
    from math import comb
    rng=random.Random(9602)
    def ev(a,x):
        return sum((a[i]*np.prod([F(comb(n-1,k))*q**k*(1-q)**(n-1-k) for n,k,q in zip(a.shape,i,x)]) for i in np.ndindex(a.shape)),F(0))
    for _ in range(60):
        a,b=[np.array([F(rng.randrange(-5,6),7) for _ in range(12)],dtype=object).reshape(2,3,2) for k in range(2)]
        x=tuple(F(rng.randrange(11),10) for i in range(3));assert ev(_prod(a,b),x)==ev(a,x)*ev(b,x)


def test_spatial_variable_diffusion_and_lengths():
    # v=q(1-q)r(1-r), a_x=1+q, a_y=1+r; Lx=2,Ly=3.
    X=(0,F(1,2),0);u=tuple(tuple(x*y for y in X) for x in X)
    # ((1+q)(1-2q))'=-1-4q; similarly in r. f=(1+4q)*Y/4+(1+4r)*X/9.
    B=(1,3,5);f=(tuple(tuple(F(B[i],4)*X[j]+F(B[j],9)*X[i] for j in range(3)) for i in range(3)),)
    a=(((1,),(2,)),);c=(((1,2),),);pts=((1,F(3,2)),)
    r=solve_continuum_heat_2d_dev(a,c,f,u,pts,1,(2,3),degrees=(2,3,3));assert r.status=='CERTIFIED' and contains(r.certificate.final_values[0],F(1,16))
