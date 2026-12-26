from fractions import Fraction as F
import pytest
from certified_intervals.stage71_heat_transmission_dev import solve_continuum_heat_robin_dev,solve_continuum_heat_piecewise_dev
from certified_intervals.stage71_heat_multidim_dev import continuum_heat_robin_dev,continuum_heat_piecewise_dev

def contains(iv,q):return F(iv.lo,1<<iv.bits)<=q<=F(iv.hi,1<<iv.bits)

def test_robin_manufactured():
    # u=1+x+t; a=2; mixed and pure flux variants.
    for le,ri in [((1,1,(-1,0)),(1,1,(4,5))),((0,1,(-2,)),(0,1,(2,))),((2,0,(2,4)),(1,3,(8,9))),((3,1,(1,4)),(4,1,(10,14)))]:
        p=dict(diffusivity=((2,),),source=((1,),),initial=(1,2),positions=(0,F(1,2),1),duration=1,length=1,left=le,right=ri)
        r=solve_continuum_heat_robin_dev(**p,time_degree=2,space_degree=4)
        assert r.status=='CERTIFIED',r.certificate.error_bound
        assert r.certificate.boundary_bound==0 and r.certificate.initial_bound==0
        assert r.certificate==continuum_heat_robin_dev(r.candidates[0],**p)
        assert all(contains(x,q) for x,q in zip(r.certificate.final_values,(2,F(5,2),3)))

def test_piecewise_manufactured():
    # u=2x+t on [0,1], u=x+1+t on [1,3], a=1 and 2.
    p=dict(diffusivities=(((1,),),((2,),)),sources=(((1,),),((1,),)),initials=((0,2),(2,4)),positions=(0,1,2,3),duration=1,breakpoints=(0,1,3),left=(0,1),right=(4,5))
    r=solve_continuum_heat_piecewise_dev(**p,time_degree=2,space_degree=4)
    assert r.status=='CERTIFIED',r.certificate.error_bound
    assert r.certificate==continuum_heat_piecewise_dev(r.candidates,**p)
    assert all(contains(x,q) for x,q in zip(r.certificate.final_values,(1,3,4,5)))
    with pytest.raises(ValueError,match='interface'):solve_continuum_heat_piecewise_dev(**dict(p,initials=((0,2),(2,5))))

def test_random_transmission_and_controls():
    import random
    rng=random.Random(9701)
    for i in range(24):
        C=rng.randint(1,4);lengths=[rng.randint(1,3) for _ in range(C)];a=[rng.randint(1,5) for _ in range(C)];s=rng.randint(-3,3);q=rng.randint(-3,3);x=[0];v=[F(rng.randint(-3,3))]
        for L,k in zip(lengths,a):x.append(x[-1]+L);v.append(v[-1]+F(q*L,k))
        p=dict(diffusivities=tuple(((k,),) for k in a),sources=tuple(((s,),) for _ in a),initials=tuple(zip(v,v[1:])),positions=tuple(x),duration=1,breakpoints=tuple(x),left=(v[0],v[0]+s),right=(v[-1],v[-1]+s))
        r=solve_continuum_heat_piecewise_dev(**p,time_degree=1,space_degree=3,max_cycles=30)
        assert r.status=='CERTIFIED',r.certificate.error_bound
        assert all(contains(iv,z+s) for iv,z in zip(r.certificate.final_values,v))
    with pytest.raises(ValueError,match='time-varying'):solve_continuum_heat_robin_dev(((1,),(2,)),((0,),),(0,),(),1,1,left=(1,0,(0,)),right=(1,0,(0,)))
    with pytest.raises(MemoryError):solve_continuum_heat_robin_dev(((1,),),((0,),),(0,),(),1,1,left=(1,0,(0,)),right=(1,0,(0,)),max_workspace_bytes=100)

def test_nonpolynomial_limit_and_variable_interior():
    # Interior varies in time, endpoints fixed; constant u is exact.
    p=dict(diffusivity=((1,2,1),(1,4,1)),source=((0,),),initial=(3,),positions=(F(1,2),),duration=1,length=1,left=(1,1,(3,)),right=(1,1,(3,)))
    r=solve_continuum_heat_robin_dev(**p,time_degree=2,space_degree=3)
    assert r.status=='CERTIFIED' and contains(r.certificate.final_values[0],3)
    p=dict(diffusivity=((1,),),source=((0,),),initial=(0,F(1,2),0),positions=(F(1,2),),duration=F(1,10),length=1,left=(1,0,(0,)),right=(1,0,(0,)))
    r=solve_continuum_heat_robin_dev(**p,time_degree=2,space_degree=3,tolerance=F(1,10**14))
    assert r.status=='LIMIT' and r.certificate.error_bound>0
    assert r.certificate==continuum_heat_robin_dev(r.candidates[0],**p)

def test_mixed_diffusion():
    from certified_intervals.stage71_heat_tensor_dev import continuum_heat_tensor_residual_dev,solve_continuum_heat_tensor_dev
    # u=q(1-q)r(1-r), unequal lengths; constant cross and variable cross.
    X=(0,F(1,2),0);D=(1,0,-1);u=tuple(tuple(x*y for y in X) for x in X);v=(u,)
    for b in (F(-1,2),F(0),F(1,3)):
        # a_x=2,a_y=3; Lx=2,Ly=3; source=Y+2/3 X - b/3 X'Y'.
        f=(tuple(tuple(X[j]+F(2,3)*X[i]-b*D[i]*D[j]/3 for j in range(3)) for i in range(3)),)
        p=dict(ax=(((2,),),),ay=(((3,),),),axy=(((b,),),),source=f,initial=u,positions=((1,F(3,2)),),duration=1,lengths=(2,3))
        cert=continuum_heat_tensor_residual_dev(v,**p);assert cert.error_bound==0
        r=solve_continuum_heat_tensor_dev(**p,degrees=(2,3,3));assert r.status=='CERTIFIED',r.certificate.error_bound
        assert contains(r.certificate.final_values[0],F(1,16));assert r.certificate==continuum_heat_tensor_residual_dev(r.candidate,**p)
        with pytest.raises(ValueError,match='positive-definite'):continuum_heat_tensor_residual_dev(v,**dict(p,axy=(((3,),),)))
    # axy=b*q, q(1-2q) has controls (0,1/2,-1), and Hq*r derivative contributes b*X*D.
    b=F(1,2);Q=(0,F(1,2),-1)
    f=(tuple(tuple(X[j]+F(2,3)*X[i]-b*(X[i]+2*Q[i])*D[j]/6 for j in range(3)) for i in range(3)),)
    p=dict(ax=(((2,),),),ay=(((3,),),),axy=(((0,),(b,)),),source=f,initial=u,positions=((1,F(3,2)),),duration=1,lengths=(2,3))
    assert continuum_heat_tensor_residual_dev(v,**p).error_bound==0
    r=solve_continuum_heat_tensor_dev(**p,degrees=(2,3,3));assert r.status=='CERTIFIED' and contains(r.certificate.final_values[0],F(1,16))

def test_rmm_diis_residual_rank_recovery():
    # This was a deferred script-only fixture, so pytest previously collected
    # zero cases. Reproduce its failing pencil and demand unchanged tolerances.
    import numpy as np
    from certified_intervals import solve_electronic_eigen_dev
    n=12;s=1+np.arange(n)/n;H=np.diag(s*np.arange(1,n+1.));H+=.05*(np.eye(n,k=1)+np.eye(n,k=-1))
    exact=np.linalg.eigvalsh(H/np.sqrt(s[:,None]*s[None,:]))[:2]
    x0=np.random.default_rng(59).normal(size=(n,2))+0j
    for method in ('davidson','jacobi_davidson','rmm_diis'):
        r=solve_electronic_eigen_dev(lambda z:H@z,lambda z:s[:,None]*z,x0,H.diagonal(),s_diagonal=s,k=2,method=method,max_basis=10,maxiter=500,rtol=1e-8)
        X=r.local_vectors;hx=H@X;sx=s[:,None]*X
        assert r.converged and not r.verification_certified
        assert np.all(np.linalg.norm(hx-sx*r.values,axis=0)<=1e-12+1e-8*(np.linalg.norm(hx,axis=0)+abs(r.values)*np.linalg.norm(sx,axis=0)))
        assert np.max(abs(r.values-exact))<1e-6
