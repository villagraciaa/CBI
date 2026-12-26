from fractions import Fraction as F
from math import comb
import pytest
import numpy as np
from certified_intervals.stage71_heat_3d_dev import continuum_heat_3d_residual_dev,solve_continuum_heat_3d_dev,_product

def tensor(x):return ((((F(x),),),),)
def tup(v):return tuple(tup(x) for x in v) if isinstance(v,np.ndarray) else v
def contains(iv,q):return F(iv.lo,1<<iv.bits)<=q<=F(iv.hi,1<<iv.bits)

def test_full_3d_manufactured():
    # u=(1+s) X(x) X(y) X(z), X=q(1-q). Direct analytic source,
    # physical lengths 2,3,4, diagonal coefficients 2,3,4.
    X=(0,F(1,2),0);D=(1,0,-1);L=(2,3,4);a=(2,3,4)
    u=np.array([[[x*y*z for z in X] for y in X] for x in X],dtype=object)
    v=tup(np.stack((u,2*u)))
    for c in ((0,0,0),(F(1,4),F(-1,3),F(1,2)),(F(-1,2),F(1,3),F(-1,4))):
        f=np.empty((2,3,3,3),dtype=object)
        for t,i,j,k in np.ndindex(f.shape):
            q=(i,j,k);val=sum(F(2*a[h],L[h]**2)*X[q[(h+1)%3]]*X[q[(h+2)%3]] for h in range(3))
            val-=sum(F(2*c[b],L[h]*L[g])*D[q[h]]*D[q[g]]*X[q[3-h-g]] for b,(h,g) in enumerate(((0,1),(0,2),(1,2))))
            f[t,i,j,k]=u[i,j,k]+(1+t)*val
        p=dict(diagonal=tuple(map(tensor,a)),cross=tuple(map(tensor,c)),source=tup(f),initial=tup(u),positions=((1,F(3,2),2),(0,1,1)),duration=1,lengths=L)
        cert=continuum_heat_3d_residual_dev(v,**p);assert cert.error_bound==0
        r=solve_continuum_heat_3d_dev(**p,degrees=(2,3,3,3));assert r.status=='CERTIFIED',r.certificate.error_bound
        assert contains(r.certificate.final_values[0],F(1,32));assert r.certificate.final_values[1].lo==r.certificate.final_values[1].hi==0
        assert r.certificate==continuum_heat_3d_residual_dev(r.candidate,**p)

def test_variable_3d_cross():
    # h_xy=q/4, variable cross; u=X(q)X(r)X(z). L=(1,1,1).
    X=(0,F(1,2),0);D=(1,0,-1);Q=(0,F(1,2),-1)
    u=np.array([[[x*y*z for z in X] for y in X] for x in X],dtype=object)
    f=np.array([[[2*(X[i]*X[j]+X[i]*X[k]+X[j]*X[k])-F(1,4)*(X[i]+2*Q[i])*D[j]*X[k] for k in range(3)] for j in range(3)] for i in range(3)],dtype=object)
    p=dict(diagonal=(tensor(1),)*3,cross=(((((0,),),((F(1,4),),)),),tensor(0),tensor(0)),source=(tup(f),),initial=tup(u),positions=((F(1,2),)*3,),duration=1,lengths=(1,1,1))
    assert continuum_heat_3d_residual_dev((tup(u),),**p).error_bound==0
    r=solve_continuum_heat_3d_dev(**p);assert r.status=='CERTIFIED',r.certificate.error_bound
    assert contains(r.certificate.final_values[0],F(1,64))
    with pytest.raises(ValueError,match='positive-definite'):continuum_heat_3d_residual_dev((tup(u),),**dict(p,cross=(tensor(F(9,10)),tensor(F(9,10)),tensor(F(-9,10)))))
    with pytest.raises(MemoryError):solve_continuum_heat_3d_dev(**p,max_workspace_bytes=1)
    with pytest.raises(ValueError,match='work admission'):solve_continuum_heat_3d_dev(**p,max_work=1)
    r=solve_continuum_heat_3d_dev(**dict(p,source=tensor(0)),tolerance=F(1,10**16));assert r.status=='LIMIT' and r.certificate.error_bound>0

def test_product_4d():
    import random
    rng=random.Random(98)
    def ev(a,q):
        return sum(a[i]*__import__('math').prod(comb(n-1,j)*x**j*(1-x)**(n-1-j) for n,j,x in zip(a.shape,i,q)) for i in np.ndindex(a.shape))
    for _ in range(24):
        a=np.array([F(rng.randrange(-4,5),3) for i in range(16)],dtype=object).reshape((2,)*4)
        b=np.array([F(rng.randrange(-4,5),5) for i in range(16)],dtype=object).reshape((2,)*4)
        q=tuple(F(rng.randrange(6),5) for _ in range(4));assert ev(_product(a,b),q)==ev(a,q)*ev(b,q)

def test_time_space_variable_diffusion_and_tail():
    # a_x=1+s*q; other diagonal coefficients one; stationary u=X*Y*Z.
    X=(0,F(1,2),0);D=(1,0,-1);Q=(0,F(1,2),1)
    u=np.array([[[x*y*z for z in X] for y in X] for x in X],dtype=object)
    ax=((((1,),),((1,),)),(((1,),),((2,),)))
    f=np.array([[[[(2*(1+s*Q[i])-s*D[i])*X[j]*X[k]+2*X[i]*(X[j]+X[k]) for k in range(3)] for j in range(3)] for i in range(3)] for s in range(2)],dtype=object)
    p=dict(diagonal=(ax,tensor(1),tensor(1)),cross=(tensor(0),)*3,source=tup(f),initial=tup(u),positions=((F(1,2),)*3,),duration=1,lengths=(1,1,1))
    e=F(1,1000)
    cert=continuum_heat_3d_residual_dev((tup(u),),**p,initial_tail_bound=e)
    assert cert.error_bound==cert.initial_bound==e and cert.residual_bound==0
    assert all(contains(cert.final_values[0],q) for q in (F(1,64)-e,F(1,64)+e))
    r=solve_continuum_heat_3d_dev(**p,initial_tail_bound=e,tolerance=e/2)
    assert r.status=='LIMIT' and r.certificate.error_bound>=e
    with pytest.raises(ValueError,match='Dirichlet'):continuum_heat_3d_residual_dev(tensor(1),**p)
