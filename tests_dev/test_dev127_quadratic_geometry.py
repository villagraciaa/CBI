from fractions import Fraction as F
from dataclasses import replace
from math import comb
import random
import pytest
from certified_intervals import (certify_quadratic_geometry_heat_dev as cert,
    verify_quadratic_geometry_heat_dev as verify)


def bern(p):
    # Independent monomial-to-Bernstein conversion.
    n=max((i for i,j in p),default=0);m=max((j for i,j in p),default=0)
    return tuple(tuple(sum((c*F(comb(k,i),comb(n,i))*F(comb(l,j),comb(m,j))
        for (i,j),c in p.items() if i<=k and j<=l),F(0))
        for l in range(m+1)) for k in range(n+1))


def deriv(p,axis):
    return {((i-1,j) if axis==0 else (i,j-1)):c*(i if axis==0 else j)
            for (i,j),c in p.items() if (i if axis==0 else j)>0}


def add(*terms):
    out={}
    for k,p in terms:
        for ij,v in p.items():out[ij]=out.get(ij,F(0))+k*v
    return out


def mul(a,b):
    out={}
    for (i,j),v in a.items():
        for (k,l),w in b.items():out[i+k,j+l]=out.get((i+k,j+l),F(0))+v*w
    return out


def ev(p,t,q):return sum((v*t**i*q**j for (i,j),v in p.items()),F(0))


def fixture(n,z0,seed):
    r=random.Random(seed);T=F(3,2);z1=F(9);D=z1-z0
    Q=tuple(tuple(F(1) if i==j else F(1,4) for j in range(n)) for i in range(n))
    c=tuple(F(i,3) for i in range(n))
    v={(i,j):F(r.randint(-5,5),7) for i in range(3) for j in range(4)}
    a={(0,0):F(2),(0,1):F(1,3),(1,0):F(1,5),(1,1):F(1,7)}
    # Independently expand the physical operator: 4 z (a v_qq+a_q v_q)/D² + 2 n a v_q/D.
    vq=deriv(v,1); z={(0,0):z0,(0,1):D}
    op=add((F(4,D**2),mul(z,mul(a,deriv(vq,1)))),
           (F(4,D**2),mul(z,mul(deriv(a,1),vq))),
           (F(2*n,D),mul(a,vq)))
    f=add((1/T,deriv(v,0)),(-1,op)); V=bern(v)
    pos=tuple((c[0]+d,*c[1:]) for d in ((0,1,2,3) if z0==0 else (1,2,3)))
    kw=dict(outer_boundary=tuple(row[-1] for row in V),inner_boundary=None if z0==0 else tuple(row[0] for row in V))
    return (V,bern(a),bern(f),V[0],pos,T,Q,c,z0,z1),kw,v


def test_exact_manufactured_geometry():
    for n in (1,2,3,8):
        for z0 in (F(0),F(1)):
            for seed in range(6):
                args,kw,v=fixture(n,z0,seed);r=cert(*args,**kw)
                assert r.error_bound==0 and verify(r,*args,**kw)
                assert all(x==0 for row in r.residual_controls for x in row)
                for x,u in zip(args[4],r.final_values):
                    q=((x[0]-args[7][0])**2-z0)/(args[9]-z0)
                    assert u.contains(ev(v,1,q))


def test_nonzero_residual_and_center():
    # v=0, f=1+t/T; uniform initial error 1/4. Exact integrated residual 3T/2.
    args=(((0,),),((1,),),((1,),(2,)),(F(1,4),0),((0,0),(1,0),(2,0)),F(2),((1,0),(0,1)),(0,0),0,4)
    r=cert(*args,outer_boundary=(0,));assert r.initial_error_bound==F(1,4)
    assert r.integrated_residual_bound==3 and r.error_bound==F(13,4)
    assert r.final_values[0].contains(F(13,4)) and r.final_values[0].contains(-F(13,4))
    assert r.final_values[2].contains(0) and not r.final_values[2].contains(1)
    assert verify(r,*args,outer_boundary=(0,))
    assert not verify(replace(r,error_bound=F(0)),*args,outer_boundary=(0,))


def test_rejections():
    args,kw,_=fixture(2,F(1),42)
    for idx,bad in [(6,((1,2),(2,1))),(6,((1,1),(0,1))),(4,((0,0),)),(8,9),(1,((0,),)),(0,tuple((0,)*10 for _ in range(2)))]:
        a=list(args);a[idx]=bad
        with pytest.raises((ValueError,TypeError)):cert(*a,**kw)
    for extras in ({'inner_boundary':None},{'outer_boundary':(999,)},{'max_work':1},{'max_workspace_bytes':1},{'bits':16}):
        with pytest.raises((ValueError,MemoryError)):cert(*args,**{**kw,**extras})
    args,kw,_=fixture(2,F(0),42)
    with pytest.raises(ValueError):cert(*args,**{**kw,'inner_boundary':(0,)})


def test_cartesian_chain_rule():
    # Independently evaluate physical flux divergence on a rotated ellipsoid.
    # Q=[[1,1/4],[1/4,1]], inverse exactly [[16,-4],[-4,16]]/15.
    Q=((F(1),F(1,4)),(F(1,4),F(1)))
    I=((F(16,15),F(-4,15)),(F(-4,15),F(16,15)))
    for z0 in (F(0),F(1)):
        for seed in range(6):
            args,kw,v=fixture(2,z0,seed);D=args[9]-z0;T=args[5]
            a={(0,0):F(2),(0,1):F(1,3),(1,0):F(1,5),(1,1):F(1,7)}
            for y in ((F(1),F(1)),(F(1),F(-1)),(F(2),F(1,2)),(F(0),F(2))):
                z=sum(Q[i][j]*y[i]*y[j] for i in range(2) for j in range(2));q=(z-z0)/D
                assert 0<=q<=1
                g=[2*sum(Q[i][j]*y[j] for j in range(2))/D for i in range(2)]
                for t in (F(0),F(1,3),F(1)):
                    av=ev(a,t,q);aq=ev(deriv(a,1),t,q);vq=ev(deriv(v,1),t,q);vqq=ev(deriv(deriv(v,1),1),t,q)
                    lap=sum(I[i][j]*(av*(vqq*g[i]*g[j]+2*vq*Q[i][j]/D)+aq*vq*g[i]*g[j]) for i in range(2) for j in range(2))
                    f=args[2]; nt=len(f)-1; nq=len(f[0])-1
                    fv=sum(c*comb(nt,i)*t**i*(1-t)**(nt-i)*comb(nq,j)*q**j*(1-q)**(nq-j) for i,row in enumerate(f) for j,c in enumerate(row))
                    assert ev(deriv(v,0),t,q)==T*(lap+fv)
                pos=tuple(args[7][i]+y[i] for i in range(2)); b=list(args);b[4]=(pos,)
                result=cert(*b,**kw);assert result.final_values[0].contains(ev(v,1,q))
