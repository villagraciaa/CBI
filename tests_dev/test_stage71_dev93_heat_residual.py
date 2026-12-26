from fractions import Fraction as F
from math import comb
from random import Random
import pytest
from certified_intervals.stage71_heat_residual_dev import continuum_heat_residual_dev


def test_manufactured_variable_diffusion():
    # u(s,q)=s+q^2, a=1+q, f=-1-4q, T=L=1.
    r=continuum_heat_residual_dev([[0,0,1],[1,1,2]],[[1,2]],[[-1,-5]],[0,0,1],[0,F(1,3),1],1,1,left=[0,1],right=[1,2])
    assert r.error_bound==r.integrated_residual_bound==0
    for x,z in zip([0,F(1,3),1],r.final_values):assert z.lower<=1+x*x<=z.upper
    # Nonconstant physical time boundary, arbitrary lengths/time, exact solution.
    r=continuum_heat_residual_dev([[0,0,1],[1,1,2]],[[1,2]],[[F(1,2)-F(2,9),F(1,2)-F(6,9)]],[0,0,1],[F(3,2)],2,3,left=[0,1],right=[1,2])
    assert r.error_bound==0


def test_nonzero_residual_and_initial_tail():
    r=continuum_heat_residual_dev([[0,0,0],[0,F(1,2),0]],[[1]],[[0]],[0],[0,F(1,2),1],1,1,left=[0],right=[0],initial_tail_bound=F(1,100))
    assert r.error_bound>=F(1,4)+F(1,100)
    assert r.final_values[1].lower<=0<=r.final_values[1].upper
    assert r.final_values[0].lower==r.final_values[0].upper==0
    r=continuum_heat_residual_dev([[2],[3]],[[1,2],[2,3]],[[1]],[2],[0,F(1,2),1],1,1,boundary='neumann')
    assert r.error_bound==0
    with pytest.raises(ValueError):continuum_heat_residual_dev([[0,1]],[[1]],[[0]],[0,1],[],1,1,boundary='neumann')
    with pytest.raises(ValueError):continuum_heat_residual_dev([[0]],[[0]],[[0]],[0],[],1,1,left=[0],right=[0])
    with pytest.raises(ValueError):continuum_heat_residual_dev([[0]],[[1]],[[0]],[0],[],1,1,left=[1],right=[0])
    with pytest.raises(MemoryError):continuum_heat_residual_dev([[0]],[[1]],[[0]],[0],[],1,1,left=[0],right=[0],max_workspace_bytes=1)


def power(a):
    n,m=len(a)-1,len(a[0])-1
    return {(k,l):sum((F(a[i][j])*comb(n,i)*comb(n-i,k-i)*(-1)**(k-i)*comb(m,j)*comb(m-j,l-j)*(-1)**(l-j) for i in range(k+1) for j in range(l+1)),F(0)) for k in range(n+1) for l in range(m+1)}


def evaluate(p,s,x,dt=0,dx=0):
    return sum((v*(i if dt else 1)*(j if dx==1 else j*(j-1) if dx==2 else 1)*s**(i-dt)*x**(j-dx) for (i,j),v in p.items() if i>=dt and j>=dx),F(0))


def test_exact_residual_random_polynomials():
    rng=Random(936)
    for trial in range(30):
        def controls(n,m,positive=False):return [[F(rng.randrange(1 if positive else -5,6),rng.randrange(1,5)) for _ in range(m+1)] for _ in range(n+1)]
        v=controls(rng.randrange(4),rng.randrange(4));a=controls(rng.randrange(4),rng.randrange(4),True);f=controls(rng.randrange(4),rng.randrange(4))
        T,L=F(3,2),F(5,3)
        r=continuum_heat_residual_dev(v,a,f,v[0],[],T,L,left=[row[0] for row in v],right=[row[-1] for row in v])
        V,A,S,R=map(power,(v,a,f,r.residual_controls))
        for s,x in [(F(0),F(0)),(F(1,3),F(2,5)),(F(1),F(1)),(F(3,7),F(5,6))]:
            exact=evaluate(V,s,x,dt=1)-T/L**2*(evaluate(A,s,x,dx=1)*evaluate(V,s,x,dx=1)+evaluate(A,s,x)*evaluate(V,s,x,dx=2))-T*evaluate(S,s,x)
            assert evaluate(R,s,x)==exact
