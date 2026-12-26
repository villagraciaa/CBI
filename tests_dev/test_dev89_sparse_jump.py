from fractions import Fraction as F
from math import comb
from decimal import Decimal,localcontext
from random import Random
import pytest
from certified_intervals import sparse_variable_jump_lindblad_enclosure_dev as solve


def test_sparse_jump_analytic():
    rng=Random(8901)
    with localcontext() as ctx:
        ctx.prec=70
        for d in (0,1,2,5,8,16):
            for weighted in (False,True):
                n=2 if d else 8
                z=[[0]*n for _ in range(n)];rho=[row[:] for row in z];rho[-1][-1]=1
                a=[F(rng.randrange(-2,3),128) for _ in range(d+1)]
                R=[F(rng.randrange(0,4),4) for _ in range(d+1)] if weighted else [F(1)]
                L=[]
                for x in a:
                    M=[row[:] for row in z];M[0][-1]=x;L.append(M)
                dr=len(R)-1;D=2*d+dr;t=F(1,64)
                ex=-t*sum(a[i]*a[j]*R[k]*F(comb(d,i)*comb(d,j)*comb(dr,k),comb(D,i+j+k)*(D+1)) for i in range(d+1) for j in range(d+1) for k in range(dr+1))
                ref=F((Decimal(ex.numerator)/Decimal(ex.denominator)).exp())
                res=solve(rho,[z]*(d+1),[L],t,dimension=n,degree=d,rate_controls=[[x] for x in R] if weighted else None,max_jumps=1,max_rational_bits=8192)
                assert res.density[-1][-1].real.lower<=ref<=res.density[-1][-1].real.upper
                assert res.density[0][0].real.lower<=1-ref<=res.density[0][0].real.upper
                assert res.truncation_bound<=F(1,10**12)


def test_sparse_jump_noncommuting():
    import numpy as np
    from scipy.integrate import solve_ivp
    rng=Random(8902)
    for case in range(12):
        d=case%3;n=2;t=F(1,16);rho=[[0,0],[0,1]]
        H=[];L=[];R=[]
        for _ in range(d+1):
            a,b=F(rng.randrange(-3,4),16),F(rng.randrange(-3,4),16)
            H.append([[a,(a,b)],[(a,-b),b]])
            L.append([[(F(rng.randrange(-3,4),16),F(rng.randrange(-3,4),16)) for j in range(n)] for i in range(n)])
            R.append([F(rng.randrange(0,4),4)])
        res=solve(rho,H,[L],t,dimension=n,degree=d,rate_controls=R,max_jumps=1,tolerance=F(1,10**10))
        mat=lambda a:np.array([[complex(float(x[0]),float(x[1])) if isinstance(x,tuple) else complex(float(x)) for x in row] for row in a])
        hn=np.array([mat(x) for x in H]);ln=np.array([mat(x) for x in L]);rn=np.array([float(x[0]) for x in R])
        def rhs(s,x):
            w=np.array([comb(d,j)*s**j*(1-s)**(d-j) for j in range(d+1)]);h=np.tensordot(w,hn,axes=1);l=np.tensordot(w,ln,axes=1);g=l.conj().T@l;x=x.reshape(n,n)
            return (float(t)*(-1j*(h@x-x@h)+(w@rn)*(l@x@l.conj().T-(g@x+x@g)/2))).ravel()
        ref=solve_ivp(rhs,(0,1),mat(rho).ravel(),method='DOP853',rtol=2e-13,atol=2e-14).y[:,-1].reshape(n,n)
        for i in range(n):
            for j in range(n):
                a=res.density[i][j];assert float(a.real.lower)-2e-12<=ref[i,j].real<=float(a.real.upper)+2e-12;assert float(a.imag.lower)-2e-12<=ref[i,j].imag<=float(a.imag.upper)+2e-12


def test_sparse_jump_controls():
    z=[[0,0],[0,0]];r=[[1,0],[0,0]];j=[[0,1],[0,0]]
    for kwargs in ({'rate_controls':[[-1]]},{'max_work':1},{'max_segments':1}):
        with pytest.raises(ValueError):solve(r,[z],[[j]],10,dimension=2,degree=0,**kwargs)
    with pytest.raises(MemoryError):solve(r,[z],[[j]],1,dimension=2,degree=0,max_workspace_bytes=10)
    with pytest.raises(ValueError,match='PSD'):solve([[2,0],[0,-1]],[z],[],1,dimension=2,degree=0)
    a=solve(r,[z],[[j]],0,dimension=2,degree=0)
    assert a.density[0][0].real.lower<=1<=a.density[0][0].real.upper
