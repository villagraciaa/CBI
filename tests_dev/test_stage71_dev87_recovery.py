from fractions import Fraction as F
from math import comb
from decimal import Decimal,localcontext
from random import Random
import pytest
from certified_intervals import variable_jump_lindblad_enclosure_dev,polynomial_lindblad_enclosure_dev

Z=((0,0),(0,0));E=((0,0),(0,1))
def jump(a):return ((0,a),(0,0))
def test_variable_jump_exact_analytic():
    rng=Random(8701)
    with localcontext() as ctx:
        ctx.prec=70
        for d in (0,1,2,3,5):
            for weighted in (False,True):
                a=[F(rng.randrange(-2,3),8) for _ in range(d+1)]
                r=[F(rng.randrange(1,4),4) for _ in range(d+1)] if weighted else [F(1)]
                dr=len(r)-1;D=2*d+dr;t=F(1,32)
                exponent=-t*sum(a[i]*a[j]*r[k]*F(comb(d,i)*comb(d,j)*comb(dr,k),comb(D,i+j+k)*(D+1)) for i in range(d+1) for j in range(d+1) for k in range(dr+1))
                expected=F((Decimal(exponent.numerator)/Decimal(exponent.denominator)).exp())
                result=variable_jump_lindblad_enclosure_dev(E,[Z]*(d+1),[[jump(x) for x in a]],t,dimension=2,degree=d,rate_controls=[[x] for x in r] if weighted else None)
                assert result.density[1][1].real.lower<=expected<=result.density[1][1].real.upper
                assert result.density[0][0].real.lower<=1-expected<=result.density[0][0].real.upper
                assert result.truncation_bound<=F(1,10**12)

def test_variable_jump_noncommuting():
    import numpy as np
    from scipy.integrate import solve_ivp
    rng=Random(8702)
    for case in range(6):
        d=1+case%2;t=F(1,32)
        def z():return F(rng.randrange(-2,3),8),F(rng.randrange(-2,3),8)
        H=[];L=[];R=[]
        for i in range(d+1):
            a,b=z();H.append(((a,(a,b)),((a,-b),b)))
            L.append(tuple(tuple(z() for j in range(2)) for i in range(2)))
            R.append([F(rng.randrange(0,4),4)])
        result=variable_jump_lindblad_enclosure_dev(E,H,[L],t,dimension=2,degree=d,rate_controls=R,tolerance=F(1,10**10))
        mat=lambda a:np.array([[complex(float(x[0]),float(x[1])) if isinstance(x,tuple) else complex(float(x)) for x in row] for row in a])
        hn=np.array([mat(x) for x in H]);ln=np.array([mat(x) for x in L]);rn=np.array([float(x[0]) for x in R])
        def rhs(s,x):
            w=np.array([comb(d,j)*s**j*(1-s)**(d-j) for j in range(d+1)]);h=np.tensordot(w,hn,axes=1);l=np.tensordot(w,ln,axes=1);g=l.conj().T@l;x=x.reshape(2,2)
            return (float(t)*(-1j*(h@x-x@h)+(w@rn)*(l@x@l.conj().T-(g@x+x@g)/2))).ravel()
        ref=solve_ivp(rhs,(0,1),mat(E).ravel(),method='DOP853',rtol=2e-13,atol=2e-14).y[:,-1].reshape(2,2)
        for i in range(2):
            for j in range(2):
                a=result.density[i][j];assert float(a.real.lower)-2e-12<=ref[i,j].real<=float(a.real.upper)+2e-12;assert float(a.imag.lower)-2e-12<=ref[i,j].imag<=float(a.imag.upper)+2e-12

def test_physical_and_resource_controls():
    with pytest.raises(ValueError,match='nonnegative'):variable_jump_lindblad_enclosure_dev(E,[Z],[[jump(1)]],1,dimension=2,degree=0,rate_controls=[[-1]])
    with pytest.raises(ValueError,match='nonnegative'):polynomial_lindblad_enclosure_dev(E,[Z],[jump(1)],[[-1]],1,dimension=2,degree=0)
    with pytest.raises(ValueError,match='work'):variable_jump_lindblad_enclosure_dev(E,[Z],[[jump(1)]],1,dimension=2,degree=0,max_work=1)
    with pytest.raises(MemoryError):variable_jump_lindblad_enclosure_dev(E,[Z],[[jump(1)]],1,dimension=2,degree=0,max_workspace_bytes=100)
    with pytest.raises(ValueError,match='jump count'):variable_jump_lindblad_enclosure_dev(E,[Z],[[jump(1)]]*2,1,dimension=2,degree=0,max_jumps=1)
    a=variable_jump_lindblad_enclosure_dev(E,[Z],[[jump(1)]],F(1,8),dimension=2,degree=0)
    b=polynomial_lindblad_enclosure_dev(E,[Z],[jump(1)],[[1]],F(1,8),dimension=2,degree=0)
    assert a==b

def test_hardware_receipt_classifier(tmp_path):
    import json
    from tools.run_stage71_hardware_dev import classify
    entry={'nodeid':'tests_dev/x.py::test_a','mode':'mpi'}
    assert classify(tmp_path,entry,2,'x',0)=='MISSING_RECEIPT'
    for rank in range(2):
        receipt={'rank':rank,'size':2,'mode':'mpi','nonce':'x','exitstatus':0,'reports':[{'nodeid':entry['nodeid'],'phase':phase,'outcome':'passed'} for phase in ('setup','call','teardown')]}
        (tmp_path/f'rank_{rank}.json').write_text(json.dumps(receipt))
    assert classify(tmp_path,entry,2,'x',0)=='PASS'
    receipt['reports'][1]['outcome']='skipped';(tmp_path/'rank_1.json').write_text(json.dumps(receipt))
    assert classify(tmp_path,entry,2,'x',0)=='SKIP'
    assert classify(tmp_path,entry,2,'y',0)=='INVALID_RECEIPT'
    assert classify(tmp_path,entry,2,'x',-9,True)=='TIMEOUT'
    assert classify(tmp_path,entry,2,'x',1)=='FAIL'
