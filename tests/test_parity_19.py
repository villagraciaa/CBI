from fractions import Fraction
import math

from certified_intervals import Interval, ComplexBall, Matrix, Series
from certified_intervals.fast_matrix import (
    matmul_classical_int, matmul_blocked_int, matmul_waksman_int,
    matmul_strassen_int, matmul_int,
)


def _contains_zero(iv):
    return iv.lo <= 0 <= iv.hi


def test_version_current():
    import certified_intervals as c
    assert c.__version__ == '1.1.0'


def test_newton_inverse_one_plus_x_exact_coefficients():
    n=128
    f=Series([1,1]+[0]*(n-2),length=n,bits=128)
    q=f.inverse()
    for k in range(n):
        assert q[k].contains(1 if k%2==0 else -1)


def test_newton_inverse_product_identity():
    n=160
    a=[Fraction(1,1)]+[Fraction((7*k)%17-8,101) for k in range(1,n)]
    f=Series(a,length=n,bits=128)
    q=f.inverse()
    p=f*q
    assert p[0].contains(1)
    assert all(_contains_zero(p[k]) for k in range(1,n))


def test_newton_exp_x_factorials():
    n=96
    f=Series([0,1]+[0]*(n-2),length=n,bits=128)
    e=f.exp()
    for k in range(n):
        assert e[k].contains(Fraction(1,math.factorial(k)))


def test_newton_log_one_plus_x():
    n=96
    f=Series([1,1]+[0]*(n-2),length=n,bits=128)
    l=f.log()
    assert l[0].contains(0)
    for k in range(1,n):
        exact=Fraction(1 if k%2 else -1,k)
        assert l[k].contains(exact)


def test_newton_sqrt_identity():
    n=192
    f=Series([1,1]+[0]*(n-2),length=n,bits=128)
    s=f.sqrt()
    p=s*s
    for k in range(n):
        target=1 if k in (0,1) else 0
        assert p[k].contains(target)


def test_newton_rsqrt_identity():
    n=192
    f=Series([1,1]+[0]*(n-2),length=n,bits=128)
    r=f.rsqrt()
    p=(r*r)*f
    assert p[0].contains(1)
    assert all(_contains_zero(p[k]) for k in range(1,n))


def test_complex_series_exp_keeps_certified_recurrence_path():
    n=40
    f=Series([ComplexBall.point(0,0,96),ComplexBall.point(1,1,96)]+[0]*(n-2),length=n,bits=96,complex_=True)
    a=f.exp(method='auto'); b=f.exp(method='recurrence')
    for x,y in zip(a.coeffs,b.coeffs):
        assert (x.real.lo,x.real.hi,x.imag.lo,x.imag.hi)==(y.real.lo,y.real.hi,y.imag.lo,y.imag.hi)


def test_blocked_and_waksman_match_classical():
    n=15
    A=[[((1<<300)+(i*17+j*5+1))*(-1 if (i+j)&1 else 1) for j in range(n)] for i in range(n)]
    B=[[((1<<299)+(i*11+j*7+1))*(-1 if (i*2+j)&1 else 1) for j in range(n)] for i in range(n)]
    ref=matmul_classical_int(A,B)
    assert matmul_blocked_int(A,B,block=5)==ref
    assert matmul_waksman_int(A,B)==ref


def test_strassen_and_auto_match_classical():
    n=64
    A=[[((i*17+j*7)%101)-50 for j in range(n)] for i in range(n)]
    B=[[((i*11+j*13)%97)-48 for j in range(n)] for i in range(n)]
    ref=matmul_classical_int(A,B)
    assert matmul_strassen_int(A,B,threshold=16)==ref
    assert matmul_int(A,B)==ref


def _diag_dom_matrix(n,bits=128):
    return Matrix([[n+5 if i==j else Fraction(((i*3+j*5)%7)-3,20) for j in range(n)] for i in range(n)],bits=bits)


def test_recursive_solve_residual_contains_rhs():
    n=16; A=_diag_dom_matrix(n); b=[Fraction(i+1,7) for i in range(n)]
    x=A.solve_recursive(b,cutoff=4)
    X=Matrix([[v] for v in x],bits=128)
    r=A@X
    assert all(r[i,0].contains(b[i]) for i in range(n))


def test_recursive_inverse_contains_identity_product():
    n=12; A=_diag_dom_matrix(n)
    X=A.inverse_recursive(cutoff=4)
    P=A@X
    for i in range(n):
        for j in range(n):
            assert P[i,j].contains(1 if i==j else 0)


def test_fast_solve_neumann_certificate_and_interval_family():
    A=Matrix([[Interval.bounds('3.999999','4.000001',128),1],[2,3]],bits=128)
    b=[1,2]
    x,cert=A.solve_fast(b,return_certificate=True)
    assert cert['gamma'] < 1
    X=Matrix([[x[0]],[x[1]]],bits=128)
    AX=A@X
    assert AX[0,0].contains(1) and AX[1,0].contains(2)


def test_solve_auto_large_matches_certified_residual():
    n=32; A=_diag_dom_matrix(n); b=[Fraction(i+1,11) for i in range(n)]
    x=A.solve_auto(b)
    AX=A@Matrix([[v] for v in x],bits=128)
    assert all(AX[i,0].contains(b[i]) for i in range(n))
