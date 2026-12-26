from fractions import Fraction
import random

from certified_intervals import Interval, ComplexBall, Polynomial, Series, Matrix
from certified_intervals.fast_convolution import (
    convolution_schoolbook, convolution_karatsuba, convolution_toom3,
    convolution_kronecker, convolution_ntt, convolution_exact,
    convolution_method,
)
from certified_intervals.fast_matrix import matmul_classical_int, matmul_strassen_int


def test_all_exact_convolution_engines_agree():
    rnd=random.Random(1801)
    a=[rnd.randint(-(1<<35),(1<<35)) for _ in range(83)]
    b=[rnd.randint(-(1<<35),(1<<35)) for _ in range(71)]
    ref=convolution_schoolbook(a,b)
    assert convolution_karatsuba(a,b)==ref
    assert convolution_toom3(a,b)==ref
    assert convolution_kronecker(a,b)==ref
    assert convolution_ntt(a,b)==ref
    assert convolution_exact(a,b,method='auto')==ref


def test_dispatch_exposes_all_asymptotic_families():
    assert convolution_method([1]*10,[2]*10)=='schoolbook'
    assert convolution_method([(1<<32)-1]*64,[(1<<31)+1]*64)=='kronecker'
    assert convolution_method([(1<<127)-1]*1024,[(1<<126)+1]*1024)=='toom3'
    assert convolution_method([(1<<30)-1]*16384,[(1<<29)+1]*16384)=='ntt'


def test_polynomial_exact_dyadic_fast_path_is_exactly_certified():
    bits=96; n=96
    a=[Fraction((i*17)%29-14,128) for i in range(n)]
    b=[Fraction((i*11)%31-15,256) for i in range(n)]
    p=Polynomial(a,bits=bits); q=Polynomial(b,bits=bits); r=p*q
    exact=[Fraction(0) for _ in range(2*n-1)]
    for i,x in enumerate(a):
        for j,y in enumerate(b): exact[i+j]+=x*y
    for iv,x in zip(r.coeffs,exact):
        assert iv.lower <= x <= iv.upper


def test_polynomial_nondyadic_midradius_fast_path_contains_exact_product():
    bits=96; n=80
    a=[Fraction((i*19)%37-18,97) for i in range(n)]
    b=[Fraction((i*23)%41-20,89) for i in range(n)]
    p=Polynomial(a,bits=bits); q=Polynomial(b,bits=bits); r=p*q
    exact=[Fraction(0) for _ in range(2*n-1)]
    for i,x in enumerate(a):
        for j,y in enumerate(b): exact[i+j]+=x*y
    for iv,x in zip(r.coeffs,exact):
        assert iv.lower <= x <= iv.upper


def test_series_nondyadic_midradius_fast_path_contains_exact_truncation():
    bits=96; n=80
    a=[Fraction((i*7)%23-11,83) for i in range(n)]
    b=[Fraction((i*13)%29-14,79) for i in range(n)]
    s=Series(a,length=n,bits=bits); t=Series(b,length=n,bits=bits); u=s*t
    exact=[Fraction(0) for _ in range(n)]
    for i,x in enumerate(a):
        for j,y in enumerate(b[:n-i]): exact[i+j]+=x*y
    for iv,x in zip(u.coeffs,exact):
        assert iv.lower <= x <= iv.upper


def test_complex_exact_polynomial_gaussian_convolution_contains_exact():
    bits=96; n=72
    a=[complex((i%7)-3,(i%5)-2) for i in range(n)]
    b=[complex((i%11)-5,(i%3)-1) for i in range(n)]
    p=Polynomial(a,bits=bits,complex_=True); q=Polynomial(b,bits=bits,complex_=True); r=p*q
    exact=[0j for _ in range(2*n-1)]
    for i,x in enumerate(a):
        for j,y in enumerate(b): exact[i+j]+=x*y
    for z,x in zip(r.coeffs,exact):
        assert z.real.contains(Fraction(int(x.real)))
        assert z.imag.contains(Fraction(int(x.imag)))


def test_raw_strassen_matches_exact_classical_product():
    rnd=random.Random(1802); n=64
    A=[[rnd.randint(-1000,1000) for _ in range(n)] for _ in range(n)]
    B=[[rnd.randint(-1000,1000) for _ in range(n)] for _ in range(n)]
    assert matmul_strassen_int(A,B,threshold=24)==matmul_classical_int(A,B)


def test_matrix_exact_dyadic_raw_kernel_contains_exact_rationals():
    bits=96; n=20
    A0=[[Fraction(((i*7+j*5)%17)-8,64) for j in range(n)] for i in range(n)]
    B0=[[Fraction(((i*11+j*3)%19)-9,128) for j in range(n)] for i in range(n)]
    A=Matrix(A0,bits=bits); B=Matrix(B0,bits=bits); C=A@B
    for i in (0,7,19):
        for j in (0,9,19):
            x=sum(A0[i][k]*B0[k][j] for k in range(n))
            assert C[i,j].lower <= x <= C[i,j].upper

def test_complex_nondyadic_midradius_fast_path_contains_exact_product():
    bits=96; n=72
    ar=[Fraction((i*7)%23-11,97) for i in range(n)]
    ai=[Fraction((i*5)%19-9,89) for i in range(n)]
    br=[Fraction((i*11)%29-14,83) for i in range(n)]
    bi=[Fraction((i*13)%31-15,79) for i in range(n)]
    p=Polynomial([ComplexBall.point(x,y,bits) for x,y in zip(ar,ai)],bits=bits,complex_=True)
    q=Polynomial([ComplexBall.point(x,y,bits) for x,y in zip(br,bi)],bits=bits,complex_=True)
    r=p*q
    for k in (0,17,n-1,n+28,2*n-2):
        re=Fraction(0); im=Fraction(0)
        for i in range(max(0,k-n+1),min(n-1,k)+1):
            j=k-i
            re += ar[i]*br[j]-ai[i]*bi[j]
            im += ar[i]*bi[j]+ai[i]*br[j]
        assert r[k].real.lower <= re <= r[k].real.upper
        assert r[k].imag.lower <= im <= r[k].imag.upper
