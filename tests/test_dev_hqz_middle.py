from fractions import Fraction
import random

from certified_intervals import Series
from certified_intervals.fast_convolution import (
    convolution_middle_hqz,
    convolution_window_schoolbook,
)


def test_hqz_middle_exact_randomized_shapes():
    rng=random.Random(20261114)
    for n in list(range(1,65)) + [73,96,127,128,129,192,256]:
        for _ in range(3):
            y=[rng.randrange(-10_000,10_001) for _ in range(n)]
            z=[rng.randrange(-10_000,10_001) for _ in range(2*n-1)]
            assert convolution_middle_hqz(y,z) == convolution_window_schoolbook(y,z,n-1,2*n-1)


def test_hqz_newton_inverse_certified_identity():
    n=512
    f=Series([1]+[Fraction((7*k)%17-8,101) for k in range(1,n)],length=n,bits=128)
    q=f.inverse(method='newton')
    p=f*q
    for k in (0,1,2,7,31,63,127,255,511):
        assert p[k].contains(1 if k==0 else 0)


def test_partial_final_doubling_fallbacks():
    n=193
    f=Series([1]+[Fraction((7*k)%17-8,101) for k in range(1,n)],length=n,bits=112)
    inv=f.inverse(method='newton')
    pinv=f*inv
    for k in (0,1,63,127,192):
        assert pinv[k].contains(1 if k==0 else 0)

    earg=Series([0]+[Fraction((3*k)%11-5,211) for k in range(1,n)],length=n,bits=112)
    e=earg.exp(method='newton')
    # Differential identity e' = f' e over selected coefficients.
    lhs=e.derivative()
    rhs=earg.derivative()*e
    for k in (0,1,31,95,191):
        assert max(lhs[k].lo,rhs[k].lo) <= min(lhs[k].hi,rhs[k].hi)

    sarg=Series([1]+[Fraction((3*k)%11-5,1000) for k in range(1,n)],length=n,bits=112)
    sq=sarg.sqrt(method='newton')
    psq=sq*sq
    rs=sarg.rsqrt(method='newton')
    prs=(rs*rs)*sarg
    for k in (0,1,31,95,192):
        assert max(psq[k].lo,sarg[k].lo) <= min(psq[k].hi,sarg[k].hi)
        assert prs[k].contains(1 if k==0 else 0)
