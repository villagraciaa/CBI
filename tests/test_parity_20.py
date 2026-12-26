from fractions import Fraction

from certified_intervals import (
    Series, Matrix, Interval,
    convolution_exact, convolution_middle_exact,
    PerformanceProfile, set_active_profile, clear_active_profile,
    calibrate_performance,
)


def test_version_current():
    import certified_intervals as c
    assert c.__version__ == '1.1.0'


def test_middle_convolution_windows_match_full_product():
    a=[((17*i+3)%23)-11 for i in range(73)]
    b=[((11*i+5)%29)-14 for i in range(61)]
    full=convolution_exact(a,b)
    for lo,hi in ((0,17),(31,57),(72,96),(110,len(full))):
        assert convolution_middle_exact(a,b,lo,hi)==full[lo:hi]


def test_series_middle_product_matches_certified_full_product():
    n=96
    a=Series([Fraction((7*k)%19-9,101) for k in range(n)],length=n,bits=112)
    b=Series([Fraction((5*k)%17-8,103) for k in range(n)],length=n,bits=112)
    full=a*b
    mid=a.middle_product(b,32,80)
    for j,x in enumerate(mid.coeffs):
        y=full[32+j]
        assert x.lower <= y.lower and y.upper <= x.upper


def test_relaxed_inverse_identity_large():
    n=256
    f=Series([1]+[Fraction((7*k)%17-8,101) for k in range(1,n)],length=n,bits=128)
    q=f.inverse(method='newton')
    p=f*q
    for k in (0,1,2,31,63,127,255):
        assert p[k].contains(1 if k==0 else 0)


def test_relaxed_exp_and_rsqrt_identities():
    n=192
    e=Series([0,1]+[0]*(n-2),length=n,bits=112).exp(method='newton')
    for k in (0,1,2,5,10,20):
        import math
        assert e[k].contains(Fraction(1,math.factorial(k)))
    f=Series([1,1]+[0]*(n-2),length=n,bits=112)
    r=f.rsqrt(method='newton')
    p=(r*r)*f
    for k in (0,1,2,31,95,191):
        assert p[k].contains(1 if k==0 else 0)


def _mixed_matrix(n,bits=96):
    w=Fraction(1,1000)
    return Matrix([[Interval.bounds(Fraction(((i*5+j*7)%17)-8,4)-w,
                                    Fraction(((i*5+j*7)%17)-8,4)+w,bits)
                    for j in range(n)] for i in range(n)],bits=bits)


def _positive_matrix(n,bits=96):
    w=Fraction(1,50)
    return Matrix([[Interval.bounds(Fraction((i+j)%7+2,3)-w,
                                    Fraction((i+j)%7+2,3)+w,bits)
                    for j in range(n)] for i in range(n)],bits=bits)


def _reference_matmul(A,B):
    # Small dimensions stay below the 0.20 block-auto cutoff, so this invokes
    # the historical direct exact-hull dot product.
    return A@B


def test_block_hull_matches_direct_small_mixed():
    A=_mixed_matrix(8); B=_mixed_matrix(8)
    ref=_reference_matmul(A,B)
    fast=A.matmul_block_hull(B,block=4)
    for i in range(8):
        for j in range(8):
            assert (fast[i,j].lo,fast[i,j].hi)==(ref[i,j].lo,ref[i,j].hi)


def test_block_hull_positive_and_auto_match():
    A=_positive_matrix(32); B=_positive_matrix(32)
    auto=A@B
    fast=A.matmul_block_hull(B)
    for i,j in ((0,0),(3,7),(16,16),(31,31)):
        assert (auto[i,j].lo,auto[i,j].hi)==(fast[i,j].lo,fast[i,j].hi)


def test_midrad_contains_tighter_exact_hull():
    A=_mixed_matrix(10); B=_mixed_matrix(10)
    hull=A.matmul_block_hull(B,block=5)
    mid=A.matmul_midrad(B)
    for i,j in ((0,0),(2,7),(9,9)):
        assert mid[i,j].lower <= hull[i,j].lower
        assert hull[i,j].upper <= mid[i,j].upper


def test_profile_override_preserves_exact_convolution():
    a=[((13*i+1)%41)-20 for i in range(80)]
    b=[((7*i+3)%37)-18 for i in range(80)]
    ref=convolution_exact(a,b,method='schoolbook')
    # 80 maps to the 64 size bucket; coefficient bits fit bucket 32.
    p=PerformanceProfile(convolution_overrides={(64,64,32):'karatsuba'})
    set_active_profile(p)
    try:
        assert convolution_exact(a,b)==ref
    finally:
        clear_active_profile()


def test_series_threshold_profile_preserves_identity():
    n=48
    f=Series([1,1]+[0]*(n-2),length=n,bits=96)
    p=PerformanceProfile(series_thresholds={'inverse':1})
    set_active_profile(p)
    try:
        q=f.inverse()
    finally:
        clear_active_profile()
    prod=f*q
    assert prod[0].contains(1)
    assert all(prod[k].contains(0) for k in range(1,n))


def test_quick_calibration_returns_verified_profile_without_persistence():
    clear_active_profile()
    p=calibrate_performance(quick=True,repeats=1,activate=False)
    assert p.metadata.get('verified_exact_dispatch') is True
    assert p.convolution_overrides
    assert p.matrix_overrides
    assert clear_active_profile() is None
