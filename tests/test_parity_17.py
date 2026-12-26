from fractions import Fraction

from certified_intervals import ComplexBall, Interval, Matrix, Polynomial, Series, fft


def _subset_interval(a, b):
    return a.lo >= b.lo and a.hi <= b.hi


def _subset_complex(a, b):
    return _subset_interval(a.real, b.real) and _subset_interval(a.imag, b.imag)


def _old_matrix_product(A, B):
    bits=A.bits
    z=ComplexBall.point(0,0,bits) if A.is_complex else Interval.point(0,bits)
    rows=[]
    for i in range(A.nrows):
        row=[]
        for j in range(B.ncols):
            s=z
            for k in range(A.ncols):
                s=s+A[i,k]*B[k,j]
            row.append(s)
        rows.append(row)
    return Matrix(rows,bits=bits,complex_=A.is_complex)


def _old_poly_product(p, q):
    z=ComplexBall.point(0,0,p.bits) if p.is_complex else Interval.point(0,p.bits)
    out=[z for _ in range(p.degree+q.degree+1)]
    for i,a in enumerate(p.coeffs):
        for j,b in enumerate(q.coeffs):
            out[i+j]=out[i+j]+a*b
    return Polynomial(out,bits=p.bits,complex_=p.is_complex)


def _old_series_product(p, q):
    z=ComplexBall.point(0,0,p.bits) if p.is_complex else Interval.point(0,p.bits)
    out=[z for _ in range(p.length)]
    for i,a in enumerate(p.coeffs):
        for j,b in enumerate(q.coeffs[:p.length-i]):
            out[i+j]=out[i+j]+a*b
    return Series(out,length=p.length,bits=p.bits,complex_=p.is_complex)


def _old_fft(values, bits):
    a=[v if isinstance(v,ComplexBall) else ComplexBall.point(v.real,v.imag,bits) if isinstance(v,complex) else ComplexBall.point(v,0,bits) for v in values]
    n=len(a); j=0
    for i in range(1,n):
        bit=n>>1
        while j & bit:
            j ^= bit; bit >>= 1
        j ^= bit
        if i<j: a[i],a[j]=a[j],a[i]
    from certified_intervals import pi_interval
    p=pi_interval(bits); length=2
    while length<=n:
        angle=-(2*p/length); wlen=ComplexBall(angle.cos(),angle.sin())
        for i in range(0,n,length):
            w=ComplexBall.point(1,0,bits); half=length//2
            for k in range(half):
                u=a[i+k]; v=a[i+k+half]*w
                a[i+k]=u+v; a[i+k+half]=u-v
                w=w*wlen
        length*=2
    return a


def test_single_round_matrix_is_tighter_than_termwise_reference():
    b=96; e=Fraction(1,10**8)
    def cb(r,i=0): return ComplexBall.bounds(Fraction(r)-e,Fraction(r)+e,Fraction(i)-e,Fraction(i)+e,b)
    A=Matrix([[cb(1,1),cb(2,-1),cb(-1,2)],[cb(0,1),cb(3,2),cb(4,-1)],[cb(2,-2),cb(-2,1),cb(1,3)]],bits=b,complex_=True)
    B=Matrix([[cb(2,-1),cb(0,2),cb(1,1)],[cb(-1,1),cb(1,-2),cb(3,2)],[cb(4,1),cb(2,2),cb(0,-1)]],bits=b,complex_=True)
    fast=A@B; ref=_old_matrix_product(A,B)
    for i in range(3):
        for j in range(3):
            assert _subset_complex(fast[i,j],ref[i,j])


def test_real_complex_matrix_shortcut_and_exact_zero_imaginary_part():
    b=96
    A=Matrix([[Fraction(1,3),Fraction(2,5)],[Fraction(-4,7),Fraction(3,11)]],bits=b,complex_=True)
    B=Matrix([[Fraction(5,13),Fraction(-1,17)],[Fraction(2,19),Fraction(7,23)]],bits=b,complex_=True)
    fast=A@B; ref=_old_matrix_product(A,B)
    for i in range(2):
        for j in range(2):
            assert fast[i,j].imag.lo==fast[i,j].imag.hi==0
            assert _subset_complex(fast[i,j],ref[i,j])


def test_polynomial_single_round_convolution_tighter_than_reference():
    b=112; e=Fraction(1,10**9)
    def cb(r,i=0): return ComplexBall.bounds(Fraction(r)-e,Fraction(r)+e,Fraction(i)-e,Fraction(i)+e,b)
    p=Polynomial([cb(1,1),cb(-2,1),cb(3,-1),cb(1,2)],bits=b,complex_=True)
    q=Polynomial([cb(-1,2),cb(2,-1),cb(1,1)],bits=b,complex_=True)
    fast=p*q; ref=_old_poly_product(p,q)
    assert len(fast)==len(ref)
    for a,r in zip(fast.coeffs,ref.coeffs): assert _subset_complex(a,r)


def test_real_complex_polynomial_shortcut_preserves_zero_imaginary_part():
    b=128
    p=Polynomial([Fraction(i-3,17) for i in range(40)],bits=b,complex_=True)
    q=Polynomial([Fraction(2-i,19) for i in range(33)],bits=b,complex_=True)
    fast=p*q; ref=_old_poly_product(p,q)
    for a,r in zip(fast.coeffs,ref.coeffs):
        assert a.imag.lo==a.imag.hi==0
        assert _subset_complex(a,r)


def test_fused_polynomial_horner_is_tighter_than_compositional_reference():
    b=120; e=Fraction(1,10**9)
    def cb(r,i=0): return ComplexBall.bounds(Fraction(r)-e,Fraction(r)+e,Fraction(i)-e,Fraction(i)+e,b)
    p=Polynomial([cb(1,1),cb(-2,1),cb(3,-1),cb(1,2),cb(-1,1)],bits=b,complex_=True)
    z=ComplexBall.bounds(Fraction(1,3)-e,Fraction(1,3)+e,Fraction(-1,5)-e,Fraction(-1,5)+e,b)
    fast=p.evaluate(z)
    ref=ComplexBall.point(0,0,b)
    for c in reversed(p.coeffs): ref=ref*z+c
    assert _subset_complex(fast,ref)


def test_series_single_round_convolution_tighter_than_reference():
    b=104; e=Fraction(1,10**9)
    def cb(r,i=0): return ComplexBall.bounds(Fraction(r)-e,Fraction(r)+e,Fraction(i)-e,Fraction(i)+e,b)
    p=Series([cb(1,1),cb(-2,1),cb(3,-1),cb(1,2),cb(2,-3),cb(1,0)],length=6,bits=b,complex_=True)
    q=Series([cb(-1,2),cb(2,-1),cb(1,1),cb(3,0),cb(-2,1),cb(1,-1)],length=6,bits=b,complex_=True)
    fast=p*q; ref=_old_series_product(p,q)
    for a,r in zip(fast.coeffs,ref.coeffs): assert _subset_complex(a,r)


def test_cached_fft_twiddles_reproduce_historical_recurrence_exactly():
    b=88; vals=[complex((i%5)/7,(i%3)/11) for i in range(16)]
    fast=fft(vals,bits=b); ref=_old_fft(vals,b)
    for a,r in zip(fast,ref):
        assert (a.real.lo,a.real.hi,a.imag.lo,a.imag.hi)==(r.real.lo,r.real.hi,r.imag.lo,r.imag.hi)
    # Cached second call must also be bit-for-bit identical.
    fast2=fft(vals,bits=b)
    for a,r in zip(fast2,ref):
        assert (a.real.lo,a.real.hi,a.imag.lo,a.imag.hi)==(r.real.lo,r.real.hi,r.imag.lo,r.imag.hi)
