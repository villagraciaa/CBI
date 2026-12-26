from fractions import Fraction
from certified_intervals import Series, Interval


def _width(s):
    return sum(x.hi-x.lo for x in s.coeffs)


def _old_div(b,a):
    return b*a.inverse()


def test_relaxed_division_exact_fraction_contains():
    n=64; bits=40; S=1<<bits
    ar=[S]+[((13*k)%37-18)*(S>>8)//19 for k in range(1,n)]
    br=[((17*k)%41-20)*(S>>7)//23 for k in range(n)]
    a=Series([Interval(x,x,bits) for x in ar],length=n,bits=bits)
    b=Series([Interval(x,x,bits) for x in br],length=n,bits=bits)
    q=b._divide_relaxed(a)
    af=[Fraction(x,S) for x in ar]; bf=[Fraction(x,S) for x in br]; exact=[]
    for k in range(n):
        s=sum(af[j]*exact[k-j] for j in range(1,k+1))
        exact.append((bf[k]-s)/af[0])
    assert all(x.contains(v) for x,v in zip(q.coeffs,exact))


def test_relaxed_division_residual_contains_numerator():
    n=128; bits=64; S=1<<bits
    a=Series([Interval(S,S,bits)]+[Interval((S>>7)//(k+1)-2,(S>>7)//(k+1)+2,bits) for k in range(1,n)],length=n,bits=bits)
    b=Series([Interval((S>>5)//(k+1)-2,(S>>5)//(k+1)+2,bits) for k in range(n)],length=n,bits=bits)
    q=b._divide_relaxed(a); p=a*q
    assert all(pk.lo<=bk.lo and bk.hi<=pk.hi for pk,bk in zip(p.coeffs,b.coeffs))


def test_division_gate_rejects_tiny_denominator_perturbation():
    n=512; bits=80; S=1<<bits
    a=Series([Interval(S,S,bits)]+[Interval(1,1,bits)]*(n-1),length=n,bits=bits)
    b=Series([Interval(S>>4,S>>4,bits)]*n,length=n,bits=bits)
    assert not b._division_relaxed_gate(a)


def test_division_gate_accepts_measured_quality_region_and_not_wider():
    n=512; bits=80; S=1<<bits
    a=Series([Interval(S,S,bits)]+[Interval(((-1)**k)*(S>>8),((-1)**k)*(S>>8),bits) for k in range(1,n)],length=n,bits=bits)
    b=Series([Interval(((-1)**k)*(S>>5),((-1)**k)*(S>>5),bits) for k in range(n)],length=n,bits=bits)
    assert b._division_relaxed_gate(a)
    assert _width(b._divide_relaxed(a)) <= _width(_old_div(b,a))


def test_log_gate_quality_region_not_wider():
    n=256; bits=80; S=1<<bits
    a=Series([Interval(S,S,bits)]+[Interval(((-1)**k)*(S>>8),((-1)**k)*(S>>8),bits) for k in range(1,n)],length=n,bits=bits)
    assert a._log_relaxed_gate()
    old=(a.derivative()*a.inverse()).integral(a.coeffs[0].log())
    new=a.log()
    assert _width(new) <= _width(old)
