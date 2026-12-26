"""Additional certified special functions for broad Arb-class functional coverage.

The routines in this module favor transparent enclosure arguments over asymptotic
speed.  They extend the pure-Python reference backend with functions that are
commonly provided by Arb/acb_hypgeom/acb_dirichlet/acb_elliptic.

Certification model
-------------------
* finite sums/products use outward-rounded Interval/ComplexBall arithmetic;
* infinite series terminate only after an explicit geometric/integral tail bound;
* integral-defined functions use the validated interval integrator;
* exact combinatorial quantities are returned as Python int/Fraction where useful.

The implementation is intentionally conservative and documents domain restrictions.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import factorial
from numbers import Integral

from .core import Interval, pi_interval
from .complex import ComplexBall
from .calculus import integrate
from .special import gamma_positive, euler_gamma_interval, _bernoulli_numbers


def bernoulli_number(n: int) -> Fraction:
    """Return the exact Bernoulli number B_n."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    v=_bernoulli_numbers(int(n))[int(n)]
    return -v if int(n)==1 else v


def bernoulli_numbers(n: int) -> tuple[Fraction, ...]:
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    vals=list(_bernoulli_numbers(int(n)))
    if len(vals)>1: vals[1]=-vals[1]
    return tuple(vals)


def partition_number(n: int) -> int:
    """Exact integer partition number p(n), using Euler's pentagonal recurrence."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    n = int(n)
    p = [0] * (n + 1)
    p[0] = 1
    for k in range(1, n + 1):
        total = 0
        j = 1
        while True:
            g1 = j * (3*j - 1) // 2
            if g1 > k:
                break
            sign = 1 if j & 1 else -1
            total += sign * p[k-g1]
            g2 = j * (3*j + 1) // 2
            if g2 <= k:
                total += sign * p[k-g2]
            j += 1
        p[k] = total
    return p[n]


def barnes_g_integer(n: int) -> int:
    """Exact Barnes G(n) for positive integers n.

    G(n) = product_{k=1}^{n-2} k! with G(1)=G(2)=1.
    """
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("n must be a positive integer")
    out = 1
    fact = 1
    for k in range(1, max(1, int(n)-1)):
        fact *= k
        if k <= n-2:
            out *= fact
    return out


def _abs_upper(x) -> Fraction:
    if isinstance(x, Interval):
        return max(abs(x.lower), abs(x.upper))
    if isinstance(x, ComplexBall):
        return x.abs().upper
    return abs(Fraction(x))


def _zero_like(x):
    return ComplexBall.point(0, 0, x.bits) if isinstance(x, ComplexBall) else Interval.point(0, x.bits)


def _one_like(x):
    return ComplexBall.point(1, 0, x.bits) if isinstance(x, ComplexBall) else Interval.point(1, x.bits)


def _coerce_like(value, sample):
    if isinstance(sample, ComplexBall):
        if isinstance(value, ComplexBall):
            return value
        if isinstance(value, complex):
            return ComplexBall.point(value.real, value.imag, sample.bits)
        return ComplexBall.point(value, 0, sample.bits)
    if isinstance(value, Interval):
        return value
    return Interval.point(value, sample.bits)


@dataclass(frozen=True, slots=True)
class SeriesCertificate:
    enclosure: Interval | ComplexBall
    terms: int
    tail_bound: Fraction


def hypergeometric_pfq(a_params, b_params, z, *, tolerance_bits=None, max_terms=100000) -> SeriesCertificate:
    """Certified generalized hypergeometric pFq by direct series.

    This implementation supports real or rectangular-complex ``z`` and *exact
    rational* parameters.  It requires p <= q for entire convergence, or
    p == q+1 together with |z| < 1.  Denominator parameters must avoid
    nonpositive integers.

    The tail is certified once a uniform upper bound q<1 is obtained for all
    subsequent term ratios.  The parameter restriction is deliberate: it makes
    the ratio monotonic enough to bound transparently without reusing a hidden
    asymptotic implementation.
    """
    if not isinstance(z, (Interval, ComplexBall)):
        z = Interval.point(z, 128)
    a = tuple(Fraction(x) for x in a_params)
    b = tuple(Fraction(x) for x in b_params)
    if any(ai < 0 for ai in a) or any(bj <= 0 for bj in b):
        raise ValueError("transparent tail proof currently requires a_i>=0 and b_j>0")
    p, qn = len(a), len(b)
    r = _abs_upper(z)
    if p > qn + 1:
        raise ValueError("direct pFq series diverges for p > q+1")
    if p == qn + 1 and r >= 1:
        raise ValueError("direct pFq certification requires |z| < 1 when p=q+1")
    if tolerance_bits is None:
        tolerance_bits = max(12, min(128, z.bits // 2))
    target = Fraction(1, 1 << tolerance_bits)
    total = _one_like(z)
    term = _one_like(z)
    mag = Fraction(1)
    for n in range(max_terms):
        # t_{n+1}/t_n = z/(n+1) * prod(a_i+n)/prod(b_j+n)
        ratio_scalar = Fraction(1, n+1)
        for ai in a:
            ratio_scalar *= ai + n
        for bj in b:
            ratio_scalar /= bj + n
        ratio = z * ratio_scalar
        term = term * ratio
        total = total + term
        mag *= abs(ratio_scalar) * r

        # Uniform ratio bound for every future m>=N, N=n+1.  With
        # a_i>=0,b_j>0, (m+a_i)<=m*(1+a_i/N), (m+b_j)>=m and
        # m+1>=m.  Therefore
        # |t_{m+1}/t_m| <= r*prod(1+a_i/N)/N**(q+1-p).
        N = n + 1
        qcap = r
        for ai in a:
            qcap *= 1 + ai/Fraction(N)
        power = qn + 1 - p
        if power > 0:
            qcap /= N**power
        # The next actual term magnitude is already tracked as ``mag``; the
        # remaining tail after the included term is <= mag*qcap/(1-qcap).
        if qcap < 1:
            tail = mag * qcap / (1 - qcap)
            if tail <= target:
                if isinstance(total, Interval):
                    enc = Interval.bounds(total.lower-tail, total.upper+tail, total.bits)
                else:
                    enc = ComplexBall(
                        Interval.bounds(total.real.lower-tail, total.real.upper+tail, total.bits),
                        Interval.bounds(total.imag.lower-tail, total.imag.upper+tail, total.bits),
                    )
                return SeriesCertificate(enc, n+2, tail)
    raise ArithmeticError("hypergeometric series did not establish requested tail bound")


def hyp0f1(b, z, **kwargs):
    return hypergeometric_pfq((), (b,), z, **kwargs).enclosure


def hyp1f1(a, b, z, **kwargs):
    return hypergeometric_pfq((a,), (b,), z, **kwargs).enclosure


def hyp2f1(a, b, c, z, **kwargs):
    return hypergeometric_pfq((a,b), (c,), z, **kwargs).enclosure


def polylog_integer(s: int, z, *, tolerance_bits=None, max_terms=100000) -> SeriesCertificate:
    """Certified Li_s(z) for integer s>=1 and |z|<1."""
    if isinstance(s, bool) or not isinstance(s, Integral) or s < 1:
        raise ValueError("s must be a positive integer")
    if not isinstance(z, (Interval, ComplexBall)):
        z = Interval.point(z, 128)
    r = _abs_upper(z)
    if r >= 1:
        raise ValueError("direct polylog series requires |z| < 1")
    if tolerance_bits is None:
        tolerance_bits = max(12, min(128, z.bits//2))
    target = Fraction(1, 1 << tolerance_bits)
    total = _zero_like(z)
    power = _one_like(z)
    for k in range(1, max_terms+1):
        power = power * z
        total = total + power / (k**int(s))
        tail = r**(k+1) / ((k+1)**int(s) * (1-r)) if r else Fraction(0)
        if tail <= target:
            if isinstance(total, Interval):
                enc = Interval.bounds(total.lower-tail, total.upper+tail, total.bits)
            else:
                enc = ComplexBall(
                    Interval.bounds(total.real.lower-tail, total.real.upper+tail, total.bits),
                    Interval.bounds(total.imag.lower-tail, total.imag.upper+tail, total.bits),
                )
            return SeriesCertificate(enc, k, tail)
    raise ArithmeticError("polylog series did not converge within max_terms")


def _rising_interval(s: Interval, n: int) -> Interval:
    out=Interval.point(1,s.bits)
    for j in range(n): out=out*(s+j)
    return out


def hurwitz_zeta(s: Interval, a: Interval, *, tolerance_bits=None, max_terms=100000) -> SeriesCertificate:
    """Certified Hurwitz zeta zeta(s,a), s>1,a>0, by Euler-Maclaurin.

    After N direct terms, the Euler-Maclaurin expansion is used with an explicit
    periodic-Bernoulli remainder bound

      |R_m| <= |B_{2m}|/(2m)! * (s)_{2m-1} * A^(-s-2m+1), A=a+N.

    Interval arithmetic encloses the parameter dependence.  This avoids the
    O(2^p) direct-tail behavior near s=2.
    """
    if not isinstance(s, Interval) or not isinstance(a, Interval) or s.bits != a.bits:
        raise TypeError("hurwitz_zeta expects same-precision Interval arguments")
    if s.lower <= 1 or a.lower <= 0:
        raise ValueError("requires s>1 and a>0")
    if tolerance_bits is None:
        tolerance_bits=max(12,min(96,s.bits//2))
    target=Fraction(1,1<<tolerance_bits)
    bits=s.bits
    # A modest direct prefix stabilizes the EM tail for small a.
    N=max(8,min(64,tolerance_bits//2+4))
    total=Interval.point(0,bits)
    for n in range(N):
        total=total+(-(s*(a+n).log())).exp()
    A=a+N
    tail=A.pow_real(1-s)/(s-1) + A.pow_real(-s)/2
    # Add EM corrections through r=m-1; use the m-th term magnitude as a
    # rigorous remainder bound from the periodic Bernoulli integral form.
    B=_bernoulli_numbers(2*64+2)
    used=0
    for m in range(1,65):
        rising=_rising_interval(s,2*m-1)
        power=A.pow_real(-(s+(2*m-1)))
        coeff=Fraction(B[2*m],factorial(2*m))
        correction=rising*power*coeff
        # correction m is the next term.  If it is already below target, leave
        # it out and use its magnitude as the remainder enclosure.
        rem=max(abs(correction.lower),abs(correction.upper))
        if rem<=target:
            enc=total+tail
            enc=Interval.bounds(enc.lower-rem,enc.upper+rem,bits)
            return SeriesCertificate(enc,N+used,rem)
        tail=tail+correction
        used+=1
    raise ArithmeticError('Euler-Maclaurin Hurwitz zeta did not reach requested remainder bound')


def dirichlet_l(s: Interval, character, *, tolerance_bits=None, max_terms=100000) -> SeriesCertificate:
    """Certified real periodic Dirichlet L(s,chi), s>1.

    Uses the exact decomposition
      L(s,chi)=q^(-s) * sum_{r=1}^q chi(r) zeta(s,r/q),
    so each component inherits the Euler-Maclaurin Hurwitz certificate.
    """
    if not isinstance(s,Interval) or s.lower<=1: raise ValueError('requires an Interval s>1')
    chi=tuple(Fraction(v) for v in character)
    if not chi: raise ValueError('character must be nonempty')
    if any(abs(v)>1 for v in chi): raise ValueError('requires |chi(r)|<=1')
    q=len(chi); bits=s.bits
    tol=tolerance_bits or max(12,min(64,bits//2))
    total=Interval.point(0,bits); worst=Fraction(0); terms=0
    for r,c in enumerate(chi,1):
        if not c: continue
        hz=hurwitz_zeta(s,Interval.point(Fraction(r,q),bits),tolerance_bits=tol+4)
        total=total+c*hz.enclosure
        worst += abs(c)*hz.tail_bound
        terms += hz.terms
    scale=(-(s*Interval.point(q,bits).log())).exp()
    enc=scale*total
    return SeriesCertificate(enc,terms,worst*max(abs(scale.lower),abs(scale.upper)))


def digamma_positive(x: Interval, *, tolerance_bits=None, max_terms=100000) -> SeriesCertificate:
    """Certified digamma psi(x) for x>0 using a convergent defining series."""
    if not isinstance(x, Interval) or x.lower <= 0:
        raise ValueError("requires a positive Interval")
    if tolerance_bits is None:
        tolerance_bits = max(12, min(64, x.bits//2))
    target = Fraction(1, 1 << tolerance_bits)
    total = -euler_gamma_interval(x.bits)
    for k in range(max_terms):
        term = Interval.point(Fraction(1, k+1), x.bits) - Interval.point(1, x.bits)/(x+k)
        total = total + term
        # Exact identity for point x: term=(x-1)/((k+1)(k+x)).
        # Uniform absolute tail from comparison with 1/(k+c)^2.
        A = max(abs(x.lower-1), abs(x.upper-1))
        c = min(Fraction(1), x.lower)
        N = k + 1
        denom = Fraction(N) + c
        tail = A * (Fraction(1, denom) + Fraction(1, denom*denom))
        if tail <= target:
            return SeriesCertificate(Interval.bounds(total.lower-tail, total.upper+tail, x.bits), k+1, tail)
    raise ArithmeticError("digamma series did not reach requested tail bound")


def polygamma(m: int, x: Interval, *, tolerance_bits=None, max_terms=100000) -> SeriesCertificate:
    """Certified polygamma psi^(m)(x), m>=1,x>0, through Hurwitz zeta."""
    if isinstance(m,bool) or not isinstance(m,Integral) or m<1: raise ValueError('m must be an integer >=1')
    if not isinstance(x,Interval) or x.lower<=0: raise ValueError('x must be positive')
    tol=tolerance_bits or max(12,min(64,x.bits//2))
    hz=hurwitz_zeta(Interval.point(int(m)+1,x.bits),x,tolerance_bits=tol+4)
    sign=1 if (int(m)+1)%2==0 else -1
    enc=hz.enclosure*factorial(int(m))
    if sign<0: enc=-enc
    return SeriesCertificate(enc,hz.terms,hz.tail_bound*factorial(int(m)))


def lower_incomplete_gamma(a: Interval, x: Interval, *, tolerance_bits=None, max_depth=24) -> Interval:
    """Certified lower incomplete gamma gamma(a,x), for a>0, x>=0."""
    if not isinstance(a, Interval) or not isinstance(x, Interval) or a.bits != x.bits:
        raise TypeError("same-precision Interval arguments required")
    if a.lower <= 0 or x.lower < 0:
        raise ValueError("requires a>0 and x>=0")
    if x.lower != x.upper:
        # Monotone in x, evaluate endpoints conservatively.
        lo = lower_incomplete_gamma(a, Interval.point(x.lower, x.bits), tolerance_bits=tolerance_bits, max_depth=max_depth)
        hi = lower_incomplete_gamma(a, Interval.point(x.upper, x.bits), tolerance_bits=tolerance_bits, max_depth=max_depth)
        return Interval.bounds(lo.lower, hi.upper, x.bits)
    X = x.lower
    if X == 0:
        return Interval.point(0, x.bits)
    if tolerance_bits is None:
        tolerance_bits = max(10, min(48, x.bits//2))
    # Isolate the integrable endpoint singularity by omitting [0,delta] with
    # 0 <= integral <= delta^a/a.
    q = max(6, tolerance_bits // max(1, int(a.lower)) + 4)
    delta = min(Fraction(1, 1 << q), X/2)
    near = Interval.point(delta, x.bits).pow_real(Interval.point(a.lower, x.bits)) / Interval.point(a.lower, x.bits)
    if delta == X:
        return Interval.bounds(0, near.upper, x.bits)
    def f(t):
        return t.pow_real(a-1) * (-t).exp()
    mid = integrate(f, delta, X, bits=x.bits, tolerance_bits=tolerance_bits, max_depth=max_depth).enclosure
    return Interval.bounds(mid.lower, mid.upper + near.upper, x.bits)


def upper_incomplete_gamma(a: Interval, x: Interval, *, tolerance_bits=None, max_depth=24) -> Interval:
    """Certified upper incomplete gamma Gamma(a,x) for a>0, x>=0."""
    g = gamma_positive(a, tolerance_bits=tolerance_bits, max_depth=max_depth).enclosure
    lo = lower_incomplete_gamma(a, x, tolerance_bits=tolerance_bits, max_depth=max_depth)
    out = g - lo
    # Mathematical quantity is nonnegative.
    return Interval.bounds(max(0, out.lower), max(0, out.upper), out.bits)


def incomplete_beta(a: Interval, b: Interval, x: Interval, *, tolerance_bits=None, max_depth=24) -> Interval:
    """Certified incomplete beta B_x(a,b) for a>=1,b>=1, x in [0,1]."""
    if not all(isinstance(v, Interval) for v in (a,b,x)) or len({a.bits,b.bits,x.bits}) != 1:
        raise TypeError("same-precision Interval arguments required")
    if a.lower < 1 or b.lower < 1 or x.lower < 0 or x.upper > 1:
        raise ValueError("current certified integrator requires a>=1,b>=1 and x subset [0,1]")
    if x.lower != x.upper:
        lo = incomplete_beta(a,b,Interval.point(x.lower,x.bits),tolerance_bits=tolerance_bits,max_depth=max_depth)
        hi = incomplete_beta(a,b,Interval.point(x.upper,x.bits),tolerance_bits=tolerance_bits,max_depth=max_depth)
        return Interval.bounds(lo.lower,hi.upper,x.bits)
    X = x.lower
    if X == 0:
        return Interval.point(0,x.bits)
    ea=a-1; eb=b-1
    def endpoint_power(base, exponent):
        if exponent.lower==0 and exponent.upper==0:
            return Interval.point(1,base.bits)
        if base.lower==0 and exponent.lower==0:
            # On [0,1] and exponent in [0,+inf), the set-valued endpoint
            # extension lies in [0,1], including the limiting a=1 value.
            return Interval.bounds(0,1,base.bits)
        return base.pow_real(exponent)
    def f(t):
        return endpoint_power(t,ea) * endpoint_power(1-t,eb)
    return integrate(f,0,X,bits=x.bits,tolerance_bits=tolerance_bits or max(10,min(48,x.bits//2)),max_depth=max_depth).enclosure


def legendre_p(n: int, x: Interval) -> Interval:
    """Certified Legendre polynomial P_n(x) by the three-term recurrence."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    if not isinstance(x, Interval):
        raise TypeError("x must be an Interval")
    n = int(n)
    if n == 0: return Interval.point(1,x.bits)
    if n == 1: return x
    p0, p1 = Interval.point(1,x.bits), x
    for k in range(1,n):
        p2 = ((2*k+1)*x*p1 - k*p0)/(k+1)
        p0,p1 = p1,p2
    return p1


def chebyshev_t(n: int, x: Interval) -> Interval:
    if isinstance(n,bool) or not isinstance(n,Integral) or n<0: raise ValueError("n must be nonnegative")
    if n==0: return Interval.point(1,x.bits)
    if n==1: return x
    a,b=Interval.point(1,x.bits),x
    for _ in range(1,int(n)):
        a,b=b,2*x*b-a
    return b


def chebyshev_u(n: int, x: Interval) -> Interval:
    if isinstance(n,bool) or not isinstance(n,Integral) or n<0: raise ValueError("n must be nonnegative")
    if n==0: return Interval.point(1,x.bits)
    if n==1: return 2*x
    a,b=Interval.point(1,x.bits),2*x
    for _ in range(1,int(n)):
        a,b=b,2*x*b-a
    return b


def elliptic_k(m: Interval, *, tolerance_bits=None, max_depth=24) -> Interval:
    """Complete elliptic integral K(m), certified for m<1."""
    if not isinstance(m,Interval) or m.upper >= 1:
        raise ValueError("elliptic_k requires an Interval with upper<1")
    p = pi_interval(m.bits)
    def f(t):
        return (1 - m*t.sin().square()).sqrt().reciprocal()
    # Interval upper endpoint for pi/2; monotonic domain extension is safe since
    # integrand is nonnegative.  Enclose endpoint uncertainty explicitly.
    tol=tolerance_bits or max(10,min(44,m.bits//2))
    low=integrate(f,0,p.lower/2,bits=m.bits,tolerance_bits=tol,max_depth=max_depth).enclosure
    high=integrate(f,0,p.upper/2,bits=m.bits,tolerance_bits=tol,max_depth=max_depth).enclosure
    return Interval.bounds(low.lower,high.upper,m.bits)


def elliptic_e(m: Interval, *, tolerance_bits=None, max_depth=24) -> Interval:
    """Complete elliptic integral E(m), certified for m<=1."""
    if not isinstance(m,Interval) or m.upper > 1:
        raise ValueError("elliptic_e requires an Interval with upper<=1")
    p = pi_interval(m.bits)
    def f(t):
        return (1 - m*t.sin().square()).sqrt()
    tol=tolerance_bits or max(10,min(44,m.bits//2))
    low=integrate(f,0,p.lower/2,bits=m.bits,tolerance_bits=tol,max_depth=max_depth).enclosure
    high=integrate(f,0,p.upper/2,bits=m.bits,tolerance_bits=tol,max_depth=max_depth).enclosure
    return Interval.bounds(low.lower,high.upper,m.bits)


def jacobi_theta3(z: Interval, q: Interval, *, tolerance_bits=None, max_terms=100000) -> SeriesCertificate:
    """Certified real Jacobi theta_3(z,q) for |q|<1."""
    if not isinstance(z,Interval) or not isinstance(q,Interval) or z.bits!=q.bits:
        raise TypeError("same-precision Interval arguments required")
    r=max(abs(q.lower),abs(q.upper))
    if r>=1: raise ValueError("requires |q|<1")
    if tolerance_bits is None: tolerance_bits=max(12,min(64,z.bits//2))
    target=Fraction(1,1<<tolerance_bits)
    total=Interval.point(1,z.bits)
    for n in range(1,max_terms+1):
        total=total+2*(q**(n*n))*(2*n*z).cos()
        # ratio of q^{(n+1)^2} to q^{n^2} <= r^(2n+1)
        first=2*r**((n+1)*(n+1))
        ratio=r**(2*n+3)
        tail=first/(1-ratio) if ratio<1 else Fraction(10**9)
        if tail<=target:
            return SeriesCertificate(Interval.bounds(total.lower-tail,total.upper+tail,z.bits),n,tail)
    raise ArithmeticError("theta3 series did not reach requested tail bound")


def jacobi_theta4(z: Interval, q: Interval, **kwargs) -> Interval:
    """Certified real theta_4 from the alternating q-series."""
    if not isinstance(z,Interval) or not isinstance(q,Interval) or z.bits!=q.bits:
        raise TypeError("same-precision Interval arguments required")
    # theta4(z,q)=theta3(z,-q) because n^2 parity equals n parity.
    return jacobi_theta3(z,-q,**kwargs).enclosure


def airy_ai(x: Interval, *, tolerance_bits=None, max_terms=10000) -> SeriesCertificate:
    """Certified Airy Ai(x) using its ODE power series around zero.

    The direct series is intended for moderate |x|.  Coefficients satisfy
    c_2=0 and c_{n+2}=c_{n-1}/((n+2)(n+1)).  The two nonzero residue
    classes modulo 3 are bounded independently by a geometric majorant once
    their term ratios are below one.
    """
    if not isinstance(x,Interval): raise TypeError("x must be an Interval")
    if tolerance_bits is None: tolerance_bits=max(12,min(56,x.bits//2))
    R=max(abs(x.lower),abs(x.upper))
    if R>8: raise ValueError("direct Airy series currently restricted to |x|<=8")
    one=Interval.point(1,x.bits)
    three=Interval.point(3,x.bits)
    g23=gamma_positive(Interval.point(Fraction(2,3),x.bits),tolerance_bits=min(12,tolerance_bits),max_depth=14).enclosure
    g13=gamma_positive(Interval.point(Fraction(1,3),x.bits),tolerance_bits=min(12,tolerance_bits),max_depth=14).enclosure
    c0=one/(three.root(3).square()*g23)
    c1=-(one/(three.root(3)*g13))
    coeff=[c0,c1,Interval.point(0,x.bits)]
    total=c0+c1*x
    target=Fraction(1,1<<tolerance_bits)
    last={0:(0,max(abs(c0.lower),abs(c0.upper))),1:(1,max(abs((c1*x).lower),abs((c1*x).upper)))}
    for n in range(1,max_terms-2):
        coeff.append(coeff[n-1]/((n+2)*(n+1)))
        k=n+2
        term=coeff[k]*(x**k)
        total=total+term
        if k%3 in (0,1):
            last[k%3]=(k,max(abs(term.lower),abs(term.upper)))
        if k>=7 and 0 in last and 1 in last:
            tail=Fraction(0)
            valid=True
            for residue in (0,1):
                j,mag=last[residue]
                q=R**3/Fraction((j+3)*(j+2))
                if q>=1:
                    valid=False; break
                tail += mag*q/(1-q)
            if valid and tail<=target:
                return SeriesCertificate(Interval.bounds(total.lower-tail,total.upper+tail,x.bits),k+1,tail)
    raise ArithmeticError("Airy Ai series did not reach requested tail bound")


def _airy_solution(x: Interval, c0: Interval, c1: Interval, *, tolerance_bits=None, max_terms=10000) -> SeriesCertificate:
    if tolerance_bits is None: tolerance_bits=max(12,min(56,x.bits//2))
    R=max(abs(x.lower),abs(x.upper))
    if R>8: raise ValueError('direct Airy series currently restricted to |x|<=8')
    coeff=[c0,c1,Interval.point(0,x.bits)]
    total=c0+c1*x
    target=Fraction(1,1<<tolerance_bits)
    last={0:(0,max(abs(c0.lower),abs(c0.upper))),1:(1,max(abs((c1*x).lower),abs((c1*x).upper)))}
    for n in range(1,max_terms-2):
        coeff.append(coeff[n-1]/((n+2)*(n+1)))
        k=n+2
        term=coeff[k]*(x**k)
        total=total+term
        if k%3 in (0,1): last[k%3]=(k,max(abs(term.lower),abs(term.upper)))
        if k>=7:
            tail=Fraction(0); valid=True
            for residue in (0,1):
                j,mag=last[residue]
                q=R**3/Fraction((j+3)*(j+2))
                if q>=1: valid=False; break
                tail += mag*q/(1-q)
            if valid and tail<=target:
                return SeriesCertificate(Interval.bounds(total.lower-tail,total.upper+tail,x.bits),k+1,tail)
    raise ArithmeticError('Airy series did not reach requested tail bound')


def airy_bi(x: Interval, *, tolerance_bits=None, max_terms=10000) -> SeriesCertificate:
    """Certified Airy Bi(x) for moderate |x| using the ODE power series."""
    if not isinstance(x,Interval): raise TypeError('x must be an Interval')
    tol=tolerance_bits or max(12,min(56,x.bits//2))
    three=Interval.point(3,x.bits)
    g23=gamma_positive(Interval.point(Fraction(2,3),x.bits),tolerance_bits=min(12,tol),max_depth=14).enclosure
    g13=gamma_positive(Interval.point(Fraction(1,3),x.bits),tolerance_bits=min(12,tol),max_depth=14).enclosure
    c0=Interval.point(1,x.bits)/(three.root(6)*g23)
    c1=three.root(6)/g13
    return _airy_solution(x,c0,c1,tolerance_bits=tol,max_terms=max_terms)


def bessel_j(order, x: Interval, *, tolerance_bits=None) -> Interval:
    """Certified Bessel J_nu(x) for rational nu>=0 and x>=0 by 0F1."""
    nu=Fraction(order)
    if nu<0 or not isinstance(x,Interval) or x.lower<0:
        raise ValueError('requires rational order>=0 and x>=0')
    tol=tolerance_bits or max(12,min(56,x.bits//2))
    if nu.denominator==1:
        g=Interval.point(factorial(int(nu)),x.bits)
    else:
        g=gamma_positive(Interval.point(nu+1,x.bits),tolerance_bits=min(14,tol),max_depth=14).enclosure
    if x.upper==0:
        pref=Interval.point(1 if nu==0 else 0,x.bits)
    elif nu==0:
        pref=Interval.point(1,x.bits)
    else:
        pref=(x/2).pow_real(Interval.point(nu,x.bits))/g
    z=-(x.square()/4)
    return pref*hyp0f1(nu+1,z,tolerance_bits=tol)


def bessel_i(order, x: Interval, *, tolerance_bits=None) -> Interval:
    """Certified modified Bessel I_nu(x) for rational nu>=0 and x>=0."""
    nu=Fraction(order)
    if nu<0 or not isinstance(x,Interval) or x.lower<0:
        raise ValueError('requires rational order>=0 and x>=0')
    tol=tolerance_bits or max(12,min(56,x.bits//2))
    if nu.denominator==1:
        g=Interval.point(factorial(int(nu)),x.bits)
    else:
        g=gamma_positive(Interval.point(nu+1,x.bits),tolerance_bits=min(14,tol),max_depth=14).enclosure
    if x.upper==0:
        pref=Interval.point(1 if nu==0 else 0,x.bits)
    elif nu==0:
        pref=Interval.point(1,x.bits)
    else:
        pref=(x/2).pow_real(Interval.point(nu,x.bits))/g
    return pref*hyp0f1(nu+1,x.square()/4,tolerance_bits=tol)


def exponential_integral_ei_positive(x: Interval, *, tolerance_bits=None, max_terms=100000) -> SeriesCertificate:
    """Certified Ei(x) for x>0 from gamma+log(x)+sum x^k/(k k!)."""
    if not isinstance(x,Interval) or x.lower<=0: raise ValueError('requires x>0')
    if tolerance_bits is None: tolerance_bits=max(12,min(64,x.bits//2))
    target=Fraction(1,1<<tolerance_bits)
    total=euler_gamma_interval(x.bits)+x.log()
    term=x
    # term for k=1 is x/(1*1!)
    total=total+term
    r=max(abs(x.lower),abs(x.upper))
    mag=r
    for k in range(1,max_terms):
        # t_{k+1}/t_k = x*k/(k+1)^2
        term=term*x*k/((k+1)*(k+1))
        total=total+term
        mag=mag*r*k/Fraction((k+1)*(k+1))
        q=r*(k+1)/Fraction((k+2)*(k+2))
        if q<1:
            tail=mag*q/(1-q)
            if tail<=target:
                return SeriesCertificate(Interval.bounds(total.lower-tail,total.upper+tail,x.bits),k+1,tail)
    raise ArithmeticError('Ei series did not reach requested tail bound')


def jacobi_theta2(z: Interval, q: Interval, *, tolerance_bits=None, max_terms=100000) -> SeriesCertificate:
    """Certified real theta_2(z,q) for 0<=q<1."""
    if not isinstance(z,Interval) or not isinstance(q,Interval) or z.bits!=q.bits: raise TypeError('same-precision intervals required')
    if q.lower<0 or q.upper>=1: raise ValueError('theta2 implementation requires 0<=q<1')
    if tolerance_bits is None: tolerance_bits=max(12,min(64,z.bits//2))
    target=Fraction(1,1<<tolerance_bits); r=q.upper
    total=Interval.point(0,z.bits)
    for n in range(max_terms):
        exponent=Fraction((2*n+1)**2,4)
        qpow=q.pow_real(Interval.point(exponent,z.bits))
        total=total+2*qpow*((2*n+1)*z).cos()
        next_exp=Fraction((2*(n+1)+1)**2,4)
        first=2*(r**next_exp) if r else Fraction(0)
        ratio=r**(2*n+4) if r else Fraction(0)
        tail=first/(1-ratio) if ratio<1 else Fraction(10**9)
        if tail<=target:
            return SeriesCertificate(Interval.bounds(total.lower-tail,total.upper+tail,z.bits),n+1,tail)
    raise ArithmeticError('theta2 series did not reach requested tail bound')


def jacobi_theta1(z: Interval, q: Interval, *, tolerance_bits=None, max_terms=100000) -> SeriesCertificate:
    """Certified real theta_1(z,q) for 0<=q<1."""
    if not isinstance(z,Interval) or not isinstance(q,Interval) or z.bits!=q.bits: raise TypeError('same-precision intervals required')
    if q.lower<0 or q.upper>=1: raise ValueError('theta1 implementation requires 0<=q<1')
    if tolerance_bits is None: tolerance_bits=max(12,min(64,z.bits//2))
    target=Fraction(1,1<<tolerance_bits); r=q.upper
    total=Interval.point(0,z.bits)
    for n in range(max_terms):
        exponent=Fraction((2*n+1)**2,4)
        qpow=q.pow_real(Interval.point(exponent,z.bits))
        term=2*qpow*((2*n+1)*z).sin()
        total=total+term if n%2==0 else total-term
        next_exp=Fraction((2*(n+1)+1)**2,4)
        first=2*(r**next_exp) if r else Fraction(0)
        ratio=r**(2*n+4) if r else Fraction(0)
        tail=first/(1-ratio) if ratio<1 else Fraction(10**9)
        if tail<=target:
            return SeriesCertificate(Interval.bounds(total.lower-tail,total.upper+tail,z.bits),n+1,tail)
    raise ArithmeticError('theta1 series did not reach requested tail bound')


def dedekind_eta_q(q: Interval, *, tolerance_bits=None, max_terms=100000) -> SeriesCertificate:
    """Certified q-product eta-like function q^(1/24)*prod_{n>=1}(1-q^n), 0<q<1.

    This is the standard Dedekind eta product when q=exp(2*pi*i*tau) on the
    positive-real q axis.  The routine is parameterized by q directly.
    """
    if not isinstance(q,Interval) or q.lower<=0 or q.upper>=1: raise ValueError('requires 0<q<1')
    if tolerance_bits is None: tolerance_bits=max(12,min(64,q.bits//2))
    target=Fraction(1,1<<tolerance_bits); r=q.upper
    logv=q.log()/24
    qn=Interval.point(1,q.bits)
    for n in range(1,max_terms+1):
        qn=qn*q
        logv=logv+(1-qn).log()
        # -sum_{k>n} log(1-q^k) <= r^(n+1)/((1-r)*(1-r^(n+1)))
        rn=r**(n+1)
        tail=rn/((1-r)*(1-rn))
        if tail<=target:
            enc=Interval.bounds(logv.lower-tail,logv.upper,q.bits).exp()
            return SeriesCertificate(enc,n,tail)
    raise ArithmeticError('eta product did not reach requested tail bound')


def carlson_rf(x: Interval,y: Interval,z: Interval, *, tolerance_bits=None,max_depth=24)->Interval:
    """Certified Carlson symmetric integral R_F for strictly positive real intervals."""
    if not all(isinstance(v,Interval) for v in (x,y,z)) or len({x.bits,y.bits,z.bits})!=1: raise TypeError('same-precision intervals required')
    if min(x.lower,y.lower,z.lower)<=0: raise ValueError('requires x,y,z>0')
    bits=x.bits
    def f(w):
        w2=w.square()
        ax=1+(x-1)*w2; ay=1+(y-1)*w2; az=1+(z-1)*w2
        return (ax*ay*az).sqrt().reciprocal()
    return integrate(f,0,1,bits=bits,tolerance_bits=tolerance_bits or max(10,min(44,bits//2)),max_depth=max_depth).enclosure


def carlson_rd(x: Interval,y: Interval,z: Interval, *, tolerance_bits=None,max_depth=24)->Interval:
    """Certified Carlson R_D(x,y,z) for strictly positive intervals."""
    if min(x.lower,y.lower,z.lower)<=0: raise ValueError('requires positive arguments')
    bits=x.bits
    def f(w):
        w2=w.square(); ax=1+(x-1)*w2; ay=1+(y-1)*w2; az=1+(z-1)*w2
        return 3*w2/( (ax*ay).sqrt()*az*az.sqrt() )
    return integrate(f,0,1,bits=bits,tolerance_bits=tolerance_bits or max(10,min(44,bits//2)),max_depth=max_depth).enclosure


def carlson_rj(x: Interval,y: Interval,z: Interval,p: Interval, *, tolerance_bits=None,max_depth=24)->Interval:
    """Certified Carlson R_J(x,y,z,p) for strictly positive intervals."""
    if min(x.lower,y.lower,z.lower,p.lower)<=0: raise ValueError('requires positive arguments')
    bits=x.bits
    def f(w):
        w2=w.square(); ax=1+(x-1)*w2; ay=1+(y-1)*w2; az=1+(z-1)*w2; ap=1+(p-1)*w2
        return 3*w2/((ax*ay*az).sqrt()*ap)
    return integrate(f,0,1,bits=bits,tolerance_bits=tolerance_bits or max(10,min(44,bits//2)),max_depth=max_depth).enclosure


def carlson_rc(x: Interval,y: Interval, *, tolerance_bits=None,max_depth=24)->Interval:
    """Certified Carlson R_C(x,y) for strictly positive intervals."""
    if x.lower<=0 or y.lower<=0: raise ValueError('requires positive arguments')
    bits=x.bits
    def f(w):
        w2=w.square(); ax=1+(x-1)*w2; ay=1+(y-1)*w2
        return 1/(ax.sqrt()*ay)
    return integrate(f,0,1,bits=bits,tolerance_bits=tolerance_bits or max(10,min(44,bits//2)),max_depth=max_depth).enclosure


def elliptic_f(phi: Interval,m: Interval, *, tolerance_bits=None,max_depth=24)->Interval:
    """Incomplete elliptic integral F(phi|m) for point phi and m<1."""
    if phi.bits!=m.bits or phi.lower!=phi.upper: raise ValueError('requires same precision and point phi')
    if m.upper>=1: raise ValueError('requires m<1')
    P=phi.lower; sign=1
    if P<0: P=-P; sign=-1
    def f(t): return (1-m*t.sin().square()).sqrt().reciprocal()
    out=integrate(f,0,P,bits=phi.bits,tolerance_bits=tolerance_bits or max(10,min(44,phi.bits//2)),max_depth=max_depth).enclosure
    return -out if sign<0 else out


def elliptic_e_incomplete(phi: Interval,m: Interval, *, tolerance_bits=None,max_depth=24)->Interval:
    """Incomplete elliptic integral E(phi|m) for point phi and m<=1."""
    if phi.bits!=m.bits or phi.lower!=phi.upper: raise ValueError('requires same precision and point phi')
    if m.upper>1: raise ValueError('requires m<=1')
    P=phi.lower; sign=1
    if P<0: P=-P; sign=-1
    def f(t): return (1-m*t.sin().square()).sqrt()
    out=integrate(f,0,P,bits=phi.bits,tolerance_bits=tolerance_bits or max(10,min(44,phi.bits//2)),max_depth=max_depth).enclosure
    return -out if sign<0 else out


__all__ = [
    'SeriesCertificate','bernoulli_number','bernoulli_numbers','partition_number','barnes_g_integer',
    'hypergeometric_pfq','hyp0f1','hyp1f1','hyp2f1','polylog_integer','hurwitz_zeta','dirichlet_l',
    'digamma_positive','polygamma','lower_incomplete_gamma','upper_incomplete_gamma','incomplete_beta',
    'legendre_p','chebyshev_t','chebyshev_u','elliptic_k','elliptic_e','elliptic_f','elliptic_e_incomplete',
    'jacobi_theta1','jacobi_theta2','jacobi_theta3','jacobi_theta4','dedekind_eta_q','airy_ai','airy_bi',
    'bessel_j','bessel_i','exponential_integral_ei_positive','carlson_rf','carlson_rd','carlson_rj','carlson_rc',
]
