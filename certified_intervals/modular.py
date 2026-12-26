"""Certified modular and theta functions for complex rectangular balls.

This module is intentionally conservative.  It uses direct q-series and direct
lattice summation with explicit absolute tails.  It does not attempt FLINT's
fast modular reduction algorithms.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from .core import Interval, pi_interval
from .complex import ComplexBall


def _abs_upper(z: ComplexBall) -> Fraction:
    return z.abs().upper


def _widen(z: ComplexBall, radius: Fraction) -> ComplexBall:
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    return ComplexBall(
        Interval.bounds(z.real.lower-radius, z.real.upper+radius, z.bits),
        Interval.bounds(z.imag.lower-radius, z.imag.upper+radius, z.bits),
    )


def _qpow(q: ComplexBall, exponent: Fraction | int) -> ComplexBall:
    if isinstance(exponent, int):
        return q ** exponent
    return (q.log() * exponent).exp()


def _positive_scalar_pow(base: Fraction, exponent: Fraction, bits: int) -> Fraction:
    if base == 0:
        return Fraction(0)
    return Interval.point(base, bits).pow_real(Interval.point(exponent, bits)).upper


@dataclass(frozen=True, slots=True)
class ComplexSeriesCertificate:
    enclosure: ComplexBall
    terms: int
    tail_bound: Fraction


def jacobi_theta3_complex(z: ComplexBall, q: ComplexBall, *, tolerance_bits=None, max_terms=100000) -> ComplexSeriesCertificate:
    """Certified Jacobi theta_3(z,q), requiring |q|<1.

    Uses theta_3 = 1 + 2 sum_{n>=1} q^(n^2) cos(2 n z).
    The tail bound uses |cos(w)| <= exp(|Im w|).
    """
    if not isinstance(z, ComplexBall) or not isinstance(q, ComplexBall) or z.bits != q.bits:
        raise TypeError("z and q must be same-precision ComplexBall objects")
    bits=z.bits
    r=_abs_upper(q)
    if r >= 1:
        raise ValueError("requires |q|<1")
    if tolerance_bits is None:
        tolerance_bits=max(12,min(96,bits//2))
    target=Fraction(1,1<<tolerance_bits)
    B=max(abs(z.imag.lower),abs(z.imag.upper))
    total=ComplexBall.point(1,0,bits)
    for n in range(1,max_terms+1):
        total=total+2*(q**(n*n))*(z*(2*n)).cos()
        k=n+1
        first=2*_positive_scalar_pow(r,Fraction(k*k),bits)*Interval.point(2*k*B,bits).exp().upper if r else Fraction(0)
        ratio=_positive_scalar_pow(r,Fraction(2*k+1),bits)*Interval.point(2*B,bits).exp().upper if r else Fraction(0)
        if ratio < 1:
            tail=first/(1-ratio)
            if tail <= target:
                return ComplexSeriesCertificate(_widen(total,tail),n,tail)
    raise ArithmeticError("theta3 complex series did not reach requested tail bound")


def jacobi_theta4_complex(z: ComplexBall, q: ComplexBall, **kwargs) -> ComplexSeriesCertificate:
    """Certified theta_4(z,q) by theta_3(z,-q)."""
    return jacobi_theta3_complex(z,-q,**kwargs)


def jacobi_theta2_complex(z: ComplexBall, q: ComplexBall, *, tolerance_bits=None, max_terms=100000) -> ComplexSeriesCertificate:
    """Certified Jacobi theta_2(z,q), requiring |q|<1 and a fixed principal q^(1/4)."""
    if not isinstance(z, ComplexBall) or not isinstance(q, ComplexBall) or z.bits != q.bits:
        raise TypeError("z and q must be same-precision ComplexBall objects")
    bits=z.bits; r=_abs_upper(q)
    if r >= 1 or q.contains_zero():
        raise ValueError("requires 0<|q|<1 for the principal fractional power")
    if tolerance_bits is None: tolerance_bits=max(12,min(96,bits//2))
    target=Fraction(1,1<<tolerance_bits)
    B=max(abs(z.imag.lower),abs(z.imag.upper))
    total=ComplexBall.point(0,0,bits)
    for n in range(max_terms):
        exponent=Fraction((2*n+1)**2,4)
        total=total+2*_qpow(q,exponent)*(z*(2*n+1)).cos()
        k=n+1
        e=Fraction((2*k+1)**2,4)
        first=2*_positive_scalar_pow(r,e,bits)*Interval.point((2*k+1)*B,bits).exp().upper
        # exponent increment from k to k+1 equals 2k+2
        ratio=_positive_scalar_pow(r,Fraction(2*k+2),bits)*Interval.point(2*B,bits).exp().upper
        if ratio < 1:
            tail=first/(1-ratio)
            if tail <= target:
                return ComplexSeriesCertificate(_widen(total,tail),n+1,tail)
    raise ArithmeticError("theta2 complex series did not reach requested tail bound")


def jacobi_theta1_complex(z: ComplexBall, q: ComplexBall, *, tolerance_bits=None, max_terms=100000) -> ComplexSeriesCertificate:
    """Certified Jacobi theta_1(z,q), requiring |q|<1 and a fixed principal q^(1/4)."""
    if not isinstance(z, ComplexBall) or not isinstance(q, ComplexBall) or z.bits != q.bits:
        raise TypeError("z and q must be same-precision ComplexBall objects")
    bits=z.bits; r=_abs_upper(q)
    if r >= 1 or q.contains_zero():
        raise ValueError("requires 0<|q|<1 for the principal fractional power")
    if tolerance_bits is None: tolerance_bits=max(12,min(96,bits//2))
    target=Fraction(1,1<<tolerance_bits)
    B=max(abs(z.imag.lower),abs(z.imag.upper))
    total=ComplexBall.point(0,0,bits)
    for n in range(max_terms):
        exponent=Fraction((2*n+1)**2,4)
        term=2*_qpow(q,exponent)*(z*(2*n+1)).sin()
        total=total+term if n%2==0 else total-term
        k=n+1
        e=Fraction((2*k+1)**2,4)
        first=2*_positive_scalar_pow(r,e,bits)*Interval.point((2*k+1)*B,bits).exp().upper
        ratio=_positive_scalar_pow(r,Fraction(2*k+2),bits)*Interval.point(2*B,bits).exp().upper
        if ratio < 1:
            tail=first/(1-ratio)
            if tail <= target:
                return ComplexSeriesCertificate(_widen(total,tail),n+1,tail)
    raise ArithmeticError("theta1 complex series did not reach requested tail bound")


def _sigma_power(n: int, p: int) -> int:
    s=0
    d=1
    while d*d <= n:
        if n%d==0:
            s += d**p
            q=n//d
            if q!=d: s += q**p
        d+=1
    return s


def _eisenstein_q(q: ComplexBall, weight: int, *, tolerance_bits=None, max_terms=100000) -> ComplexSeriesCertificate:
    if weight not in (4,6): raise ValueError("weight must be 4 or 6")
    r=_abs_upper(q)
    if r>=1: raise ValueError("requires |q|<1")
    bits=q.bits
    if tolerance_bits is None: tolerance_bits=max(12,min(96,bits//2))
    target=Fraction(1,1<<tolerance_bits)
    coeff=240 if weight==4 else -504
    p=3 if weight==4 else 5
    degree=p+1  # sigma_p(n) <= n^(p+1)
    total=ComplexBall.point(1,0,bits)
    qn=ComplexBall.point(1,0,bits)
    for n in range(1,max_terms+1):
        qn=qn*q
        total=total + coeff*_sigma_power(n,p)*qn
        k=n+1
        first=abs(coeff)*(k**degree)*(r**k)
        ratio=r*Fraction((k+1)**degree,k**degree) if r else Fraction(0)
        if ratio<1:
            tail=first/(1-ratio)
            if tail<=target:
                return ComplexSeriesCertificate(_widen(total,tail),n,tail)
    raise ArithmeticError("Eisenstein q-series did not reach requested tail bound")


def eisenstein_e4(q: ComplexBall, **kwargs) -> ComplexSeriesCertificate:
    return _eisenstein_q(q,4,**kwargs)


def eisenstein_e6(q: ComplexBall, **kwargs) -> ComplexSeriesCertificate:
    return _eisenstein_q(q,6,**kwargs)


def modular_delta(q: ComplexBall, *, tolerance_bits=None) -> ComplexBall:
    """Certified modular discriminant Delta(q)=(E4^3-E6^2)/1728."""
    e4=eisenstein_e4(q,tolerance_bits=tolerance_bits).enclosure
    e6=eisenstein_e6(q,tolerance_bits=tolerance_bits).enclosure
    return (e4**3 - e6**2)/1728


def modular_j(q: ComplexBall, *, tolerance_bits=None) -> ComplexBall:
    """Certified modular j-invariant in q=e^(2*pi*i*tau), away from Delta=0."""
    e4=eisenstein_e4(q,tolerance_bits=tolerance_bits).enclosure
    delta=modular_delta(q,tolerance_bits=tolerance_bits)
    if delta.contains_zero():
        raise ZeroDivisionError("Delta enclosure contains zero")
    return (e4**3)/delta


def _validate_tau(tau):
    g=len(tau)
    if g<1 or any(len(row)!=g for row in tau):
        raise ValueError("tau must be a nonempty square matrix")
    bits=tau[0][0].bits
    if any(not isinstance(tau[i][j],ComplexBall) or tau[i][j].bits!=bits for i in range(g) for j in range(g)):
        raise TypeError("tau entries must be same-precision ComplexBall objects")
    for i in range(g):
        for j in range(g):
            # Rectangular equality is enough for the declared input enclosure.
            if tau[i][j] != tau[j][i]:
                raise ValueError("tau must be symmetric")
    # Gershgorin lower bound for lambda_min(Im tau).
    lam=None
    for i in range(g):
        v=tau[i][i].imag.lower
        for j in range(g):
            if i!=j:
                y=tau[i][j].imag
                v -= max(abs(y.lower),abs(y.upper))
        lam=v if lam is None else min(lam,v)
    if lam is None or lam<=0:
        raise ValueError("imaginary part of tau is not certifiably positive definite by Gershgorin")
    return bits,lam


def riemann_theta(z, tau, *, characteristic_a=None, characteristic_b=None, derivative=None, tolerance_bits=None, max_radius=100):
    """Certified Riemann theta by direct lattice summation for any fixed genus.

    The implementation is intentionally direct and is practical for small genus
    and reasonably reduced tau.  ``tau`` must have a Gershgorin-certifiable
    positive definite imaginary part.  Characteristics are 0/1 vectors.
    """
    tau=[list(r) for r in tau]
    bits,lam=_validate_tau(tau)
    g=len(tau)
    z=list(z)
    if len(z)!=g or any(not isinstance(v,ComplexBall) or v.bits!=bits for v in z):
        raise TypeError("z must be a vector of same-precision ComplexBall objects")
    a=[0]*g if characteristic_a is None else list(characteristic_a)
    b=[0]*g if characteristic_b is None else list(characteristic_b)
    if len(a)!=g or len(b)!=g or any(v not in (0,1) for v in a+b):
        raise ValueError("characteristics must be 0/1 vectors of length genus")
    derivative=[0]*g if derivative is None else list(derivative)
    if len(derivative)!=g or any(isinstance(v,bool) or not isinstance(v,int) or v<0 for v in derivative):
        raise ValueError("derivative must be a nonnegative integer multi-index")
    deriv_order=sum(derivative)
    if tolerance_bits is None: tolerance_bits=max(10,min(64,bits//2))
    target=Fraction(1,1<<tolerance_bits)
    p=pi_interval(bits)
    piC=ComplexBall(p,Interval.point(0,bits))
    I=ComplexBall.point(0,1,bits)
    B1=sum(max(abs(v.imag.lower),abs(v.imag.upper)) for v in z)

    def shell_bound(k):
        if k<1: return Fraction(0)
        count=(2*k+1)**g-(2*k-1)**g
        u=Fraction(2*k-1,2)
        v=Fraction(2*k+1,2)
        exponent=-(p.lower*lam*u*u) + 2*p.upper*B1*v
        mag=Interval.point(exponent,bits).exp().upper
        if deriv_order:
            mag *= (2*p.upper*v)**deriv_order
        return count*mag

    # Choose N so the first omitted shell is geometrically dominated.
    N=0
    tail=None
    while N<max_radius:
        k=N+1
        first=shell_bound(k)
        c0=(2*k+1)**g-(2*k-1)**g
        c1=(2*(k+1)+1)**g-(2*(k+1)-1)**g
        ratio=Fraction(c1,c0)*Interval.point(-2*p.lower*lam*k + 2*p.upper*B1,bits).exp().upper
        if deriv_order:
            ratio *= Fraction(2*k+3,2*k+1)**deriv_order
        if ratio<1:
            tail=first/(1-ratio)
            if tail<=target: break
        N+=1
    if tail is None or tail>target:
        raise ArithmeticError("Riemann theta tail did not reach requested bound")

    total=ComplexBall.point(0,0,bits)
    half=Fraction(1,2)
    for m in product(range(-N,N+1), repeat=g):
        nv=[Fraction(m[i])+a[i]*half for i in range(g)]
        quad=ComplexBall.point(0,0,bits)
        for i in range(g):
            for j in range(g):
                quad=quad+tau[i][j]*(nv[i]*nv[j])
        lin=ComplexBall.point(0,0,bits)
        for i in range(g):
            lin=lin+(z[i]+Fraction(b[i],2))* (2*nv[i])
        exponent=I*piC*(quad+lin)
        term=exponent.exp()
        if deriv_order:
            factor=ComplexBall.point(1,0,bits)
            for i,d in enumerate(derivative):
                if d:
                    factor=factor*(I*piC*(2*nv[i]))**d
            term=term*factor
        total=total+term
    return ComplexSeriesCertificate(_widen(total,tail), (2*N+1)**g, tail)


def dedekind_eta(tau: ComplexBall, *, tolerance_bits=None, max_terms=100000) -> ComplexSeriesCertificate:
    """Certified Dedekind eta(tau) for Im(tau)>0 by Euler's pentagonal series."""
    if not isinstance(tau,ComplexBall) or tau.imag.lower<=0:
        raise ValueError('tau must be a ComplexBall in the upper half-plane')
    bits=tau.bits; p=pi_interval(bits); I=ComplexBall.point(0,1,bits); piC=ComplexBall(p,Interval.point(0,bits))
    q=(I*piC*tau*2).exp(); r=_abs_upper(q)
    if r>=1: raise ValueError('q modulus is not certifiably below one')
    if tolerance_bits is None: tolerance_bits=max(10,min(80,bits//2))
    target=Fraction(1,1<<tolerance_bits)
    total=ComplexBall.point(1,0,bits)
    tail=Fraction(1)
    for k in range(1,max_terms+1):
        e1=k*(3*k-1)//2; e2=k*(3*k+1)//2
        pair=q**e1 + q**e2
        total=total-pair if k%2 else total+pair
        j=k+1
        a=j*(3*j-1)//2; b=j*(3*j+1)//2
        first=(r**a+r**b) if r else Fraction(0)
        ratio=r**(3*j+1) if r else Fraction(0)
        if ratio<1:
            tail=first/(1-ratio)
            if tail<=target: break
    else: raise ArithmeticError('eta pentagonal series did not reach requested tail bound')
    pref=(I*piC*tau/12).exp()
    return ComplexSeriesCertificate(pref*_widen(total,tail),k,tail)


def modular_lambda(tau: ComplexBall, *, tolerance_bits=None, max_radius=100):
    """Certified modular lambda(tau)=theta_2(0,tau)^4/theta_3(0,tau)^4."""
    if not isinstance(tau,ComplexBall): raise TypeError('tau must be ComplexBall')
    zero=ComplexBall.point(0,0,tau.bits)
    t2=riemann_theta([zero],[[tau]],characteristic_a=[1],characteristic_b=[0],tolerance_bits=tolerance_bits,max_radius=max_radius).enclosure
    t3=riemann_theta([zero],[[tau]],characteristic_a=[0],characteristic_b=[0],tolerance_bits=tolerance_bits,max_radius=max_radius).enclosure
    if t3.contains_zero(): raise ZeroDivisionError('theta_3 enclosure contains zero')
    return (t2/t3)**4



__all__=[
    'ComplexSeriesCertificate','jacobi_theta1_complex','jacobi_theta2_complex',
    'jacobi_theta3_complex','jacobi_theta4_complex','eisenstein_e4','eisenstein_e6',
    'modular_delta','modular_j','riemann_theta','dedekind_eta','modular_lambda'
]
