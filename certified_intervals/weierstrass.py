"""Certified Weierstrass elliptic functions for the lattice Z + Z*tau."""
from __future__ import annotations
from fractions import Fraction

from .core import Interval, pi_interval
from .complex import ComplexBall
from .modular import eisenstein_e4, eisenstein_e6


def _widen(z: ComplexBall, r: Fraction):
    return ComplexBall(
        Interval.bounds(z.real.lower-r,z.real.upper+r,z.bits),
        Interval.bounds(z.imag.lower-r,z.imag.upper+r,z.bits),
    )


def _lattice_lower_constant(tau: ComplexBall) -> Fraction:
    if tau.imag.lower<=0:
        raise ValueError("tau must lie in the upper half-plane")
    x=max(abs(tau.real.lower),abs(tau.real.upper))
    y=max(abs(tau.imag.lower),abs(tau.imag.upper))
    frob=Interval.point(1+x*x+y*y,tau.bits).sqrt().upper
    return tau.imag.lower/frob


def _canonical_lattice(N):
    """One representative of each nonzero pair {omega,-omega}."""
    for n in range(0,N+1):
        for m in range(-N,N+1):
            if n==0 and m<=0: continue
            yield m,n


def weierstrass_invariants(tau: ComplexBall, *, tolerance_bits=None):
    """Return certified (g2,g3) for lattice Z + Z*tau.

    Uses the absolutely convergent modular q-series identities
      g2 = 4*pi^4/3 E4(tau),   g3 = 8*pi^6/27 E6(tau),
    with q=exp(2*pi*i*tau).
    """
    if not isinstance(tau,ComplexBall): raise TypeError("tau must be ComplexBall")
    if tau.imag.lower<=0: raise ValueError("tau must lie in the upper half-plane")
    bits=tau.bits; p=pi_interval(bits)
    piC=ComplexBall(p,Interval.point(0,bits)); I=ComplexBall.point(0,1,bits)
    q=(I*piC*tau*2).exp()
    e4=eisenstein_e4(q,tolerance_bits=tolerance_bits).enclosure
    e6=eisenstein_e6(q,tolerance_bits=tolerance_bits).enclosure
    p2=p.square(); p4=p2.square(); p6=p4*p2
    return e4*ComplexBall(p4*Fraction(4,3),Interval.point(0,bits)), e6*ComplexBall(p6*Fraction(8,27),Interval.point(0,bits))


def weierstrass_p(z: ComplexBall, tau: ComplexBall, *, tolerance_bits=None, max_radius=4096):
    """Certified Weierstrass p(z;tau) using symmetric lattice pairing.

    Pairing omega and -omega cancels the O(omega^-3) term and yields an
    O(|z|^2 |omega|^-4) absolute tail.
    """
    if z.bits!=tau.bits: raise ValueError("precision mismatch")
    if z.contains_zero(): raise ZeroDivisionError("z enclosure contains a lattice pole at zero")
    bits=z.bits; c=_lattice_lower_constant(tau)
    if tolerance_bits is None: tolerance_bits=max(10,min(56,bits//2))
    target=Fraction(1,1<<tolerance_bits); R=z.abs().upper
    N=1
    while N<max_radius:
        if c*(N+1)>2*R:
            tail=Fraction(24)*R*R/(c**4*N*N) if R else Fraction(0)
            if tail<=target: break
        N*=2
    if N>=max_radius: raise ArithmeticError("Weierstrass p tail did not reach target")
    total=z**(-2)
    for m,n in _canonical_lattice(N):
        w=ComplexBall.point(m,0,bits)+tau*n
        w2=w*w; z2=z*z; d=w2-z2
        if w.contains_zero() or d.contains_zero():
            raise ZeroDivisionError("lattice cell contains a pole")
        # Symmetric-pair identity: 1/(w+z)^2+1/(w-z)^2-2/w^2
        # = 2 z^2 (3 w^2-z^2)/(w^2 (w^2-z^2)^2).
        total=total + 2*z2*(3*w2-z2)/(w2*d*d)
    return _widen(total,tail)


def weierstrass_p_prime(z: ComplexBall, tau: ComplexBall, *, tolerance_bits=None, max_radius=4096):
    """Certified derivative p'(z;tau), using symmetric lattice pairing."""
    if z.bits!=tau.bits: raise ValueError("precision mismatch")
    if z.contains_zero(): raise ZeroDivisionError("z enclosure contains a lattice pole at zero")
    bits=z.bits; c=_lattice_lower_constant(tau)
    if tolerance_bits is None: tolerance_bits=max(10,min(56,bits//2))
    target=Fraction(1,1<<tolerance_bits); R=z.abs().upper
    N=1
    while N<max_radius:
        if c*(N+1)>2*R:
            tail=Fraction(62)*R/(c**4*N*N) if R else Fraction(0)
            if tail<=target: break
        N*=2
    if N>=max_radius: raise ArithmeticError("Weierstrass p' tail did not reach target")
    total=-2*(z**(-3))
    for m,n in _canonical_lattice(N):
        w=ComplexBall.point(m,0,bits)+tau*n
        w2=w*w; z2=z*z; d=w2-z2
        if d.contains_zero(): raise ZeroDivisionError("lattice cell contains a pole")
        # -2[(z+w)^-3+(z-w)^-3] = 4 z(3 w^2+z^2)/(w^2-z^2)^3.
        total=total + 4*z*(3*w2+z2)/(d*d*d)
    return _widen(total,tail)


__all__=['weierstrass_invariants','weierstrass_p','weierstrass_p_prime']


def weierstrass_zeta(z: ComplexBall, tau: ComplexBall, *, tolerance_bits=None, max_radius=4096):
    """Certified Weierstrass zeta function for lattice Z+Z*tau."""
    if z.bits!=tau.bits: raise ValueError('precision mismatch')
    if z.contains_zero(): raise ZeroDivisionError('z enclosure contains a lattice pole at zero')
    bits=z.bits; c=_lattice_lower_constant(tau); R=z.abs().upper
    if tolerance_bits is None: tolerance_bits=max(10,min(56,bits//2))
    target=Fraction(1,1<<tolerance_bits)
    N=1
    while N<max_radius:
        if c*(N+1)>2*R:
            tail=Fraction(16,3)*R**3/(c**4*N*N) if R else Fraction(0)
            if tail<=target: break
        N*=2
    if N>=max_radius: raise ArithmeticError('Weierstrass zeta tail did not reach target')
    total=z.reciprocal(); z2=z*z
    for m,n in _canonical_lattice(N):
        w=ComplexBall.point(m,0,bits)+tau*n; w2=w*w; d=w2-z2
        if w.contains_zero() or d.contains_zero(): raise ZeroDivisionError('lattice cell contains a pole')
        # Paired contribution: -2 z^3 / (w^2 (w^2-z^2)).
        total=total-2*(z*z2)/(w2*d)
    return _widen(total,tail)


def weierstrass_sigma(z: ComplexBall, tau: ComplexBall, *, tolerance_bits=None, max_radius=4096):
    """Certified Weierstrass sigma by a symmetrically paired canonical product."""
    if z.bits!=tau.bits: raise ValueError('precision mismatch')
    if z.contains_zero():
        # sigma has a simple zero at the origin. A box containing zero has a
        # disconnected log image, so return a direct conservative zero-centered box.
        r=z.abs().upper
        return ComplexBall.bounds(-r,r,-r,r,z.bits)
    bits=z.bits; c=_lattice_lower_constant(tau); R=z.abs().upper
    if tolerance_bits is None: tolerance_bits=max(10,min(48,bits//2))
    target=Fraction(1,1<<tolerance_bits)
    N=1
    while N<max_radius:
        if c*(N+1)>2*R:
            tail=Fraction(4,3)*R**4/(c**4*N*N) if R else Fraction(0)
            if tail<=target: break
        N*=2
    if N>=max_radius: raise ArithmeticError('Weierstrass sigma tail did not reach target')
    logv=z.log(); z2=z*z
    one=ComplexBall.point(1,0,bits)
    for m,n in _canonical_lattice(N):
        w=ComplexBall.point(m,0,bits)+tau*n; w2=w*w
        if w.contains_zero(): raise ZeroDivisionError('zero lattice vector')
        u=z2/w2
        factor=one-u
        if factor.contains_zero(): raise ZeroDivisionError('sigma product factor contains zero')
        logv=logv+factor.log()+u
    return _widen(logv,tail).exp()

__all__.extend(['weierstrass_zeta','weierstrass_sigma'])
