"""Validated complex path integration and argument-principle root counting."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .core import Interval, pi_interval
from .complex import ComplexBall
from .polynomial import Polynomial


@dataclass(frozen=True, slots=True)
class ComplexIntegralResult:
    enclosure: ComplexBall
    subintervals: int
    max_depth_reached: bool


def _as_point(z, bits):
    if isinstance(z, ComplexBall):
        if z.bits != bits:
            return z.rescale(bits)
        return z
    if isinstance(z, complex):
        return ComplexBall.point(z.real, z.imag, bits)
    if isinstance(z, tuple) and len(z) == 2:
        return ComplexBall.point(z[0], z[1], bits)
    return ComplexBall.point(z, 0, bits)


def integrate_segment(func, start, end, *, bits=128, tolerance_bits=None, max_depth=24) -> ComplexIntegralResult:
    """Rigorous integral of a complex inclusion function along a straight segment.

    ``func(Z)`` must enclose f(z) for every z in rectangular box ``Z``.  The
    segment z(t)=a+t(b-a), t in [0,1], is subdivided and each contribution is
    enclosed directly by range multiplication.  This is slower than Arb's
    Gauss-Legendre machinery but has a small and transparent proof obligation.
    """
    a = _as_point(start, bits)
    b = _as_point(end, bits)
    # Endpoints for a path must be exact boxes, otherwise the path itself is
    # ambiguous.  We permit narrow boxes but integrate the whole connecting tube.
    dz = b - a
    if tolerance_bits is None:
        tolerance_bits = max(10, bits//2)
    target = Fraction(1, 1 << tolerance_bits)
    total = ComplexBall.point(0,0,bits)
    count = 0
    hit = False
    stack=[(Fraction(0),Fraction(1),0)]
    while stack:
        lo,hi,depth=stack.pop()
        t=Interval.bounds(lo,hi,bits)
        tz=ComplexBall(t,Interval.point(0,bits))
        z=a+dz*tz
        try:
            fz=func(z)
            if not isinstance(fz,ComplexBall) or fz.bits!=bits:
                raise TypeError('integrand must return same-precision ComplexBall')
            g=fz*dz
            w=hi-lo
            contrib=g*w
            uncertainty=w*(g.real.width+g.imag.width)
            acceptable=uncertainty<=target
        except (ZeroDivisionError, ValueError):
            acceptable=False
            contrib=None
        if acceptable or depth>=max_depth:
            if contrib is None:
                raise ArithmeticError('complex integrand remained singular/indeterminate at maximum subdivision depth')
            total=total+contrib
            count+=1
            hit=hit or depth>=max_depth
        else:
            mid=(lo+hi)/2
            stack.append((mid,hi,depth+1)); stack.append((lo,mid,depth+1))
    return ComplexIntegralResult(total,count,hit)


def integrate_path(func, points, *, bits=128, tolerance_bits=None, max_depth=24) -> ComplexIntegralResult:
    pts=list(points)
    if len(pts)<2: raise ValueError('path requires at least two points')
    total=ComplexBall.point(0,0,bits); count=0; hit=False
    for a,b in zip(pts,pts[1:]):
        r=integrate_segment(func,a,b,bits=bits,tolerance_bits=tolerance_bits,max_depth=max_depth)
        total=total+r.enclosure; count+=r.subintervals; hit=hit or r.max_depth_reached
    return ComplexIntegralResult(total,count,hit)


def integrate_rectangle_boundary(func, real_lower, real_upper, imag_lower, imag_upper, *, bits=128, tolerance_bits=None, max_depth=24):
    rl,ru,il,iu=map(Fraction,(real_lower,real_upper,imag_lower,imag_upper))
    if not rl<ru or not il<iu: raise ValueError('rectangle must have positive width and height')
    pts=[(rl,il),(ru,il),(ru,iu),(rl,iu),(rl,il)]
    return integrate_path(func,pts,bits=bits,tolerance_bits=tolerance_bits,max_depth=max_depth)


def _poly_eval_complex(poly: Polynomial, z: ComplexBall) -> ComplexBall:
    if poly.bits!=z.bits: raise ValueError('precision mismatch')
    acc=ComplexBall.point(0,0,z.bits)
    for c in reversed(poly.coeffs):
        cc=c if isinstance(c,ComplexBall) else ComplexBall(c,Interval.point(0,z.bits))
        acc=acc*z+cc
    return acc


def polynomial_root_count_rectangle(poly: Polynomial, real_lower, real_upper, imag_lower, imag_upper, *, tolerance_bits=None, max_depth=28) -> int:
    """Certified count of polynomial zeros inside a rectangle by the argument principle.

    The rectangle boundary must contain no root.  Certification succeeds only
    when the enclosure of (2*pi*i)^-1 integral p'/p contains exactly one integer
    on the real axis and a small imaginary interval containing zero.
    """
    if not isinstance(poly,Polynomial): raise TypeError('poly must be Polynomial')
    bits=poly.bits
    dp=poly.derivative()
    def f(z):
        pz=_poly_eval_complex(poly,z)
        if pz.contains_zero():
            raise ZeroDivisionError('polynomial image contains zero on contour cell')
        return _poly_eval_complex(dp,z)/pz
    res=integrate_rectangle_boundary(f,real_lower,real_upper,imag_lower,imag_upper,bits=bits,tolerance_bits=tolerance_bits or max(16,bits//2),max_depth=max_depth)
    two_pi=2*pi_interval(bits)
    denom=ComplexBall(Interval.point(0,bits),two_pi)
    q=res.enclosure/denom
    # integral/(2*pi*i) should be a real integer.
    if not q.imag.contains(0):
        raise ArithmeticError('argument-principle enclosure does not certify real root count')
    lo=q.real.lower; hi=q.real.upper
    import math
    ilo=(lo.numerator + lo.denominator - 1)//lo.denominator
    ihi=hi.numerator//hi.denominator
    if ilo!=ihi:
        raise ArithmeticError('argument-principle enclosure does not isolate a unique integer count')
    if ilo<0:
        raise ArithmeticError('certified root count unexpectedly negative')
    return int(ilo)


@dataclass(frozen=True, slots=True)
class ComplexRootBox:
    real_lower: Fraction
    real_upper: Fraction
    imag_lower: Fraction
    imag_upper: Fraction
    count: int = 1

    @property
    def width(self): return self.real_upper-self.real_lower
    @property
    def height(self): return self.imag_upper-self.imag_lower


def isolate_complex_roots(poly: Polynomial, real_lower, real_upper, imag_lower, imag_upper, *, target_bits=20, max_boxes=10000, max_depth=28):
    """Certified rectangle subdivision using argument-principle root counts.

    This is a functional, deliberately conservative analogue of acb_poly root
    isolation.  It is not intended to match Arb's high-performance root solver.
    """
    target=Fraction(1,1<<target_bits)
    stack=[(Fraction(real_lower),Fraction(real_upper),Fraction(imag_lower),Fraction(imag_upper))]
    out=[]; seen=0
    while stack:
        rl,ru,il,iu=stack.pop(); seen+=1
        if seen>max_boxes: raise ArithmeticError('complex root isolation exceeded max_boxes')
        c=polynomial_root_count_rectangle(poly,rl,ru,il,iu,max_depth=max_depth)
        if c==0: continue
        if c==1 and max(ru-rl,iu-il)<=target:
            out.append(ComplexRootBox(rl,ru,il,iu,1)); continue
        # Split along the longer dimension.  If a root lies exactly on the
        # internal split, argument-principle certification can fail; use a 3/7
        # split rather than a dyadic midpoint to reduce systematic coincidences.
        if (ru-rl)>=(iu-il):
            s=rl+Fraction(3,7)*(ru-rl)
            stack.append((s,ru,il,iu)); stack.append((rl,s,il,iu))
        else:
            s=il+Fraction(3,7)*(iu-il)
            stack.append((rl,ru,s,iu)); stack.append((rl,ru,il,s))
    out.sort(key=lambda b:(b.real_lower,b.imag_lower))
    return out


__all__=['ComplexIntegralResult','integrate_segment','integrate_path','integrate_rectangle_boundary','polynomial_root_count_rectangle','ComplexRootBox','isolate_complex_roots']


def refine_polynomial_root_interval_newton(poly: Polynomial, box: ComplexRootBox, *, max_iter=20):
    """Refine and certify a unique complex polynomial root by interval Newton.

    Let Z be the current rectangle and m its midpoint.  The complex interval
    Newton image is N = m - p(m)/p'(Z).  If N is strictly contained in Z, the
    standard interval-Newton inclusion theorem certifies exactly one zero in Z.
    Intersections are repeated to sharpen the box.  The derivative enclosure
    must exclude zero.
    """
    if not isinstance(poly,Polynomial) or not isinstance(box,ComplexRootBox):
        raise TypeError('expected Polynomial and ComplexRootBox')
    bits=poly.bits
    dp=poly.derivative()
    Z=ComplexBall.bounds(box.real_lower,box.real_upper,box.imag_lower,box.imag_upper,bits)
    certified=False
    for _ in range(max_iter):
        m=ComplexBall.point(Z.real.midpoint,Z.imag.midpoint,bits)
        fm=_poly_eval_complex(poly,m)
        dfZ=_poly_eval_complex(dp,Z)
        if dfZ.contains_zero():
            break
        N=m-fm/dfZ
        if Z.real.strictly_contains_interval(N.real) and Z.imag.strictly_contains_interval(N.imag):
            certified=True
        rl=max(Z.real.lower,N.real.lower); ru=min(Z.real.upper,N.real.upper)
        il=max(Z.imag.lower,N.imag.lower); iu=min(Z.imag.upper,N.imag.upper)
        if rl>ru or il>iu:
            raise ArithmeticError('interval Newton produced an empty intersection')
        NZ=ComplexBall.bounds(rl,ru,il,iu,bits)
        if NZ.real.lo==Z.real.lo and NZ.real.hi==Z.real.hi and NZ.imag.lo==Z.imag.lo and NZ.imag.hi==Z.imag.hi:
            break
        Z=NZ
    out=ComplexRootBox(Z.real.lower,Z.real.upper,Z.imag.lower,Z.imag.upper,1 if certified else box.count)
    return out,certified


__all__.append('refine_polynomial_root_interval_newton')
