"""Production-oriented complex polynomial root candidates plus rigorous validation.

The numerical phase is deliberately heuristic.  Candidate points are initialized
from an approximate Newton polygon and refined by simultaneous
Weierstrass--Durand--Kerner (WDK) iteration using Python complex arithmetic.

The proof phase is independent.  For a degree-n complex-ball polynomial f and a
point m with f'(m) excluding zero, the Kobel inclusion radius

    rho = n * sup |f(m)| / inf |f'(m)|

contains at least one zero of every polynomial represented by f.  If n such
disks are pairwise disjoint and the leading coefficient excludes zero, degree
counting proves that each disk contains exactly one root and all roots are
accounted for.

This module does not attach any correctness claim to WDK convergence itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import atan2, cos, isfinite, isqrt, log2, sin, tau

# CPython 3.10 does not provide math.exp2.  This function is used only for
# heuristic Newton-polygon starting radii.  The certified inclusion logic
# downstream does not use these floating-point starts as proof data.
try:
    from math import exp2
except ImportError:  # Python 3.10 compatibility
    def exp2(x):
        return 2.0 ** x

from .complex import ComplexBall
from .core import Interval
from .polynomial import Polynomial


def _as_complex_coeff(c, bits):
    if isinstance(c, ComplexBall):
        return c if c.bits == bits else c.rescale(bits)
    if isinstance(c, Interval):
        x = c if c.bits == bits else c.rescale(bits)
        return ComplexBall(x, Interval.point(0, bits))
    if isinstance(c, complex):
        return ComplexBall.point(c.real, c.imag, bits)
    return ComplexBall.point(c, 0, bits)


def _nearest_dyadic(x: Fraction, bits: int) -> Fraction:
    x=Fraction(x); s=1 << bits; q=x*s
    n=q.numerator//q.denominator; rem=q-n
    if rem>Fraction(1,2): n+=1
    return Fraction(n,s)


def _point(center, bits):
    if isinstance(center,ComplexBall):
        re,im=center.real.midpoint,center.imag.midpoint
    elif isinstance(center,complex):
        re,im=Fraction(center.real),Fraction(center.imag)
    elif isinstance(center,tuple) and len(center)==2:
        re,im=Fraction(center[0]),Fraction(center[1])
    else:
        re,im=Fraction(center),Fraction(0)
    re=_nearest_dyadic(re,bits); im=_nearest_dyadic(im,bits)
    return ComplexBall.point(re,im,bits)


def _midpoint_complex(c):
    if isinstance(c,ComplexBall):
        return complex(float(c.real.midpoint),float(c.imag.midpoint))
    if isinstance(c,Interval):
        return complex(float(c.midpoint),0.0)
    return complex(c)


def _poly_midpoint_float(poly: Polynomial):
    return [_midpoint_complex(c) for c in poly.coeffs]


def _poly_eval_float(coeffs,z):
    y=0j
    for c in reversed(coeffs): y=y*z+c
    return y


def _upper_newton_hull(coeffs):
    """Heuristic upper convex hull of (k, log2 |a_k|) midpoint data."""
    pts=[]
    for k,a in enumerate(coeffs):
        aa=abs(a)
        if aa>0 and isfinite(aa):
            pts.append((k,log2(aa)))
    if len(pts)<2 or pts[-1][0] != len(coeffs)-1:
        return []
    hull=[]
    for p in pts:
        while len(hull)>=2:
            (x1,y1),(x2,y2)=hull[-2],hull[-1]
            x3,y3=p
            # Upper concave hull has nonincreasing slopes.
            if (x2-x1)*(y3-y2) - (y2-y1)*(x3-x2) > 0:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def newton_polygon_initial_roots(poly: Polynomial):
    """Heuristic root starts from midpoint-coefficient Newton-polygon circles."""
    if not isinstance(poly,Polynomial): raise TypeError('poly must be Polynomial')
    n=poly.degree
    if n<=0: return tuple()
    c=_poly_midpoint_float(poly)
    if c[-1]==0: raise ArithmeticError('midpoint leading coefficient is zero')
    hull=_upper_newton_hull(c)
    starts=[]
    if hull and hull[0][0]==0 and hull[-1][0]==n:
        group=0
        for (k0,y0),(k1,y1) in zip(hull,hull[1:]):
            m=k1-k0
            if m<=0: continue
            lr=(y0-y1)/m
            try: r=exp2(lr)
            except OverflowError: r=float('inf')
            if not isfinite(r) or r<=0: break
            # Offset each circle and distribute points uniformly.  The irrational-
            # looking constants are only symmetry breakers, never proof data.
            offset=tau*(0.371 + 0.173*group)/max(1,m)
            for j in range(m):
                th=offset+tau*j/m
                starts.append(r*complex(cos(th),sin(th)))
            group+=1
        if len(starts)==n:
            return tuple(starts)
    # Robust fallback to a Cauchy circle.
    lead=abs(c[-1]); R=1.0+max((abs(a)/lead for a in c[:-1]),default=0.0)
    return tuple(R*complex(cos(tau*(j+0.371)/n),sin(tau*(j+0.371)/n)) for j in range(n))


@dataclass(frozen=True, slots=True)
class WDKApproximation:
    roots: tuple[complex,...]
    converged: bool
    iterations: int
    max_correction: float


def approx_roots_wdk(poly: Polynomial, *, initial=None, maxiter=None, tol=1e-14, damping=True):
    """Simultaneous midpoint WDK candidate generator.  NOT a certificate."""
    if not isinstance(poly,Polynomial): raise TypeError('poly must be Polynomial')
    n=poly.degree
    if n<=0: return WDKApproximation(tuple(),True,0,0.0)
    c=_poly_midpoint_float(poly); an=c[-1]
    if an==0: raise ArithmeticError('midpoint leading coefficient is zero')
    roots=list(newton_polygon_initial_roots(poly) if initial is None else initial)
    if len(roots)!=n: raise ValueError('initial root count mismatch')
    if maxiter is None: maxiter=max(150,2*n+40)
    maxcorr=float('inf'); converged=False
    scale=max(1.0,max(abs(z) for z in roots))
    for it in range(1,int(maxiter)+1):
        new=roots[:]; maxcorr=0.0
        for i,zi in enumerate(roots):
            den=an
            for j,zj in enumerate(roots):
                if i!=j: den*=zi-zj
            if den==0:
                zi += complex(1e-12*(i+1),-1e-12*(i+2))
                den=an
                for j,zj in enumerate(roots):
                    if i!=j: den*=zi-zj
            delta=_poly_eval_float(c,zi)/den
            if damping and abs(delta)>0.5*max(1.0,abs(zi)):
                delta*=0.5*max(1.0,abs(zi))/abs(delta)
            new[i]=zi-delta
            maxcorr=max(maxcorr,abs(delta))
        roots=new
        scale=max(1.0,max(abs(z) for z in roots))
        if maxcorr <= tol*scale:
            converged=True
            return WDKApproximation(tuple(roots),True,it,maxcorr)
    return WDKApproximation(tuple(roots),converged,int(maxiter),maxcorr)


@dataclass(frozen=True, slots=True)
class KobelRootDisk:
    center: ComplexBall
    radius: Fraction
    degree: int
    value_upper: Fraction
    derivative_lower: Fraction

    def contains(self,real,imag=0):
        x,y=Fraction(real),Fraction(imag)
        cx,cy=self.center.real.lower,self.center.imag.lower
        return (x-cx)*(x-cx)+(y-cy)*(y-cy) <= self.radius*self.radius

    def rectangle(self):
        c=self.center; r=self.radius
        return ComplexBall.bounds(c.real.lower-r,c.real.upper+r,c.imag.lower-r,c.imag.upper+r,c.bits)


def _poly_value_derivative(P: Polynomial, z):
    """Simultaneous Horner evaluation of P and P' with certified balls."""
    coeffs=P.coeffs
    b=coeffs[-1]
    c=b*0
    for a in reversed(coeffs[:-1]):
        c=c*z+b
        b=b*z+a
    return b,c


def _ceil_div_pow2(x: int, bits: int) -> int:
    """ceil(x / 2**bits) for signed integers."""
    return -((-x) >> bits)


def _mul_interval_point_raw(lo: int, hi: int, q: int, bits: int) -> tuple[int, int]:
    """Outward product of [lo,hi]/2**bits with exact q/2**bits."""
    if q >= 0:
        a, b = lo*q, hi*q
    else:
        a, b = hi*q, lo*q
    return a >> bits, _ceil_div_pow2(b, bits)


def _complex_mul_point_raw(v, zr: int, zi: int, bits: int):
    """Multiply a raw complex rectangle by an exact fixed-grid point."""
    rlo,rhi,ilo,ihi=v
    arlo,arhi=_mul_interval_point_raw(rlo,rhi,zr,bits)
    bilo,bihi=_mul_interval_point_raw(ilo,ihi,zi,bits)
    ailo,aihi=_mul_interval_point_raw(rlo,rhi,zi,bits)
    brlo,brhi=_mul_interval_point_raw(ilo,ihi,zr,bits)
    return arlo-bihi, arhi-bilo, ailo+brlo, aihi+brhi


def _raw_coefficients(P: Polynomial):
    """Return raw integer rectangles for a complex polynomial at one precision."""
    return tuple((c.real.lo,c.real.hi,c.imag.lo,c.imag.hi) for c in P.coeffs)


def _poly_value_derivative_point_raw(raw_coeffs, zr: int, zi: int, bits: int):
    """Fused certified Horner evaluation at an exact complex grid point.

    This removes temporary Interval/ComplexBall allocation from the Kobel hot
    path.  The arithmetic is identical outward fixed-point arithmetic.
    """
    b=raw_coeffs[-1]
    c=(0,0,0,0)
    for a in reversed(raw_coeffs[:-1]):
        cm=_complex_mul_point_raw(c,zr,zi,bits)
        c=(cm[0]+b[0],cm[1]+b[1],cm[2]+b[2],cm[3]+b[3])
        bm=_complex_mul_point_raw(b,zr,zi,bits)
        b=(bm[0]+a[0],bm[1]+a[1],bm[2]+a[2],bm[3]+a[3])
    return b,c


def _rect_abs_bounds_raw(v, bits: int) -> tuple[Fraction,Fraction]:
    """Rigorous modulus bounds for a raw complex rectangle.

    For an axis-aligned rectangle, the nearest and farthest Euclidean distances
    from the origin are obtained independently on each coordinate.  Integer
    square roots then give exact outward bounds on the same binary grid.
    """
    rlo,rhi,ilo,ihi=v
    rmin=0 if rlo <= 0 <= rhi else min(abs(rlo),abs(rhi))
    imin=0 if ilo <= 0 <= ihi else min(abs(ilo),abs(ihi))
    rmax=max(abs(rlo),abs(rhi)); imax=max(abs(ilo),abs(ihi))
    nlo=rmin*rmin+imin*imin
    nhi=rmax*rmax+imax*imax
    qlo=isqrt(nlo)
    qhi=isqrt(nhi)
    if qhi*qhi < nhi:
        qhi += 1
    s=1 << bits
    return Fraction(qlo,s), Fraction(qhi,s)


def _kobel_prepared(P: Polynomial, center, n: int, bits: int, raw_coeffs=None):
    C=_point(center,bits)
    raw=_raw_coefficients(P) if raw_coeffs is None else raw_coeffs
    f,fp=_poly_value_derivative_point_raw(raw,C.real.lo,C.imag.lo,bits)
    _,vu=_rect_abs_bounds_raw(f,bits)
    dl,_=_rect_abs_bounds_raw(fp,bits)
    if dl<=0:
        raise ArithmeticError("f'(center) is not certifiably nonzero")
    rho=Fraction(n)*vu/dl
    return KobelRootDisk(C,rho,n,vu,dl)


def kobel_root_inclusion(poly: Polynomial, center, *, guard_bits=32):
    """Certified disk containing at least one root of every represented polynomial."""
    if not isinstance(poly,Polynomial): raise TypeError('poly must be Polynomial')
    n=poly.degree
    if n<=0: raise ValueError('constant polynomial has no root inclusion disk')
    bits=min(1_000_000,poly.bits+max(8,int(guard_bits))+2)
    P=Polynomial([_as_complex_coeff(c,bits) for c in poly.coeffs],bits=bits,complex_=True)
    if P.coeffs[-1].contains_zero():
        raise ArithmeticError('leading coefficient contains zero; degree is not fixed')
    return _kobel_prepared(P,center,n,bits)


def _radius_scaled_up(d:KobelRootDisk):
    bits=d.center.bits
    num=d.radius.numerator << bits
    den=d.radius.denominator
    return (num + den - 1)//den

def _disjoint(a:KobelRootDisk,b:KobelRootDisk):
    # Kobel centers are exact fixed-grid points.  Compare on that integer grid
    # after rounding each radius upward, giving an exact sufficient condition.
    if a.center.bits==b.center.bits:
        ac=a.center; bc=b.center
        if (ac.real.lo==ac.real.hi and ac.imag.lo==ac.imag.hi and
            bc.real.lo==bc.real.hi and bc.imag.lo==bc.imag.hi):
            dx=ac.real.lo-bc.real.lo; dy=ac.imag.lo-bc.imag.lo
            rr=_radius_scaled_up(a)+_radius_scaled_up(b)
            return dx*dx+dy*dy > rr*rr
    dx=a.center.real.lower-b.center.real.lower
    dy=a.center.imag.lower-b.center.imag.lower
    return dx*dx+dy*dy > (a.radius+b.radius)**2


@dataclass(frozen=True, slots=True)
class ValidatedRootSet:
    disks: tuple[KobelRootDisk,...]
    isolated_count: int
    degree: int
    all_roots_isolated: bool


def validate_root_candidates_kobel(poly: Polynomial, candidates, *, guard_bits=32):
    """Validate candidate roots independently using Kobel inclusion disks.

    Every returned disk contains at least one root for every represented
    polynomial.  A disk is counted as isolated if it is disjoint from all other
    returned inclusion disks.  If all degree-many disks are isolated, each
    contains exactly one root and all roots are accounted for.
    """
    cand=list(candidates); n=poly.degree
    if len(cand)!=n: raise ValueError('candidate count must equal polynomial degree')
    bits=min(1_000_000,poly.bits+max(8,int(guard_bits))+2)
    P=Polynomial([_as_complex_coeff(c,bits) for c in poly.coeffs],bits=bits,complex_=True)
    if P.coeffs[-1].contains_zero():
        raise ArithmeticError('leading coefficient contains zero; degree is not fixed')
    raw=_raw_coefficients(P)
    disks=[_kobel_prepared(P,z,n,bits,raw) for z in cand]
    isolated=[]
    # Pairwise disjointness table, each pair proved only once.
    ok=[True]*n
    for i in range(n):
        for j in range(i):
            if not _disjoint(disks[i],disks[j]):
                ok[i]=False; ok[j]=False
    isolated=[i for i,v in enumerate(ok) if v]
    # Put isolated roots first, mirroring mature root validators.
    iso_set=set(isolated)
    order=isolated+[i for i in range(n) if i not in iso_set]
    out=tuple(disks[i] for i in order)
    return ValidatedRootSet(out,len(isolated),n,len(isolated)==n)


def find_roots_wdk_certified(poly:Polynomial,*,guard_bits=32,maxiter=None,tol=1e-14,retries=4):
    """Heuristic WDK approximation followed by rigorous Kobel validation."""
    init=None; last=None
    for q in range(max(1,int(retries))):
        ap=approx_roots_wdk(poly,initial=init,maxiter=(maxiter or max(150,2*poly.degree+40))*(q+1),tol=tol/(10**q))
        last=validate_root_candidates_kobel(poly,ap.roots,guard_bits=guard_bits)
        if last.all_roots_isolated:
            return ap,last
        init=ap.roots
    return ap,last


__all__=[
    'WDKApproximation','KobelRootDisk','ValidatedRootSet',
    'newton_polygon_initial_roots','approx_roots_wdk','kobel_root_inclusion',
    'validate_root_candidates_kobel','find_roots_wdk_certified',
]
