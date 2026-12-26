"""Certified complex Riemann zeta, derivative, and argument-principle zero counts."""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import factorial

from .core import Interval, pi_interval
from .complex import ComplexBall
from .special import _bernoulli_numbers
from .complex_calculus import integrate_rectangle_boundary


def _widen(z,r):
    return ComplexBall(
        Interval.bounds(z.real.lower-r,z.real.upper+r,z.bits),
        Interval.bounds(z.imag.lower-r,z.imag.upper+r,z.bits),
    )


def _real_complex(x:Interval):
    return ComplexBall(x,Interval.point(0,x.bits))


def _n_power_minus_s(n:int,s:ComplexBall):
    ln=Interval.point(n,s.bits).log()
    return (-(s*_real_complex(ln))).exp()


@dataclass(frozen=True, slots=True)
class ZetaComplexCertificate:
    enclosure: ComplexBall
    N: int
    order: int
    remainder_bound: Fraction
    derivative: ComplexBall | None = None
    derivative_remainder_bound: Fraction | None = None


def _zeta_em(s:ComplexBall,*,tolerance_bits=None,N=16,max_order=64,want_derivative=False)->ZetaComplexCertificate:
    if not isinstance(s,ComplexBall): raise TypeError("s must be ComplexBall")
    bits=s.bits; one=ComplexBall.point(1,0,bits)
    if (s-one).contains_zero(): raise ValueError("zeta pole s=1 is contained in the input box")
    if tolerance_bits is None: tolerance_bits=max(10,min(64,bits//2))
    target=Fraction(1,1<<tolerance_bits)
    if N<2: N=2
    total=ComplexBall.point(0,0,bits)
    deriv=ComplexBall.point(0,0,bits)
    for n in range(1,N):
        term=_n_power_minus_s(n,s); total=total+term
        if want_derivative:
            lnn=_real_complex(Interval.point(n,bits).log())
            deriv=deriv-term*lnn
    lnN_i=Interval.point(N,bits).log(); lnN=_real_complex(lnN_i)
    Nms=(-s*lnN).exp(); N1ms=((one-s)*lnN).exp(); den=s-one
    total=total+N1ms/den+Nms/2
    if want_derivative:
        deriv=deriv + (-lnN*N1ms)/den - N1ms/(den*den) - lnN*Nms/2
    B=_bernoulli_numbers(2*max_order+2); p=pi_interval(bits)
    for m in range(1,max_order+1):
        P=ComplexBall.point(1,0,bits); dP=ComplexBall.point(0,0,bits)
        for j in range(0,2*m-1):
            f=s+j
            dP=dP*f+P
            P=P*f
        exponent=s+(2*m-1); termN=(-(exponent*lnN)).exp()
        coeff=Fraction(B[2*m],factorial(2*m))
        total=total+P*termN*coeff
        if want_derivative:
            deriv=deriv+(dP-P*lnN)*termN*coeff

        # Remainder uses (s)_{2m}; derivative uses its derivative.
        f=s+(2*m-1)
        P2=P*f; dP2=dP*f+P
        alpha=s.real.lower+2*m
        if alpha<=1: continue
        c=Fraction(4,1)/(2*p.lower)**(2*m)  # zeta(2m)<=2
        Npow=Interval.point(N,bits).pow_real(Interval.point(1-alpha,bits)).upper
        J0=Npow/(alpha-1)
        rem=c*P2.abs().upper*J0
        if want_derivative:
            J1=Npow*(lnN_i.upper/(alpha-1)+Fraction(1,1)/(alpha-1)**2)
            drem=c*(dP2.abs().upper*J0+P2.abs().upper*J1)
        else:
            drem=Fraction(0)
        if rem<=target and (not want_derivative or drem<=target):
            return ZetaComplexCertificate(
                _widen(total,rem),N,m,rem,
                _widen(deriv,drem) if want_derivative else None,
                drem if want_derivative else None,
            )
    raise ArithmeticError("Euler-Maclaurin zeta remainder did not reach requested bound")


def riemann_zeta_complex(s:ComplexBall,*,tolerance_bits=None,N=16,max_order=64)->ZetaComplexCertificate:
    return _zeta_em(s,tolerance_bits=tolerance_bits,N=N,max_order=max_order,want_derivative=False)


def riemann_zeta_with_derivative(s:ComplexBall,*,tolerance_bits=None,N=16,max_order=64)->ZetaComplexCertificate:
    return _zeta_em(s,tolerance_bits=tolerance_bits,N=N,max_order=max_order,want_derivative=True)


def zeta_zero_count_rectangle(real_lower,real_upper,imag_lower,imag_upper,*,bits=48,tolerance_bits=12,max_depth=18,N=12,max_order=32)->int:
    """Certified number of zeta zeros in a rectangle not containing s=1.

    Uses the argument principle integral zeta'(s)/zeta(s).  Certification fails
    conservatively if a contour cell maps through zero or if the final winding
    enclosure does not isolate one integer.
    """
    rl,ru,il,iu=map(Fraction,(real_lower,real_upper,imag_lower,imag_upper))
    if rl<=1<=ru and il<=0<=iu:
        raise ValueError("rectangle contains the pole s=1")
    def f(s):
        cert=riemann_zeta_with_derivative(s,tolerance_bits=tolerance_bits+4,N=N,max_order=max_order)
        if cert.enclosure.contains_zero():
            raise ZeroDivisionError("zeta contour image contains zero")
        return cert.derivative/cert.enclosure
    res=integrate_rectangle_boundary(f,rl,ru,il,iu,bits=bits,tolerance_bits=tolerance_bits,max_depth=max_depth)
    p=pi_interval(bits); denom=ComplexBall(Interval.point(0,bits),2*p)
    q=res.enclosure/denom
    if not q.imag.contains(0): raise ArithmeticError("zeta winding enclosure is not certifiably real")
    lo,hi=q.real.lower,q.real.upper
    ilo=(lo.numerator+lo.denominator-1)//lo.denominator
    ihi=hi.numerator//hi.denominator
    if ilo!=ihi: raise ArithmeticError("zeta winding enclosure does not isolate an integer")
    if ilo<0: raise ArithmeticError("negative zero count")
    return int(ilo)


__all__=['ZetaComplexCertificate','riemann_zeta_complex','riemann_zeta_with_derivative','zeta_zero_count_rectangle']

@dataclass(frozen=True, slots=True)
class ZetaJet2Certificate:
    value: ComplexBall
    first: ComplexBall
    second: ComplexBall
    N: int
    order: int
    remainder_bounds: tuple[Fraction, Fraction, Fraction]


class _Jet2:
    __slots__=('v','d1','d2')
    def __init__(self,v,d1=None,d2=None):
        self.v=v; bits=v.bits
        self.d1=ComplexBall.point(0,0,bits) if d1 is None else d1
        self.d2=ComplexBall.point(0,0,bits) if d2 is None else d2
    def _o(self,o):
        if isinstance(o,_Jet2): return o
        z=o if isinstance(o,ComplexBall) else ComplexBall.point(o,0,self.v.bits)
        return _Jet2(z)
    def __neg__(self): return _Jet2(-self.v,-self.d1,-self.d2)
    def __add__(self,o):
        o=self._o(o); return _Jet2(self.v+o.v,self.d1+o.d1,self.d2+o.d2)
    __radd__=__add__
    def __sub__(self,o): return self+(-self._o(o))
    def __rsub__(self,o): return self._o(o)-self
    def __mul__(self,o):
        o=self._o(o)
        return _Jet2(self.v*o.v,self.d1*o.v+self.v*o.d1,self.d2*o.v+2*self.d1*o.d1+self.v*o.d2)
    __rmul__=__mul__
    def reciprocal(self):
        inv=self.v.reciprocal(); inv2=inv*inv; inv3=inv2*inv
        return _Jet2(inv,-self.d1*inv2,2*self.d1*self.d1*inv3-self.d2*inv2)
    def __truediv__(self,o): return self*self._o(o).reciprocal()
    def __rtruediv__(self,o): return self._o(o)/self
    def exp(self):
        e=self.v.exp(); return _Jet2(e,e*self.d1,e*(self.d2+self.d1*self.d1))


def riemann_zeta_jet2(s:ComplexBall,*,tolerance_bits=None,N=16,max_order=64)->ZetaJet2Certificate:
    """Certified zeta(s), zeta'(s), zeta''(s) by Euler-Maclaurin."""
    if not isinstance(s,ComplexBall): raise TypeError('s must be ComplexBall')
    bits=s.bits; zero=ComplexBall.point(0,0,bits); onec=ComplexBall.point(1,0,bits)
    if (s-onec).contains_zero(): raise ValueError('zeta pole s=1 is contained in the input box')
    if tolerance_bits is None: tolerance_bits=max(10,min(56,bits//2))
    target=Fraction(1,1<<tolerance_bits); N=max(2,int(N))
    sj=_Jet2(s,onec,zero); total=_Jet2(zero)
    for n in range(1,N):
        ln=_real_complex(Interval.point(n,bits).log())
        total=total+(-sj*ln).exp()
    lnNi=Interval.point(N,bits).log(); lnN=_real_complex(lnNi)
    one=_Jet2(onec); Nms=(-sj*lnN).exp(); N1=((one-sj)*lnN).exp(); den=sj-one
    total=total+N1/den+Nms/2
    B=_bernoulli_numbers(2*max_order+2); p=pi_interval(bits)
    for m in range(1,max_order+1):
        P=_Jet2(onec)
        for j in range(0,2*m-1): P=P*(sj+j)
        termN=(-(sj+(2*m-1))*lnN).exp()
        total=total+P*termN*Fraction(B[2*m],factorial(2*m))
        P2=P*(sj+(2*m-1))
        alpha=s.real.lower+2*m
        if alpha<=1: continue
        c=Fraction(4,1)/(2*p.lower)**(2*m)
        Npow=Interval.point(N,bits).pow_real(Interval.point(1-alpha,bits)).upper
        d=alpha-1; L=lnNi.upper
        J0=Npow/d
        J1=Npow*(L/d+Fraction(1,d*d))
        J2=Npow*(L*L/d+2*L/(d*d)+Fraction(2,d*d*d))
        r0=c*P2.v.abs().upper*J0
        r1=c*(P2.d1.abs().upper*J0+P2.v.abs().upper*J1)
        r2=c*(P2.d2.abs().upper*J0+2*P2.d1.abs().upper*J1+P2.v.abs().upper*J2)
        if max(r0,r1,r2)<=target:
            return ZetaJet2Certificate(_widen(total.v,r0),_widen(total.d1,r1),_widen(total.d2,r2),N,m,(r0,r1,r2))
    raise ArithmeticError('Euler-Maclaurin zeta jet remainder did not reach requested bound')


@dataclass(frozen=True, slots=True)
class ZetaRootCertificate:
    center: ComplexBall
    radius: Fraction
    root_enclosure: ComplexBall
    linear_boundary_lower: Fraction
    taylor_remainder_upper: Fraction


def certify_zeta_simple_root(center, radius, *, bits=64, tolerance_bits=20, N=16, max_order=48):
    """Certify exactly one simple zeta zero in a disk by Rouche's theorem.

    ``center`` is an exact point (complex, pair, or scalar).  A square enclosing
    the disk is used to bound zeta''; the linearization at the center is compared
    with the Taylor remainder on the circular boundary.
    """
    c=_as_center=center
    if isinstance(c,ComplexBall):
        if c.real.lower!=c.real.upper or c.imag.lower!=c.imag.upper: raise ValueError('center must be a point')
        C=c.rescale(bits) if c.bits!=bits else c
    elif isinstance(c,tuple) and len(c)==2: C=ComplexBall.point(c[0],c[1],bits)
    elif isinstance(c,complex): C=ComplexBall.point(c.real,c.imag,bits)
    else: C=ComplexBall.point(c,0,bits)
    r=Fraction(radius)
    if r<=0: raise ValueError('radius must be positive')
    point=riemann_zeta_jet2(C,tolerance_bits=tolerance_bits,N=N,max_order=max_order)
    box=ComplexBall.bounds(C.real.lower-r,C.real.upper+r,C.imag.lower-r,C.imag.upper+r,bits)
    region=riemann_zeta_jet2(box,tolerance_bits=tolerance_bits,N=N,max_order=max_order)
    b_lo=point.first.abs().lower
    a_hi=point.value.abs().upper
    if b_lo<=0: raise ArithmeticError('zeta derivative is not certifiably nonzero at center')
    linear_lower=b_lo*r-a_hi
    M2=region.second.abs().upper
    remainder=M2*r*r/2
    root=C-point.value/point.first
    dist=(root-C).abs().upper
    if dist>=r: raise ArithmeticError('linearized root is not certifiably inside the disk')
    if linear_lower<=remainder:
        raise ArithmeticError('Rouche inequality not certified on the disk boundary')
    return ZetaRootCertificate(C,r,root,linear_lower,remainder)


__all__.extend(['ZetaJet2Certificate','riemann_zeta_jet2','ZetaRootCertificate','certify_zeta_simple_root'])

@dataclass(frozen=True, slots=True)
class TrivialZetaZeroCertificate:
    index: int
    zero: int
    multiplicity: int = 1
    basis: str = 'Riemann functional equation; zeta(1-s) nonzero for Re(1-s)>1'


def certify_trivial_zeta_zero(index:int)->TrivialZetaZeroCertificate:
    """Return a theorem-based certificate for the simple zero s=-2*index."""
    if isinstance(index,bool) or not isinstance(index,int) or index<1:
        raise ValueError('index must be a positive integer')
    return TrivialZetaZeroCertificate(index,-2*index,1)


def count_zeta_zeros_left_half_plane(real_lower,real_upper,imag_lower,imag_upper)->int:
    """Count all zeta zeros in an open rectangle strictly left of Re(s)=0.

    By the functional equation and Euler-product nonvanishing in Re(1-s)>1,
    the only zeros for Re(s)<0 are the simple trivial zeros -2,-4,... .
    Rectangle boundaries must not pass through a trivial zero.
    """
    rl,ru,il,iu=map(Fraction,(real_lower,real_upper,imag_lower,imag_upper))
    if not rl<ru or not il<iu or ru>=0:
        raise ValueError('requires a nonempty rectangle with real_upper<0')
    if not il<0<iu:
        return 0
    count=0
    n=1
    while -2*n>rl:
        x=Fraction(-2*n)
        if x==ru or x==rl:
            raise ValueError('rectangle boundary passes through a trivial zero')
        if rl<x<ru: count+=1
        n+=1
    return count

__all__.extend(['TrivialZetaZeroCertificate','certify_trivial_zeta_zero','count_zeta_zeros_left_half_plane'])


def hurwitz_zeta_complex(s:ComplexBall,a,*,tolerance_bits=None,N=16,max_order=64)->ZetaComplexCertificate:
    """Certified complex Hurwitz zeta(s,a), a>0 real, by Euler-Maclaurin."""
    if not isinstance(s,ComplexBall): raise TypeError('s must be ComplexBall')
    bits=s.bits; aa=Fraction(a)
    if aa<=0: raise ValueError('requires a>0')
    one=ComplexBall.point(1,0,bits)
    if (s-one).contains_zero(): raise ValueError('Hurwitz zeta pole s=1 is contained in input')
    if tolerance_bits is None: tolerance_bits=max(10,min(64,bits//2))
    target=Fraction(1,1<<tolerance_bits); N=max(1,int(N))
    total=ComplexBall.point(0,0,bits)
    for n in range(N):
        x=Interval.point(aa+n,bits); total=total+(-(s*_real_complex(x.log()))).exp()
    A=Interval.point(aa+N,bits); lnA=_real_complex(A.log())
    Ams=(-s*lnA).exp(); A1=((one-s)*lnA).exp()
    total=total+A1/(s-one)+Ams/2
    B=_bernoulli_numbers(2*max_order+2); p=pi_interval(bits)
    for m in range(1,max_order+1):
        P=ComplexBall.point(1,0,bits)
        for j in range(0,2*m-1): P=P*(s+j)
        total=total+P*(-((s+(2*m-1))*lnA)).exp()*Fraction(B[2*m],factorial(2*m))
        P2=P*(s+(2*m-1)); alpha=s.real.lower+2*m
        if alpha<=1: continue
        c=Fraction(4,1)/(2*p.lower)**(2*m)
        Apow=A.pow_real(Interval.point(1-alpha,bits)).upper
        rem=c*P2.abs().upper*Apow/(alpha-1)
        if rem<=target:
            return ZetaComplexCertificate(_widen(total,rem),N,m,rem)
    raise ArithmeticError('Hurwitz Euler-Maclaurin remainder did not reach requested bound')


def dirichlet_l_complex(s:ComplexBall, character, *, tolerance_bits=None,N=16,max_order=64)->ZetaComplexCertificate:
    """Certified L(s,chi) for an explicit periodic complex character table.

    ``character`` lists chi(1),...,chi(q).  Values may be exact scalars, pairs,
    or ComplexBall boxes.  The identity L=q^-s sum_r chi(r) zeta(s,r/q) is used.
    """
    if not isinstance(s,ComplexBall): raise TypeError('s must be ComplexBall')
    bits=s.bits; chi=list(character); q=len(chi)
    if q<1: raise ValueError('character table must be nonempty')
    vals=[]
    for v in chi:
        if isinstance(v,ComplexBall): vals.append(v)
        elif isinstance(v,tuple) and len(v)==2: vals.append(ComplexBall.point(v[0],v[1],bits))
        elif isinstance(v,complex): vals.append(ComplexBall.point(v.real,v.imag,bits))
        else: vals.append(ComplexBall.point(v,0,bits))
    tol=tolerance_bits or max(10,min(56,bits//2))
    total=ComplexBall.point(0,0,bits); tails=Fraction(0); terms=0; order=0
    for r,c in enumerate(vals,1):
        if c.real.lo==c.real.hi==0 and c.imag.lo==c.imag.hi==0: continue
        h=hurwitz_zeta_complex(s,Fraction(r,q),tolerance_bits=tol+4,N=N,max_order=max_order)
        total=total+c*h.enclosure; tails+=c.abs().upper*h.remainder_bound; terms+=h.N; order=max(order,h.order)
    scale=(-s*_real_complex(Interval.point(q,bits).log())).exp()
    out=scale*total; tail=scale.abs().upper*tails
    return ZetaComplexCertificate(_widen(out,tail),terms,order,tail)

__all__.extend(['hurwitz_zeta_complex','dirichlet_l_complex'])

@dataclass(frozen=True, slots=True)
class ZetaIsolationCertificate:
    center: ComplexBall
    radius: Fraction
    rouche: ZetaRootCertificate
    iterations: int

    @property
    def box(self):
        c=self.center; r=self.radius
        return ComplexBall.bounds(c.real.lower-r,c.real.upper+r,c.imag.lower-r,c.imag.upper+r,c.bits)


def isolate_zeta_simple_root(center, initial_radius, *, target_radius=None, bits=80,
                             tolerance_bits=20, N=24, max_order=80, max_iter=24):
    """Adaptively certify a simple zeta zero near an approximate center.

    Each accepted step is an independent Rouche certificate.  Failed trial
    disks are discarded.  After a successful disk, the affine Newton estimate
    is used only as a heuristic center for a smaller *newly certified* disk.
    Thus no uncertified Newton inclusion is relied upon.
    """
    if isinstance(center,ComplexBall):
        if center.real.lower!=center.real.upper or center.imag.lower!=center.imag.upper:
            raise ValueError('center must be a point')
        C=center.rescale(bits) if center.bits!=bits else center
    elif isinstance(center,tuple) and len(center)==2:
        rr=Interval.point(center[0],bits); ii=Interval.point(center[1],bits)
        C=ComplexBall(Interval((rr.lo+rr.hi)//2,(rr.lo+rr.hi)//2,bits),
                      Interval((ii.lo+ii.hi)//2,(ii.lo+ii.hi)//2,bits))
    elif isinstance(center,complex):
        rr=Interval.point(center.real,bits); ii=Interval.point(center.imag,bits)
        C=ComplexBall(Interval((rr.lo+rr.hi)//2,(rr.lo+rr.hi)//2,bits),
                      Interval((ii.lo+ii.hi)//2,(ii.lo+ii.hi)//2,bits))
    else:
        rr=Interval.point(center,bits)
        C=ComplexBall(Interval((rr.lo+rr.hi)//2,(rr.lo+rr.hi)//2,bits),Interval(0,0,bits))
    r=Fraction(initial_radius)
    if r<=0: raise ValueError('initial_radius must be positive')
    target=Fraction(target_radius) if target_radius is not None else r
    if target<=0: raise ValueError('target_radius must be positive')
    last=None
    for it in range(1,max_iter+1):
        try:
            cert=certify_zeta_simple_root(C,r,bits=bits,tolerance_bits=tolerance_bits,N=N,max_order=max_order)
            last=ZetaIsolationCertificate(C,r,cert,it)
            if r<=target:
                return last
            # Recenter on the certified affine Newton estimate, but require a
            # fresh Rouche proof at the next radius before accepting it.
            nr=cert.root_enclosure
            # Choose an exactly representable dyadic center on the current grid.
            cr=(nr.real.lo+nr.real.hi)//2; ci=(nr.imag.lo+nr.imag.hi)//2
            C=ComplexBall(Interval(cr,cr,bits),Interval(ci,ci,bits))
            r=max(target,r/4)
        except ArithmeticError:
            r/=2
            if r<target:
                break
    if last is not None and last.radius<=target:
        return last
    raise ArithmeticError('failed to certify a zeta simple-root disk at requested radius')


__all__.extend(['ZetaIsolationCertificate','isolate_zeta_simple_root'])
