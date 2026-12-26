"""Certified complex special functions built on rectangular complex balls.

These are transparent reference algorithms.  They favor explicit enclosures over
speed and intentionally support a smaller domain than FLINT's acb_hypgeom.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import factorial

from .core import Interval, pi_interval
from .complex import ComplexBall
from .complex_calculus import integrate_segment


def _abs_upper(z: ComplexBall) -> Fraction:
    return z.abs().upper


def _widen(z: ComplexBall, radius: Fraction) -> ComplexBall:
    return ComplexBall(
        Interval.bounds(z.real.lower-radius,z.real.upper+radius,z.bits),
        Interval.bounds(z.imag.lower-radius,z.imag.upper+radius,z.bits),
    )


def _as_complex(value, bits):
    if isinstance(value,ComplexBall):
        if value.bits!=bits: raise ValueError("precision mismatch")
        return value
    if isinstance(value,tuple) and len(value)==2:
        return ComplexBall.point(value[0],value[1],bits)
    if isinstance(value,complex):
        return ComplexBall.point(value.real,value.imag,bits)
    return ComplexBall.point(value,0,bits)


@dataclass(frozen=True, slots=True)
class ComplexSpecialCertificate:
    enclosure: ComplexBall
    terms: int
    tail_bound: Fraction


def hypergeometric_pfq_complex(a_params,b_params,z: ComplexBall,*,tolerance_bits=None,max_terms=100000)->ComplexSpecialCertificate:
    """Certified generalized pFq for complex boxes by direct series.

    Parameters may be exact scalars or ComplexBall enclosures.  The proof covers
    p<=q everywhere and p=q+1 when a uniform future term ratio is <1.  This gives
    a rigorous direct-series region and also serves as a kernel for continuation
    formulas.
    """
    if not isinstance(z,ComplexBall): raise TypeError("z must be ComplexBall")
    bits=z.bits
    a=tuple(_as_complex(v,bits) for v in a_params)
    b=tuple(_as_complex(v,bits) for v in b_params)
    p,q=len(a),len(b)
    if p>q+1: raise ValueError("direct pFq series diverges for p>q+1")
    if tolerance_bits is None: tolerance_bits=max(12,min(96,bits//2))
    target=Fraction(1,1<<tolerance_bits)
    r=_abs_upper(z)
    total=ComplexBall.point(1,0,bits)
    term=ComplexBall.point(1,0,bits)
    A=[_abs_upper(v) for v in a]
    B=[_abs_upper(v) for v in b]
    for n in range(max_terms):
        ratio=z/(n+1)
        for aa in a: ratio=ratio*(aa+n)
        for bb in b:
            den=bb+n
            if den.contains_zero(): raise ZeroDivisionError("denominator Pochhammer factor contains zero")
            ratio=ratio/den
        term=term*ratio
        total=total+term
        N=n+1
        if any(N<=bj for bj in B):
            continue
        qcap=r
        for aa in A: qcap*=1+aa/Fraction(N)
        for bb in B: qcap/=1-bb/Fraction(N)
        power=q+1-p
        if power>0: qcap/=N**power
        if qcap<1:
            mag=_abs_upper(term)
            tail=mag*qcap/(1-qcap)
            if tail<=target:
                return ComplexSpecialCertificate(_widen(total,tail),N,tail)
    raise ArithmeticError("complex pFq series did not reach requested tail bound")


def hyp1f1_complex(a,b,z: ComplexBall,**kwargs)->ComplexSpecialCertificate:
    return hypergeometric_pfq_complex([a],[b],z,**kwargs)


def hyp2f1_complex(a,b,c,z: ComplexBall,*,tolerance_bits=None,max_terms=100000)->ComplexSpecialCertificate:
    """Certified Gauss 2F1 with a direct series or a Pfaff continuation.

    The continuation uses
      2F1(a,b;c;z)=(1-z)^(-a) 2F1(a,c-b;c,z/(z-1)).
    It is applied only when the transformed argument has a certifiable modulus
    below one and the principal branch of (1-z)^(-a) is well defined on the box.
    """
    if not isinstance(z,ComplexBall): raise TypeError("z must be ComplexBall")
    bits=z.bits
    aa=_as_complex(a,bits); bb=_as_complex(b,bits); cc=_as_complex(c,bits)
    if _abs_upper(z)<1:
        return hypergeometric_pfq_complex([aa,bb],[cc],z,tolerance_bits=tolerance_bits,max_terms=max_terms)
    one=ComplexBall.point(1,0,bits)
    omz=one-z
    if omz.contains_zero(): raise ValueError("continuation crosses z=1 singularity")
    w=z/(z-one)
    if _abs_upper(w)>=1:
        raise ValueError("available Pfaff continuation does not map this box inside the direct-series disk")
    inner=hypergeometric_pfq_complex([aa,cc-bb],[cc],w,tolerance_bits=tolerance_bits,max_terms=max_terms)
    pref=(-aa*omz.log()).exp()
    out=pref*inner.enclosure
    # prefactor multiplication already propagates the inner enclosure.  The
    # explicit scalar tail is retained only as metadata.
    return ComplexSpecialCertificate(out,inner.terms,inner.tail_bound)


def gamma_complex(z: ComplexBall,*,tolerance_bits=None,max_depth=24,max_T=4096)->ComplexSpecialCertificate:
    """Certified Gamma(z) for Re(z)>0 by the Euler integral.

    The omitted [0,delta] and [T,infinity) pieces are bounded in absolute value.
    The finite middle integral is handled by the independent complex inclusion
    integrator.  This is slow but provides a compact proof path.
    """
    if not isinstance(z,ComplexBall): raise TypeError("z must be ComplexBall")
    if z.real.lower<=0: raise ValueError("current Euler-integral gamma requires Re(z)>0")
    bits=z.bits
    if tolerance_bits is None: tolerance_bits=max(10,min(48,bits//3))
    target=Fraction(1,1<<tolerance_bits)
    sigma_lo=z.real.lower; sigma_hi=z.real.upper

    delta=Fraction(1,2)
    while True:
        near=Interval.point(delta,bits).pow_real(Interval.point(sigma_lo,bits)).upper/sigma_lo
        if near<=target/4: break
        delta/=2
        if delta < Fraction(1,1<<4096): raise ArithmeticError("gamma near-zero tail could not be reduced")

    a=max(Fraction(0),sigma_hi-1)
    T=max(2,int(a)+2)
    while T<=max_T:
        e=Interval.point(-T,bits).exp().upper
        Ta=Interval.point(T,bits).pow_real(Interval.point(a,bits)).upper if a else Fraction(1)
        denom=1-a/Fraction(T)
        if denom>0:
            far=Ta*e/denom
            if far<=target/4: break
        T*=2
    else:
        raise ArithmeticError("gamma far tail could not be reduced")

    one=ComplexBall.point(1,0,bits)
    def f(t):
        # integrate_segment supplies a positive real rectangular t box.
        return (((z-one)*t.log())-t).exp()
    mid=integrate_segment(f,(delta,0),(T,0),bits=bits,tolerance_bits=tolerance_bits+2,max_depth=max_depth)
    radius=near+far
    return ComplexSpecialCertificate(_widen(mid.enclosure,radius),mid.subintervals,radius)


def coulomb_f(ell:int,eta:Interval,rho:Interval,*,tolerance_bits=None,max_terms=100000)->ComplexSpecialCertificate:
    """Certified regular Coulomb wave F_ell(eta,rho) for point eta,rho and ell>=0.

    Uses the Kummer representation and the exact real normalization identity for
    integer ell.  The returned rectangle should have an imaginary component
    containing zero.
    """
    if isinstance(ell,bool) or not isinstance(ell,int) or ell<0: raise ValueError("ell must be a nonnegative integer")
    if not isinstance(eta,Interval) or not isinstance(rho,Interval) or eta.bits!=rho.bits:
        raise TypeError("eta and rho must be same-precision Interval objects")
    if eta.lower!=eta.upper or rho.lower!=rho.upper or rho.lower<0:
        raise ValueError("current certified Coulomb implementation requires point eta and point rho>=0")
    bits=eta.bits; e=eta.lower; r=rho.lower
    p=pi_interval(bits)
    if e==0:
        c2=Fraction(4**ell * factorial(ell)**2, factorial(2*ell+1)**2)
        C=Interval.point(c2,bits).sqrt()
    else:
        x=2*p*e
        factor=x/(x.exp()-1)
        prod=Interval.point(1,bits)
        for k in range(1,ell+1): prod=prod*(k*k+eta.square())
        c2=(4**ell)*factor*prod/(factorial(2*ell+1)**2)
        if c2.lower<=0: raise ArithmeticError("Coulomb normalization failed positivity certification")
        C=c2.sqrt()
    pref=C*(rho**(ell+1))
    a=ComplexBall(Interval.point(ell+1,bits),-eta)
    b=ComplexBall.point(2*ell+2,0,bits)
    zz=ComplexBall(Interval.point(0,bits),2*rho)
    M=hyp1f1_complex(a,b,zz,tolerance_bits=tolerance_bits,max_terms=max_terms)
    phase=ComplexBall(Interval.point(0,bits),-rho).exp()
    out=ComplexBall(pref,Interval.point(0,bits))*phase*M.enclosure
    return ComplexSpecialCertificate(out,M.terms,M.tail_bound)


__all__=['ComplexSpecialCertificate','hypergeometric_pfq_complex','hyp1f1_complex','hyp2f1_complex','gamma_complex','coulomb_f']


def erf_complex(z: ComplexBall, *, tolerance_bits=None, max_terms=100000) -> ComplexSpecialCertificate:
    """Certified complex erf(z) through 1F1(1/2;3/2;-z^2)."""
    if not isinstance(z,ComplexBall): raise TypeError('z must be ComplexBall')
    p=pi_interval(z.bits); sqrtpi=p.sqrt()
    h=hypergeometric_pfq_complex([Fraction(1,2)],[Fraction(3,2)],-(z*z),tolerance_bits=tolerance_bits,max_terms=max_terms)
    out=z*h.enclosure*ComplexBall(2/sqrtpi,Interval.point(0,z.bits))
    return ComplexSpecialCertificate(out,h.terms,h.tail_bound)


def bessel_j_integer_complex(n:int,z:ComplexBall,*,tolerance_bits=None,max_terms=100000)->ComplexSpecialCertificate:
    """Certified complex Bessel J_n(z) for integer n>=0 via 0F1."""
    if isinstance(n,bool) or not isinstance(n,int) or n<0: raise ValueError('n must be a nonnegative integer')
    h=hypergeometric_pfq_complex([], [n+1], -(z*z)/4, tolerance_bits=tolerance_bits,max_terms=max_terms)
    pref=(z/2)**n/factorial(n)
    return ComplexSpecialCertificate(pref*h.enclosure,h.terms,h.tail_bound)


def bessel_i_integer_complex(n:int,z:ComplexBall,*,tolerance_bits=None,max_terms=100000)->ComplexSpecialCertificate:
    """Certified complex modified Bessel I_n(z) for integer n>=0 via 0F1."""
    if isinstance(n,bool) or not isinstance(n,int) or n<0: raise ValueError('n must be a nonnegative integer')
    h=hypergeometric_pfq_complex([], [n+1], (z*z)/4, tolerance_bits=tolerance_bits,max_terms=max_terms)
    pref=(z/2)**n/factorial(n)
    return ComplexSpecialCertificate(pref*h.enclosure,h.terms,h.tail_bound)


def airy_ai_complex(z:ComplexBall,*,tolerance_bits=None,max_terms=100000)->ComplexSpecialCertificate:
    """Certified complex Airy Ai(z) using its pair of 0F1 representations."""
    from .special import gamma_positive
    bits=z.bits; tol=tolerance_bits or max(10,min(48,bits//2))
    three=Interval.point(3,bits)
    g23=gamma_positive(Interval.point(Fraction(2,3),bits),tolerance_bits=min(12,tol),max_depth=14).enclosure
    g13=gamma_positive(Interval.point(Fraction(1,3),bits),tolerance_bits=min(12,tol),max_depth=14).enclosure
    w=(z**3)/9
    h0=hypergeometric_pfq_complex([], [Fraction(2,3)], w,tolerance_bits=tol,max_terms=max_terms)
    h1=hypergeometric_pfq_complex([], [Fraction(4,3)], w,tolerance_bits=tol,max_terms=max_terms)
    c0=ComplexBall(Interval.point(1,bits)/(three.root(3).square()*g23),Interval.point(0,bits))
    c1=ComplexBall(Interval.point(1,bits)/(three.root(3)*g13),Interval.point(0,bits))
    out=c0*h0.enclosure-z*c1*h1.enclosure
    return ComplexSpecialCertificate(out,h0.terms+h1.terms,h0.tail_bound+h1.tail_bound)


def airy_bi_complex(z:ComplexBall,*,tolerance_bits=None,max_terms=100000)->ComplexSpecialCertificate:
    """Certified complex Airy Bi(z) using its pair of 0F1 representations."""
    from .special import gamma_positive
    bits=z.bits; tol=tolerance_bits or max(10,min(48,bits//2))
    three=Interval.point(3,bits)
    g23=gamma_positive(Interval.point(Fraction(2,3),bits),tolerance_bits=min(12,tol),max_depth=14).enclosure
    g13=gamma_positive(Interval.point(Fraction(1,3),bits),tolerance_bits=min(12,tol),max_depth=14).enclosure
    w=(z**3)/9
    h0=hypergeometric_pfq_complex([], [Fraction(2,3)], w,tolerance_bits=tol,max_terms=max_terms)
    h1=hypergeometric_pfq_complex([], [Fraction(4,3)], w,tolerance_bits=tol,max_terms=max_terms)
    c0=ComplexBall(Interval.point(1,bits)/(three.root(6)*g23),Interval.point(0,bits))
    c1=ComplexBall(three.root(6)/g13,Interval.point(0,bits))
    out=c0*h0.enclosure+z*c1*h1.enclosure
    return ComplexSpecialCertificate(out,h0.terms+h1.terms,h0.tail_bound+h1.tail_bound)

__all__.extend(['erf_complex','bessel_j_integer_complex','bessel_i_integer_complex','airy_ai_complex','airy_bi_complex'])

def gamma_complex_continued(z: ComplexBall, *, tolerance_bits=None, max_depth=24, max_shift=256) -> ComplexSpecialCertificate:
    """Certified meromorphic continuation of Gamma away from nonpositive integers.

    The argument is shifted right until the Euler-integral kernel is applicable,
    then the recurrence Gamma(z)=Gamma(z+m)/(z(z+1)...(z+m-1)) is applied.
    Any shift factor containing zero is rejected, which conservatively excludes
    boxes containing a Gamma pole.
    """
    if not isinstance(z,ComplexBall): raise TypeError('z must be ComplexBall')
    bits=z.bits
    m=0
    while z.real.lower + m <= 0:
        m += 1
        if m > max_shift: raise ArithmeticError('Gamma continuation exceeded max_shift')
    zp=z+m
    # Real point arguments can use the independently certified real Gamma path,
    # with exact integer/half-integer shortcuts where available.
    if zp.imag.lower==zp.imag.upper==0 and zp.real.lower==zp.real.upper:
        from .special import gamma_positive, gamma_integer, gamma_half_integer
        q=zp.real.lower
        if q.denominator==1 and q>=1:
            ri=gamma_integer(int(q),bits)
            base=ComplexSpecialCertificate(ComplexBall(ri,Interval.point(0,bits)),0,Fraction(0))
        elif q.denominator==2 and q.numerator>0 and q.numerator%2:
            k=(q.numerator-1)//2
            ri=gamma_half_integer(k,bits)
            base=ComplexSpecialCertificate(ComplexBall(ri,Interval.point(0,bits)),0,Fraction(0))
        else:
            gr=gamma_positive(zp.real,tolerance_bits=tolerance_bits,max_depth=max_depth)
            base=ComplexSpecialCertificate(ComplexBall(gr.enclosure,Interval.point(0,bits)),gr.subintervals,gr.near_tail.upper+gr.far_tail.upper)
    else:
        base=gamma_complex(zp,tolerance_bits=tolerance_bits,max_depth=max_depth)
    denom=ComplexBall.point(1,0,bits)
    for k in range(m):
        f=z+k
        if f.contains_zero():
            raise ValueError('Gamma continuation box contains a nonpositive-integer pole')
        denom=denom*f
    return ComplexSpecialCertificate(base.enclosure/denom,base.terms,base.tail_bound)


def hyp2f1_complex_connection(a,b,c,z: ComplexBall,*,tolerance_bits=None,max_terms=100000,max_depth=18)->ComplexSpecialCertificate:
    """Certified Gauss 2F1 continuation through the 1/z connection formula.

    This supplements :func:`hyp2f1_complex` when neither the direct disk nor the
    Pfaff transform is useful.  It uses the standard two-term connection formula
    about infinity and therefore requires ``|1/z|<1``, a branch-consistent box
    avoiding the positive-real z cut, and parameters for which the displayed
    Gamma factors are finite.  Degenerate integer-difference cases are rejected
    rather than handled by limiting formulas.
    """
    if not isinstance(z,ComplexBall): raise TypeError('z must be ComplexBall')
    bits=z.bits; aa=_as_complex(a,bits); bb=_as_complex(b,bits); cc=_as_complex(c,bits)
    if z.contains_zero(): raise ValueError('1/z continuation requires z away from zero')
    w=z.reciprocal()
    if _abs_upper(w)>=1: raise ValueError('1/z continuation requires |1/z|<1')
    # The principal (-z)^alpha factors are single-valued on boxes that do not
    # cross the positive-real z-axis, which maps to the principal-log cut of -z.
    if z.imag.lower <= 0 <= z.imag.upper and z.real.upper > 0:
        raise ValueError('1/z continuation box crosses the positive-real branch cut')
    amb=aa-bb
    # If a-b contains an integer, one of Gamma(a-b), Gamma(b-a) can hit a pole
    # and the generic formula must be replaced by a logarithmic limiting form.
    if amb.imag.contains(0):
        lo,hi=amb.real.lower,amb.real.upper
        ilo=(lo.numerator + lo.denominator - 1)//lo.denominator
        ihi=hi.numerator//hi.denominator
        if ilo<=ihi:
            raise ValueError('generic 1/z connection requires a-b to avoid integers')
    tol=tolerance_bits or max(10,min(48,bits//2))
    gc=gamma_complex_continued(cc,tolerance_bits=max(4,tol//2),max_depth=max_depth).enclosure
    gba=gamma_complex_continued(bb-aa,tolerance_bits=max(4,tol//2),max_depth=max_depth).enclosure
    gab=gamma_complex_continued(aa-bb,tolerance_bits=max(4,tol//2),max_depth=max_depth).enclosure
    gb=gamma_complex_continued(bb,tolerance_bits=max(4,tol//2),max_depth=max_depth).enclosure
    ga=gamma_complex_continued(aa,tolerance_bits=max(4,tol//2),max_depth=max_depth).enclosure
    gca=gamma_complex_continued(cc-aa,tolerance_bits=max(4,tol//2),max_depth=max_depth).enclosure
    gcb=gamma_complex_continued(cc-bb,tolerance_bits=max(4,tol//2),max_depth=max_depth).enclosure
    c1=gc*gba/(gb*gca)
    c2=gc*gab/(ga*gcb)
    mz=-z
    logmz=mz.log()
    pref1=(-aa*logmz).exp(); pref2=(-bb*logmz).exp()
    f1=hypergeometric_pfq_complex([aa,1-cc+aa],[1-bb+aa],w,tolerance_bits=tol,max_terms=max_terms)
    f2=hypergeometric_pfq_complex([bb,1-cc+bb],[1-aa+bb],w,tolerance_bits=tol,max_terms=max_terms)
    out=c1*pref1*f1.enclosure+c2*pref2*f2.enclosure
    tail=c1.abs().upper*pref1.abs().upper*f1.tail_bound + c2.abs().upper*pref2.abs().upper*f2.tail_bound
    return ComplexSpecialCertificate(out,f1.terms+f2.terms,tail)


__all__.extend(['gamma_complex_continued','hyp2f1_complex_connection'])
