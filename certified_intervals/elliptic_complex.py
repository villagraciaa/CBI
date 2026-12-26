"""Certified complex elliptic and Carlson reference functions."""
from __future__ import annotations
from .core import Interval, pi_interval
from .complex import ComplexBall
from .complex_calculus import integrate_segment
from .complex_special import hyp2f1_complex, ComplexSpecialCertificate


def elliptic_k_complex(m:ComplexBall,*,tolerance_bits=None,max_terms=100000)->ComplexSpecialCertificate:
    """Complete K(m)=pi/2 * 2F1(1/2,1/2;1;m) in the direct/Pfaff domain."""
    h=hyp2f1_complex((1/2),(1/2),1,m,tolerance_bits=tolerance_bits,max_terms=max_terms)
    p=pi_interval(m.bits)/2
    return ComplexSpecialCertificate(ComplexBall(p,Interval.point(0,m.bits))*h.enclosure,h.terms,h.tail_bound*p.upper)


def elliptic_e_complex(m:ComplexBall,*,tolerance_bits=None,max_terms=100000)->ComplexSpecialCertificate:
    """Complete E(m)=pi/2 * 2F1(-1/2,1/2;1;m) in the direct/Pfaff domain."""
    from fractions import Fraction
    h=hyp2f1_complex(Fraction(-1,2),Fraction(1,2),1,m,tolerance_bits=tolerance_bits,max_terms=max_terms)
    p=pi_interval(m.bits)/2
    return ComplexSpecialCertificate(ComplexBall(p,Interval.point(0,m.bits))*h.enclosure,h.terms,h.tail_bound*p.upper)


def elliptic_f_complex(phi:ComplexBall,m:ComplexBall,*,tolerance_bits=None,max_depth=24):
    """Incomplete F(phi|m) along the straight path 0->phi."""
    if phi.bits!=m.bits: raise ValueError('precision mismatch')
    one=ComplexBall.point(1,0,phi.bits)
    def f(t):
        d=one-m*t.sin()*t.sin()
        if d.contains_zero(): raise ZeroDivisionError('elliptic integrand branch point encountered')
        return d.sqrt().reciprocal()
    return integrate_segment(f,ComplexBall.point(0,0,phi.bits),phi,bits=phi.bits,tolerance_bits=tolerance_bits,max_depth=max_depth)


def elliptic_e_incomplete_complex(phi:ComplexBall,m:ComplexBall,*,tolerance_bits=None,max_depth=24):
    """Incomplete E(phi|m) along the straight path 0->phi."""
    if phi.bits!=m.bits: raise ValueError('precision mismatch')
    one=ComplexBall.point(1,0,phi.bits)
    def f(t):
        d=one-m*t.sin()*t.sin()
        if d.contains_zero(): raise ZeroDivisionError('elliptic integrand branch point encountered')
        return d.sqrt()
    return integrate_segment(f,ComplexBall.point(0,0,phi.bits),phi,bits=phi.bits,tolerance_bits=tolerance_bits,max_depth=max_depth)


def carlson_rf_complex(x:ComplexBall,y:ComplexBall,z:ComplexBall,*,tolerance_bits=None,max_depth=24):
    """Carlson R_F via the finite [0,1] transformed integral."""
    if len({x.bits,y.bits,z.bits})!=1: raise ValueError('precision mismatch')
    bits=x.bits; one=ComplexBall.point(1,0,bits)
    def f(w):
        w2=w*w; d=(one+(x-one)*w2)*(one+(y-one)*w2)*(one+(z-one)*w2)
        if d.contains_zero(): raise ZeroDivisionError('Carlson RF branch point encountered')
        return d.sqrt().reciprocal()
    return integrate_segment(f,0,1,bits=bits,tolerance_bits=tolerance_bits,max_depth=max_depth)


def carlson_rd_complex(x:ComplexBall,y:ComplexBall,z:ComplexBall,*,tolerance_bits=None,max_depth=24):
    if len({x.bits,y.bits,z.bits})!=1: raise ValueError('precision mismatch')
    bits=x.bits; one=ComplexBall.point(1,0,bits)
    def f(w):
        w2=w*w; ax=one+(x-one)*w2; ay=one+(y-one)*w2; az=one+(z-one)*w2
        d=(ax*ay).sqrt()*az*az.sqrt()
        if d.contains_zero(): raise ZeroDivisionError('Carlson RD branch point encountered')
        return 3*w2/d
    return integrate_segment(f,0,1,bits=bits,tolerance_bits=tolerance_bits,max_depth=max_depth)


def carlson_rj_complex(x:ComplexBall,y:ComplexBall,z:ComplexBall,p:ComplexBall,*,tolerance_bits=None,max_depth=24):
    if len({x.bits,y.bits,z.bits,p.bits})!=1: raise ValueError('precision mismatch')
    bits=x.bits; one=ComplexBall.point(1,0,bits)
    def f(w):
        w2=w*w; ax=one+(x-one)*w2; ay=one+(y-one)*w2; az=one+(z-one)*w2; ap=one+(p-one)*w2
        d=(ax*ay*az).sqrt()*ap
        if d.contains_zero(): raise ZeroDivisionError('Carlson RJ branch point encountered')
        return 3*w2/d
    return integrate_segment(f,0,1,bits=bits,tolerance_bits=tolerance_bits,max_depth=max_depth)


__all__=['elliptic_k_complex','elliptic_e_complex','elliptic_f_complex','elliptic_e_incomplete_complex','carlson_rf_complex','carlson_rd_complex','carlson_rj_complex']
