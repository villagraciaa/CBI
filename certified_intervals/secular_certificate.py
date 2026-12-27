"""Exact rational sign certificates for binary64 rank-one secular data.
Certifies the supplied rounded poles and weights, not the original matrix.
"""
from fractions import Fraction
import math

def secular_bracket_certificate(poles, weights, rho, lo, hi):
    """Return exact sign bracket validity; weights are squared components."""
    p,w=tuple(map(float,poles)),tuple(map(float,weights))
    rho,lo,hi=map(float,(rho,lo,hi))
    if len(p)!=len(w) or not p or not all(map(math.isfinite,(*p,*w,rho,lo,hi))):
        raise ValueError('invalid secular data')
    if rho<=0 or lo>=hi or any(t<0 for t in w) or not any(w):
        raise ValueError('invalid positive rank-one bracket')
    terms=[(Fraction(a),Fraction(b)) for a,b in zip(p,w) if b]
    l,h,r=map(Fraction,(lo,hi,rho))
    if any(l<=a<=h for a,b in terms): return False
    def sign(x): return 1+r*sum((b/(a-x) for a,b in terms),Fraction(0))
    return sign(l)<=0<=sign(h)
