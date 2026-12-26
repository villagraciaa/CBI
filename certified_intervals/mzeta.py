"""Certified multiple-zeta and lattice-zeta reference algorithms."""
from __future__ import annotations
from fractions import Fraction
from itertools import product

from .core import Interval


def multiple_zeta(exponents, *, bits=128, N=64):
    """Certified multiple zeta value for integer exponents all >1.

    Convention: zeta(s1,...,sd)=sum_{n1>...>nd>=1} prod n_j^-s_j.
    The finite sum is exact rational.  The positive tail is bounded by
    prod_{j>1} zeta(s_j) times the integral tail of n^-s1, with
    zeta(s)<=1+1/(s-1).
    """
    s=tuple(exponents)
    if not s or any(isinstance(v,bool) or not isinstance(v,int) or v<=1 for v in s):
        raise ValueError('all exponents must be integers >1')
    if N<1: raise ValueError('N must be positive')
    d=len(s)
    # Dynamic programming for increasing indices, with exponents reversed.
    prev=[Fraction(1) for _ in range(N+1)]
    for exp in reversed(s):
        cur=[Fraction(0)]*(N+1)
        for n in range(1,N+1):
            cur[n]=cur[n-1]+Fraction(1,n**exp)*prev[n-1]
        prev=cur
    partial=prev[N]
    inner=Fraction(1)
    for exp in s[1:]: inner*=1+Fraction(1,exp-1)
    tail=inner*Fraction(1,s[0]-1)*Fraction(1,N**(s[0]-1))
    return Interval.bounds(partial,partial+tail,bits)


def multiple_polylog(exponents, z_values, *, bits=128, N=64):
    """Certified positive-real multiple polylogarithm subset.

    Computes sum_{n1>...>nd>=1} prod z_j^n_j / n_j^s_j for exact rational
    0<=z_j<1 and integer s_j>=0.  Positivity gives a simple geometric tail.
    """
    s=tuple(exponents); z=tuple(Fraction(v) for v in z_values)
    if len(s)!=len(z) or not s: raise ValueError('exponents and z_values must have equal nonzero length')
    if any(isinstance(v,bool) or not isinstance(v,int) or v<0 for v in s): raise ValueError('exponents must be integers >=0')
    if any(v<0 or v>=1 for v in z): raise ValueError('requires exact rational 0<=z_j<1')
    prev=[Fraction(1) for _ in range(N+1)]
    for exp,r in reversed(tuple(zip(s,z))):
        cur=[Fraction(0)]*(N+1)
        rp=Fraction(1)
        for n in range(1,N+1):
            rp*=r
            cur[n]=cur[n-1]+rp*prev[n-1]/(n**exp if exp else 1)
        prev=cur
    partial=prev[N]
    inner=Fraction(1)
    for r in z[1:]:
        inner*=r/(1-r) if r else 0
    r=z[0]
    if r==0: tail=Fraction(0)
    else: tail=inner*r**(N+1)/((N+1)**s[0] if s[0] else 1)/(1-r)
    return Interval.bounds(partial,partial+tail,bits)


def epstein_zeta(matrix, s:int, *, bits=128, N=12):
    """Certified Epstein zeta for a rational SPD form under a Gershgorin gate.

    Computes sum_{n in Z^d\\{0}} (n^T A n)^(-s).  The current transparent tail
    requires integer s with 2s-d>1 and a positive Gershgorin lower bound for A.
    """
    A=[[Fraction(x) for x in row] for row in matrix]
    d=len(A)
    if d<1 or any(len(row)!=d for row in A): raise ValueError('matrix must be nonempty square')
    if any(A[i][j]!=A[j][i] for i in range(d) for j in range(d)): raise ValueError('matrix must be symmetric')
    if isinstance(s,bool) or not isinstance(s,int) or 2*s-d<=1: raise ValueError('requires integer s with 2s-d>1')
    lam=min(A[i][i]-sum(abs(A[i][j]) for j in range(d) if j!=i) for i in range(d))
    if lam<=0: raise ValueError('matrix is not certifiably positive definite by Gershgorin')
    partial=Fraction(0)
    for v in product(range(-N,N+1),repeat=d):
        if all(x==0 for x in v): continue
        q=sum(Fraction(v[i])*A[i][j]*v[j] for i in range(d) for j in range(d))
        if q<=0: raise ArithmeticError('quadratic form positivity failure')
        partial+=Fraction(1,q**s)
    p=2*s-d
    # Shell count <=(3k)^d for k>=1, q>=lam*k^2.
    tail=Fraction(3**d,1)*Fraction(1,lam**s)*Fraction(1,p-1)*Fraction(1,N**(p-1))
    return Interval.bounds(partial,partial+tail,bits)


__all__=['multiple_zeta','multiple_polylog','epstein_zeta']
