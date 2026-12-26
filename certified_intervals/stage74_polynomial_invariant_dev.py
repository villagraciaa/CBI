"""Exact polynomial first integrals of autonomous polynomial ODEs (CPU DEV)."""
from dataclasses import dataclass
from fractions import Fraction as F
from math import lcm, comb
from itertools import islice
from .combinatorial_dev import _nat
from .stage73_polynomial_box_dev import _checked
from .stage74_polynomial_relation_dev import (
    _Budget, _Limit, _poly, _bounded_int, _multiply,
    _degree_indices, _primitive, _subtract,
)


@dataclass(frozen=True)
class PolynomialInvariantDEVResult:
    status: str
    invariant: tuple
    degree: int | None
    columns_examined: int
    logical_work: int
    reason: str


def _field(field, dimension, max_degree, budget, search):
    d = _nat(dimension, 1, 4)
    k = _nat(max_degree, 1, 6)
    if len(field) != d:
        raise ValueError('vector field dimension')
    if search and comb(d+k,k)-1 > 512:
        raise ValueError('invariant monomial limit')
    budget.room(0)
    out=[]
    for i, rows in enumerate(islice(iter(field), d+1)):
        if i >= d: raise ValueError('inconsistent field size')
        p=_poly(rows,d,budget)
        budget.keep(len(p)+1)
        out.append(p)
    if len(out)!=d: raise ValueError('inconsistent field size')
    return tuple(out), d, k


def verify_polynomial_invariant_dev(field, dimension, invariant, *, max_degree=6,
                                    max_work=20_000_000, max_workspace_bytes=256_000_000):
    """Independently differentiate and expand the exact Lie derivative.

    A nonconstant polynomial I is accepted iff grad(I).F is identically zero.
    The certificate applies along classical solutions for their existence time.
    """
    try:
        b=_Budget(max_work,max_workspace_bytes)
        maps,d,k=_field(field,dimension,max_degree,b,False)
        p=_poly(invariant,d,b,limit=512,exponent=k,bits=4096)
        if not any(sum(e)>0 for e in p) or any(sum(e)>k for e in p): return False
        b.keep(len(p)); total={}
        for j,f in enumerate(maps):
            b.tick(len(p)); deriv={e[:j]+(e[j]-1,)+e[j+1:]:_checked(c*e[j]) for e,c in p.items() if e[j]}
            q=_multiply(deriv,f,b,True,len(total)+len(deriv))
            b.tick(len(q)); b.room(len(deriv)+len(total)+2*len(q))
            for e,v in q.items():
                v=_checked(total.get(e,F(0))+v)
                if v: total[e]=v
                else: total.pop(e,None)
            if len(total)>4096: raise _Limit('verification terms')
        return not total
    except (ValueError,TypeError,MemoryError,OverflowError,_Limit):
        return False


def discover_polynomial_invariant_dev(field, dimension, *, max_degree=4,
                                       max_work=20_000_000,max_workspace_bytes=256_000_000):
    """Discover a primitive nonconstant polynomial first integral, if found.

    Search all positive-degree monomials in increasing total degree, using
    integer sparse Lie-derivative columns and fraction-free elimination.
    UNKNOWN/LIMIT do not certify nonexistence. Verification has its own budget.
    """
    b=_Budget(max_work,max_workspace_bytes); examined=0
    try:
        maps,d,k=_field(field,dimension,max_degree,b,True)
        den=1
        for p in maps:
            b.tick(len(p))
            for v in p.values(): den=_bounded_int(lcm(den,v.denominator))
        ints=[]
        for p in maps:
            b.tick(len(p)); q={e:_bounded_int(v.numerator*(den//v.denominator)) for e,v in p.items()}
            b.keep(len(q)+1); ints.append(q)
        pivots={}
        for degree in range(1,k+1):
            for ex in _degree_indices(d,degree):
                b.tick(); examined+=1; a={}; w={ex:1}
                # A = den * Lie_F(W); compute monomial derivative directly.
                for j,n in enumerate(ex):
                    if not n: continue
                    shift=ex[:j]+(n-1,)+ex[j+1:]
                    b.tick(len(ints[j])); b.room(len(a)+len(ints[j])+len(w))
                    for e,v in ints[j].items():
                        t=tuple(i+h for i,h in zip(e,shift))
                        z=_bounded_int(a.get(t,0)+n*v)
                        if z: a[t]=z
                        else: a.pop(t,None)
                    if len(a)>4096: raise _Limit('Lie derivative terms')
                while a:
                    e=max(a)
                    if e not in pivots: break
                    p,v=pivots[e]; u=p[e]; t=a[e]
                    aa=_subtract(a,p,u,t,b,len(a)+len(w))
                    ww=_subtract(w,v,u,t,b,len(a)+len(w)+len(aa))
                    b.room(2*(len(aa)+len(ww))+len(a)+len(w))
                    a,w=_primitive(aa,ww,b)
                if not a:
                    _,w=_primitive({},w,b)
                    if not w: raise ArithmeticError('zero witness invariant')
                    if w[max(w)]<0: w={e:-v for e,v in w.items()}
                    result=tuple(sorted(w.items()))
                    if not verify_polynomial_invariant_dev(field,d,result,max_degree=k,max_work=max_work,max_workspace_bytes=max_workspace_bytes):
                        return PolynomialInvariantDEVResult('LIMIT',(),None,examined,b.used,'independent check unsuccessful')
                    return PolynomialInvariantDEVResult('FOUND',result,max(map(sum,w)),examined,b.used,'exact Lie derivative')
                b.keep(len(a)+len(w)+2); pivots[max(a)]=(a,w)
        return PolynomialInvariantDEVResult('UNKNOWN',(),None,examined,b.used,'searched degree exhausted; no negative certificate')
    except _Limit as exc:
        return PolynomialInvariantDEVResult('LIMIT',(),None,examined,b.used,str(exc))
    except ValueError as exc:
        if str(exc)=='rational precision limit':
            return PolynomialInvariantDEVResult('LIMIT',(),None,examined,b.used,str(exc))
        raise
