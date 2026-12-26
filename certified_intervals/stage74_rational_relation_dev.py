"""Exact rational-map identities on the original common denominator domain.
A nonzero polynomial denominator is required for every coordinate; no poles
are filled in, even for removable singularities. FOUND is independently checked.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import comb, gcd, lcm
from .combinatorial_dev import _nat
from .stage73_polynomial_box_dev import _checked
from .stage74_polynomial_relation_dev import (
    _Budget, _Limit, _poly, _bounded_int, _multiply, _degree_indices,
    _primitive, _subtract,
)


@dataclass(frozen=True)
class RationalRelationDEVResult:
    status: str
    relation: tuple
    degree: int | None
    columns_examined: int
    logical_work: int
    reason: str


def _maps(maps, dimension, degree, budget, search=True):
    d = _nat(dimension, 1, 4)
    m = _nat(len(maps), 1, 6)
    k = _nat(degree, 1, 6)
    if search and comb(m+k,k)>512:
        raise ValueError('relation monomial limit')
    out=[]
    for j,(num,den) in enumerate(maps):
        if j>=m: raise ValueError('inconsistent map size')
        p=_poly(num,d,budget); budget.keep(len(p)+1)
        q=_poly(den,d,budget); budget.keep(len(q)+1)
        if not q: raise ValueError('identically zero denominator')
        out.append((p,q))
    if len(out)!=m: raise ValueError('inconsistent map size')
    return tuple(out),d,m,k


def _powers(p,k,base,budget,rational):
    out=[base]
    for _ in range(k):
        a=_multiply(out[-1],p,budget,rational)
        budget.keep(len(a)+1);out.append(a)
    return out


def verify_rational_relation_dev(maps, dimension, relation, *, max_degree=6,
                                 max_work=20_000_000,
                                 max_workspace_bytes=256_000_000):
    """Verify a nonzero identity on all points where original denominators != 0.

    Independently expand the rational cross-product using per-coordinate maximum
    exponents in the supplied relation. No integer elimination or grouping.
    """
    try:
        b=_Budget(max_work,max_workspace_bytes)
        maps,d,m,k=_maps(maps,dimension,max_degree,b,False)
        rel=_poly(relation,m,b,limit=512,exponent=k,bits=4096)
        if not rel or any(sum(e)>k for e in rel): return False
        b.keep(len(rel)); maxima=[max(e[i] for e in rel) for i in range(m)]
        base={(0,)*d:F(1)}
        pp=[(_powers(p,a,base,b,True),_powers(q,a,base,b,True)) for (p,q),a in zip(maps,maxima)]
        total={}
        for ex,c in rel.items():
            term={(0,)*d:c}
            for i,(ps,qs) in enumerate(pp):
                term=_multiply(term,ps[ex[i]],b,True,len(total)+len(term))
                term=_multiply(term,qs[maxima[i]-ex[i]],b,True,len(total)+len(term))
            b.tick(len(term));b.room(len(total)+2*len(term))
            for e,v in term.items():
                v=_checked(total.get(e,F(0))+v)
                if v: total[e]=v
                else: total.pop(e,None)
            if len(total)>4096:raise _Limit('verification terms')
        return not total
    except (ValueError,TypeError,MemoryError,OverflowError,_Limit):
        return False


def _integer_pair(p,q,b):
    den=1
    b.tick(2*(len(p)+len(q)))
    for v in (*p.values(),*q.values()):den=_bounded_int(lcm(den,v.denominator))
    a={e:_bounded_int(v.numerator*(den//v.denominator)) for e,v in p.items()}
    c={e:_bounded_int(v.numerator*(den//v.denominator)) for e,v in q.items()}
    g=0
    for v in (*a.values(),*c.values()):g=gcd(g,abs(v))
    if c[max(c)]<0:g=-g
    return {e:v//g for e,v in a.items()},{e:v//g for e,v in c.items()}


def discover_rational_relation_dev(maps, dimension, *, max_degree=4,
                                   max_work=20_000_000,
                                   max_workspace_bytes=256_000_000):
    """Search graded monomials using integer denominator-cleared columns.

    Equal integer denominator polynomials share a group. A group needs only
    max_degree powers, not one denominator power per coordinate. A common
    product across groups is used for all columns. Search and checker each
    receive the requested logical work/workspace limits. UNKNOWN/LIMIT are
    inconclusive. Inputs are sequences of (numerator terms, denominator terms).
    """
    b=_Budget(max_work,max_workspace_bytes); examined=0
    try:
        norm,d,m,k=_maps(maps,dimension,max_degree,b)
        base={(0,)*d:1};nums=[];groups=[];group_ids=[];keys={}
        for p,q in norm:
            a,c=_integer_pair(p,q,b);b.keep(len(a)+len(c)+2)
            key=tuple(sorted(c.items()))
            if key not in keys:
                keys[key]=len(groups);groups.append(c);b.keep(len(c)+1)
            group_ids.append(keys[key]);nums.append(a)
        np=[_powers(a,k,base,b,False) for a in nums]
        dp=[_powers(c,k,base,b,False) for c in groups]
        pivots={}
        for degree in range(k+1):
            for ex in _degree_indices(m,degree):
                examined+=1;b.tick()
                counts=[0]*len(groups);a=base
                for i,e in enumerate(ex):
                    counts[group_ids[i]]+=e
                    if e:a=_multiply(a,np[i][e],b,False,len(a))
                for i,n in enumerate(counts):
                    if k!=n:a=_multiply(a,dp[i][k-n],b,False,len(a))
                w={ex:1}
                a,w=_primitive(a,w,b)
                while a:
                    e=max(a)
                    if e not in pivots:break
                    old,v=pivots[e];u=old[e];t=a[e]
                    aa=_subtract(a,old,u,t,b,len(a)+len(w))
                    ww=_subtract(w,v,u,t,b,len(a)+len(w)+len(aa))
                    b.room(2*(len(aa)+len(ww))+len(a)+len(w))
                    a,w=_primitive(aa,ww,b)
                if not a:
                    _,w=_primitive({},w,b)
                    if not w:raise ArithmeticError('zero witness invariant')
                    if w[max(w)]<0:w={e:-v for e,v in w.items()}
                    relation=tuple(sorted(w.items()))
                    if not verify_rational_relation_dev(maps,d,relation,max_degree=k,max_work=max_work,max_workspace_bytes=max_workspace_bytes):
                        return RationalRelationDEVResult('LIMIT',(),None,examined,b.used,'independent check unsuccessful')
                    return RationalRelationDEVResult('FOUND',relation,max(map(sum,w)),examined,b.used,'exact cross multiplication on original denominator domain')
                b.keep(len(a)+len(w)+2);pivots[max(a)]=(a,w)
        return RationalRelationDEVResult('UNKNOWN',(),None,examined,b.used,'searched degree exhausted; no negative certificate')
    except _Limit as exc:
        return RationalRelationDEVResult('LIMIT',(),None,examined,b.used,str(exc))
    except ValueError as exc:
        if str(exc)=='rational precision limit':
            return RationalRelationDEVResult('LIMIT',(),None,examined,b.used,str(exc))
        raise
