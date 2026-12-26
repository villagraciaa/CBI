"""Bounded exact lexicographic Groebner bases with ideal-equality witnesses.
CPU DEV; not reduced bases. Verification never invokes basis search.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from .stage74_polynomial_relation_dev import _Budget, _Limit, _poly
from .stage73_polynomial_box_dev import _checked
from .combinatorial_dev import _nat


@dataclass(frozen=True)
class PolynomialIdealDEVResult:
    status: str
    basis: tuple
    witnesses: tuple
    pairs_examined: int
    logical_work: int
    reason: str


def _rows(p):
    return tuple(sorted(p.items()))


def _size(v):
    return sum(len(p)+1 for p in v)


def _input(generators, dimension, b):
    d = _nat(dimension, 1, 4)
    m = _nat(len(generators), 1, 16)
    gs = []
    for i, rows in enumerate(generators):
        if i >= m: raise ValueError('generator count')
        p = _poly(rows, d, b)
        b.keep(len(p)+1)
        gs.append(p)
    if len(gs) != m: raise ValueError('generator count')
    return d, gs


def _shift(e, f):
    k = tuple(a+c for a,c in zip(e,f))
    if max(k)>64: raise _Limit('exponent limit')
    return k


def _diff(e, f):
    return tuple(a-c for a,c in zip(e,f))


def _divides(f, e):
    return all(a<=c for a,c in zip(f,e))


def _add(p, q, shift, scale, b, scratch=0):
    # Mutates p, q must not alias p. All retained coefficients exact and bounded.
    b.tick(len(q)+1)
    b.room(scratch+len(p)+len(q)+1)
    for e, c in q.items():
        k = _shift(e,shift)
        v = _checked(p.get(k,F(0)) + _checked(scale*c))
        if v: p[k]=v
        else: p.pop(k,None)
        if len(p)>4096: raise _Limit('term limit')


def _normalize(p, w, b):
    c=p[max(p)]
    b.tick(len(p)+_size(w))
    return ({e:_checked(v/c) for e,v in p.items()},
            [{e:_checked(v/c) for e,v in a.items()} for a in w])


def _spair(p, q, b, scratch=0):
    e,f=max(p),max(q)
    l=tuple(max(a,c) for a,c in zip(e,f))
    a,c=_diff(l,e),_diff(l,f)
    h={}
    _add(h,p,a,F(1)/p[e],b,scratch)
    _add(h,q,c,-F(1)/q[f],b,scratch)
    return h,a,c


def _search_reduce(p, w, basis, provenance, b):
    rem={}
    leads=[max(g) for g in basis]
    while p:
        b.tick(len(p)+len(basis)+1)
        e=max(p); c=p[e]
        for i,f in enumerate(leads):
            if _divides(f,e):
                a=_diff(e,f); s=_checked(-c/basis[i][f])
                _add(p,basis[i],a,s,b,_size(w)+len(rem))
                for j,q in enumerate(provenance[i]):
                    _add(w[j],q,a,s,b,_size(w)+len(rem)+len(p))
                break
        else:
            rem[e]=p.pop(e)
            if len(rem)>4096: raise _Limit('remainder limit')
        b.room(_size(w)+len(rem)+len(p))
    return rem,w


def _zero_remainder(p, basis, b, scratch=0):
    # Separate checker division: a nondivisible leading term proves nonzero
    # remainder, since future steps only introduce smaller monomials.
    leads=tuple(max(g) for g in basis)
    while p:
        b.tick(len(p)+len(basis)+1)
        e=max(p)
        i=next((i for i,f in enumerate(leads) if _divides(f,e)),None)
        if i is None: return False
        f=leads[i]; c=_checked(-p[e]/basis[i][f])
        _add(p,basis[i],_diff(e,f),c,b,scratch)
    return True


def verify_polynomial_ideal_dev(generators, dimension, result, *,
                                max_work=20_000_000, max_workspace_bytes=256_000_000):
    """Check G subset I by witnesses, I subset <G> by division, and all S-pairs.
    Nonzero monic G, lex order, exact rationals. Empty basis only for zero ideal.
    Does not require reducedness or reproduce the discovery order.
    """
    try:
        if type(result) is not PolynomialIdealDEVResult or result.status!='FOUND': return False
        b=_Budget(max_work,max_workspace_bytes); b.room(0)
        d,gs=_input(generators,dimension,b)
        n=_nat(len(result.basis),0,64)
        if len(result.witnesses)!=n: return False
        basis=[]
        for rows in result.basis:
            p=_poly(rows,d,b,limit=4096,exponent=64,bits=4096)
            if not p or p[max(p)]!=1: return False
            b.keep(len(p)+1); basis.append(p)
        for g,vec in zip(basis,result.witnesses):
            if len(vec)!=len(gs): return False
            total={}
            for rows,h in zip(vec,gs):
                a=_poly(rows,d,b,limit=4096,exponent=64,bits=4096)
                b.room(len(a)+len(total)+1)
                for e,c in a.items():
                    _add(total,h,e,c,b,len(a))
            if total!=g: return False
        for g in gs:
            if not _zero_remainder(dict(g),basis,b): return False
        for g,h in combinations(basis,2):
            p,_,_=_spair(g,h,b)
            if not _zero_remainder(p,basis,b): return False
        return True
    except (ValueError,TypeError,ArithmeticError,MemoryError,_Limit,AttributeError):
        return False


def discover_polynomial_ideal_dev(generators, dimension, *,max_basis=64,
                                   max_work=20_000_000,max_workspace_bytes=256_000_000):
    """Bounded Buchberger search with exact provenance. LIMIT is inconclusive."""
    b=_Budget(max_work,max_workspace_bytes); n=_nat(max_basis,1,64); pairs=0
    try:
        b.room(0); d,gs=_input(generators,dimension,b)
        basis=[]; provenance=[]; zero=(0,)*d
        def append(p,w):
            if len(basis)>=n: raise _Limit('basis limit')
            b.room(2*(len(p)+_size(w))+2)
            p,w=_normalize(p,w,b)
            b.keep(len(p)+1+_size(w)); basis.append(p); provenance.append(w)
        for j,g in enumerate(gs):
            if g:
                w=[{} for _ in gs]; w[j]={zero:F(1)}
                append(dict(g),w)
        # Enumerate pair columns incrementally, no quadratic pending-pair store.
        j=1
        while j<len(basis):
            for i in range(j):
                b.tick(); pairs+=1
                g,h=basis[i],basis[j]; e,f=max(g),max(h)
                # Buchberger product criterion; checker still verifies all pairs.
                if all(not(a and c) for a,c in zip(e,f)): continue
                p,a,c=_spair(g,h,b)
                w=[{} for _ in gs]
                for k in range(len(gs)):
                    _add(w[k],provenance[i][k],a,F(1),b,_size(w)+len(p))
                    _add(w[k],provenance[j][k],c,F(-1),b,_size(w)+len(p))
                p,w=_search_reduce(p,w,basis,provenance,b)
                if p: append(p,w)
            j+=1
        # Independent checker has its own explicit budget; total <= two budgets.
        result=PolynomialIdealDEVResult('FOUND',tuple(map(_rows,basis)),
            tuple(tuple(map(_rows,w)) for w in provenance),pairs,b.used,'verified')
        if not verify_polynomial_ideal_dev(generators,dimension,result,max_work=max_work,
                                          max_workspace_bytes=max_workspace_bytes):
            raise _Limit('independent check rejected or exhausted resources')
        return result
    except _Limit as exc:
        return PolynomialIdealDEVResult('LIMIT',(),(),pairs,b.used,str(exc))
    except ValueError as exc:
        if str(exc)=='rational precision limit':
            return PolynomialIdealDEVResult('LIMIT',(),(),pairs,b.used,str(exc))
        raise
