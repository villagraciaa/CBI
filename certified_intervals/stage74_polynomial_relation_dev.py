"""Bounded exact implicit polynomial relation discovery (CPU DEV).
Search uses sparse fraction-free integer column elimination. Independent
verification expands the supplied relation in rational arithmetic, without
invoking the search. An unsuccessful search is not a negative certificate.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd, lcm, comb
from itertools import islice
from .combinatorial_dev import _nat
from .stage73_polynomial_box_dev import _r, _checked


class _Limit(Exception):
    pass


class _Budget:
    def __init__(self, work, cap):
        self.work = _nat(work, 1)
        self.cap = _nat(cap, 1)
        self.used = 0
        self.retained = 0

    def tick(self, n=1):
        self.used += n
        if self.used > self.work:
            raise _Limit('work')

    def room(self, entries):
        # Conservative logical charge, not a guarantee of physical RSS.
        if 65536 + 4096 * (self.retained + entries) > self.cap:
            raise _Limit('workspace')

    def keep(self, entries):
        self.room(entries)
        self.retained += entries


def _poly(rows, d, budget, *, limit=128, exponent=8, bits=256):
    n = _nat(len(rows), 0, limit)
    budget.room(n + 1)
    out = {}
    for i, (ex, v) in enumerate(islice(iter(rows), n+1)):
        if i >= n: raise ValueError('inconsistent polynomial size')
        ex = tuple(_nat(e, 0, exponent) for e in islice(iter(ex), d+1))
        if len(ex) != d:
            raise ValueError('polynomial dimension')
        budget.tick()
        v = _r(v, bits)
        t = _checked(out.get(ex, F(0)) + v)
        if t: out[ex] = t
        else: out.pop(ex, None)
    return out


def _input(polynomials, dimension, degree, budget, *, search=True):
    budget.room(0)
    d = _nat(dimension, 1, 4)
    m = _nat(len(polynomials), 1, 6)
    k = _nat(degree, 1, 6)
    if search and comb(m+k, k) > 512:
        raise ValueError('relation monomial limit')
    maps = []
    for i, rows in enumerate(islice(iter(polynomials),m+1)):
        if i >= m: raise ValueError('inconsistent map size')
        p = _poly(rows, d, budget)
        budget.keep(len(p)+1)
        maps.append(p)
    if len(maps)!=m: raise ValueError('inconsistent map size')
    return tuple(maps), d, m, k


def _bounded_int(x):
    if x.bit_length() > 4096:
        raise _Limit('integer precision')
    return x


def _multiply(a, b, budget, rational=False, scratch=0):
    budget.tick(len(a)*len(b))
    out = {}
    for e, u in a.items():
        for f, v in b.items():
            k = tuple(i+j for i,j in zip(e,f))
            z = out.get(k, 0) + u*v
            z = _checked(z) if rational else _bounded_int(z)
            if z:
                if k not in out:
                    if len(out) >= 4096: raise _Limit('composition terms')
                    budget.room(scratch+len(out)+1)
                out[k] = z
            else: out.pop(k, None)
    return out


def _degree_indices(m, k):
    # Enumerate only compositions of the requested total degree, not a full cube.
    if m == 1:
        yield (k,)
    else:
        for i in range(k, -1, -1):
            for tail in _degree_indices(m-1, k-i):
                yield (i,)+tail


def _primitive(a, w, budget):
    budget.tick(len(a)+len(w))
    g = 0
    for v in (*a.values(), *w.values()): g = gcd(g, abs(v))
    if g > 1:
        a = {k:v//g for k,v in a.items()}
        w = {k:v//g for k,v in w.items()}
    return a,w


def _subtract(a,b,u,v,budget,scratch):
    # u*a-v*b, using integer operations. The witness undergoes same row operation.
    budget.tick(len(a)+len(b))
    budget.room(scratch+len(a)+len(b))
    out = {k:_bounded_int(u*z) for k,z in a.items()}
    for k,z in b.items():
        z = _bounded_int(out.get(k,0)-v*z)
        if z: out[k]=z
        else: out.pop(k,None)
    if len(out)>4096: raise _Limit('elimination terms')
    return out


@dataclass(frozen=True)
class PolynomialRelationDEVResult:
    status: str
    relation: tuple
    degree: int | None
    columns_examined: int
    logical_work: int
    reason: str


def verify_polynomial_relation_dev(polynomials, dimension, relation, *,
                                   max_degree=6, max_work=20_000_000,
                                   max_workspace_bytes=256_000_000):
    """Check a nonzero polynomial identity F(p_1,...,p_m)==0 exactly.

    Uses rational substitution of every monomial independently; no elimination,
    candidate generation, or assumptions about finite-point samples.
    """
    try:
        budget = _Budget(max_work, max_workspace_bytes)
        maps,d,m,k = _input(polynomials,dimension,max_degree,budget,search=False)
        rel = _poly(relation,m,budget,limit=512,exponent=k,bits=4096)
        if not rel or any(sum(ex)>k for ex in rel): return False
        budget.keep(len(rel))
        total = {}
        for ex,c in rel.items():
            term = {(0,)*d:c}
            for j,p in enumerate(maps):
                for _ in range(ex[j]):
                    term = _multiply(term,p,budget,True,len(total)+len(term))
            budget.tick(len(term))
            budget.room(len(total)+len(term)*2)
            for e,v in term.items():
                v = _checked(total.get(e,F(0))+v)
                if v: total[e]=v
                else: total.pop(e,None)
            if len(total)>4096: raise _Limit('verification terms')
        return not total
    except (ValueError, TypeError, MemoryError, OverflowError, _Limit):
        return False


def discover_polynomial_relation_dev(polynomials, dimension, *, max_degree=4,
                                     max_work=20_000_000,
                                     max_workspace_bytes=256_000_000):
    """Find a primitive integer relation of minimal searched total degree.

    All monomials of lower degree are processed first. FOUND is checked by
    independent exact substitution; UNKNOWN and LIMIT carry no negative proof.
    Input coefficients must be exact ints/Fractions (not floating observations).
    """
    budget = _Budget(max_work,max_workspace_bytes)
    examined=0
    try:
        maps,d,m,k = _input(polynomials,dimension,max_degree,budget)
        ints=[]; denominators=[]
        for p in maps:
            den=1
            budget.tick(2*len(p))
            for v in p.values(): den=_bounded_int(lcm(den,v.denominator))
            q={e:_bounded_int(v.numerator*(den//v.denominator)) for e,v in p.items()}
            budget.keep(len(q)+1);ints.append(q);denominators.append(den)
        zero=(0,)*m; base={(0,)*d:1}
        cache={zero:(base,1)};budget.keep(3)
        pivots={}
        for degree in range(k+1):
            for ex in _degree_indices(m,degree):
                budget.tick();examined+=1
                if ex==zero: a,scale=base,1
                else:
                    j=next(j for j,e in enumerate(ex) if e)
                    parent=ex[:j]+(ex[j]-1,)+ex[j+1:]
                    old,scale=cache[parent]
                    a=_multiply(old,ints[j],budget)
                    scale=_bounded_int(scale*denominators[j])
                    budget.keep(len(a)+2);cache[ex]=(a,scale)
                # Column is scale*product(p_j**ex_j), hence witness starts scale.
                w={ex:scale}
                while a:
                    e=max(a)
                    if e not in pivots: break
                    b,v=pivots[e];u=b[e];t=a[e]
                    aa=_subtract(a,b,u,t,budget,len(a)+len(w))
                    ww=_subtract(w,v,u,t,budget,len(a)+len(w)+len(aa))
                    budget.room(2*(len(aa)+len(ww))+len(a)+len(w))
                    a,w=_primitive(aa,ww,budget)
                if not a:
                    _,w=_primitive({},w,budget)
                    if not w: raise ArithmeticError('zero witness invariant')
                    if w[max(w)]<0: w={e:-v for e,v in w.items()}
                    relation=tuple(sorted(w.items()))
                    # Each verifier has its own work limit. Account both phases in docs.
                    if not verify_polynomial_relation_dev(polynomials,d,relation,max_degree=k,max_work=max_work,max_workspace_bytes=max_workspace_bytes):
                        return PolynomialRelationDEVResult('LIMIT',(),None,examined,budget.used,'independent check unsuccessful')
                    return PolynomialRelationDEVResult('FOUND',relation,max(map(sum,w)),examined,budget.used,'exact substitution')
                budget.keep(len(a)+len(w)+2)
                pivots[max(a)]=(a,w)
        return PolynomialRelationDEVResult('UNKNOWN',(),None,examined,budget.used,'searched degree exhausted; no negative certificate')
    except _Limit as exc:
        return PolynomialRelationDEVResult('LIMIT',(),None,examined,budget.used,str(exc))
    except ValueError as exc:
        if str(exc)=='rational precision limit':
            return PolynomialRelationDEVResult('LIMIT',(),None,examined,budget.used,str(exc))
        raise
