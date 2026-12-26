"""Exact bounded-denominator reconstruction from rational intervals, CPU DEV.
FOUND for a relation requires independent exact symbolic substitution. A unique
bounded-denominator candidate is not proof that an arbitrary measured quantity
is rational. All bounds are closed and exact. No floating inputs accepted.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import islice
from .combinatorial_dev import _nat
from .stage73_polynomial_box_dev import _r
from .stage74_polynomial_relation_dev import verify_polynomial_relation_dev
from .stage74_rational_relation_dev import verify_rational_relation_dev


@dataclass(frozen=True)
class RationalReconstructionDEVResult:
    status: str
    value: F | None
    left: F | None
    right: F | None


def _bounds(lo, hi, denominator_limit):
    lo,hi=_r(lo,512),_r(hi,512)
    n=_nat(denominator_limit,1,1<<256)
    if lo>hi: raise ValueError('reversed interval')
    return lo,hi,n


def _neighbors(x,n):
    p,q=x.numerator,x.denominator
    if q==1: return F(p*n-1,n),F(p*n+1,n)
    inv=pow(p,-1,q)
    a=inv+(n-inv)//q*q
    b=q-inv+(n-(q-inv))//q*q
    return F((p*a-1)//q,a),F((p*b+1)//q,b)


def reconstruct_rational_dev(lo,hi,*,denominator_limit=1000000):
    """Find the unique rational in [lo,hi] with denominator <= limit, if any.
    NONE: no candidate; AMBIGUOUS: at least two; UNIQUE: Farey witness.
    Complexity is continued-fraction/modular-inverse arithmetic, not a scan of
    all denominators. Only UNIQUE has a portable independent witness here.
    """
    lo,hi,n=_bounds(lo,hi,denominator_limit)
    x=((lo+hi)/2).limit_denominator(n)
    if not lo<=x<=hi:return RationalReconstructionDEVResult('NONE',None,None,None)
    l,r=_neighbors(x,n)
    if lo<=l or r<=hi:return RationalReconstructionDEVResult('AMBIGUOUS',None,None,None)
    return RationalReconstructionDEVResult('UNIQUE',x,l,r)


def verify_rational_reconstruction_dev(lo,hi,result,*,denominator_limit=1000000):
    """Independently check adjacency and interval inclusion, not search replay.
    Determinant one plus denominator sum > N excludes any intervening fraction.
    """
    try:
        lo,hi,n=_bounds(lo,hi,denominator_limit)
        if not isinstance(result,RationalReconstructionDEVResult) or result.status!='UNIQUE':return False
        l,x,r=(_r(v,1024) for v in (result.left,result.value,result.right))
        if not l<lo<=x<=hi<r:return False
        a,b=l.numerator,l.denominator;p,q=x.numerator,x.denominator;c,d=r.numerator,r.denominator
        return (max(b,q,d)<=n and p*b-a*q==1 and c*q-p*d==1 and b+q>n and d+q>n)
    except (ValueError,TypeError,OverflowError,MemoryError):return False


@dataclass(frozen=True)
class ReconstructedRelationDEVResult:
    status: str
    relation: tuple
    witnesses: tuple
    reason: str


def _rows(rows, m, degree):
    n=_nat(len(rows),1,512);out=[];seen=set()
    for i,(ex,lo,hi) in enumerate(islice(iter(rows),n+1)):
        if i>=n:raise ValueError('inconsistent coefficient count')
        e=tuple(_nat(x,0,degree) for x in islice(iter(ex),m+1))
        if len(e)!=m or sum(e)>degree or e in seen:raise ValueError('invalid or repeated monomial')
        seen.add(e);out.append((e,lo,hi))
    if len(out)!=n:raise ValueError('inconsistent coefficient count')
    return tuple(out)


def _relation_inputs(maps,dimension,rows,degree,rational):
    if type(rational) is not bool:raise TypeError('rational flag must be bool')
    d=_nat(dimension,1,4);m=_nat(len(maps),1,6);k=_nat(degree,1,6)
    return d,k,_rows(rows,m,k)


def verify_reconstructed_relation_dev(maps,dimension,coefficient_intervals,result,*,
                                       denominator_limit=1000000,max_degree=6,rational=False,
                                       max_work=20_000_000,max_workspace_bytes=256_000_000):
    """Check each reconstruction witness and the nonzero relation exactly."""
    try:
        d,k,rows=_relation_inputs(maps,dimension,coefficient_intervals,max_degree,rational)
        if _nat(max_work,1)<len(rows) or _nat(max_workspace_bytes,1)<65536+8192*len(rows):return False
        if not isinstance(result,ReconstructedRelationDEVResult) or result.status!='FOUND':return False
        if type(result.witnesses) is not tuple or len(result.witnesses)!=len(rows):return False
        rel=[]
        for (ex,lo,hi),w in zip(rows,result.witnesses):
            if not verify_rational_reconstruction_dev(lo,hi,w,denominator_limit=denominator_limit):return False
            if w.value:rel.append((ex,w.value))
        rel=tuple(sorted(rel))
        if not rel or result.relation!=rel:return False
        verifier=verify_rational_relation_dev if rational else verify_polynomial_relation_dev
        return verifier(maps,d,rel,max_degree=k,max_work=max_work,max_workspace_bytes=max_workspace_bytes)
    except (ValueError,TypeError,MemoryError,OverflowError):return False


def reconstruct_relation_dev(maps,dimension,coefficient_intervals,*,denominator_limit=1000000,
                               max_degree=6,rational=False,max_work=20_000_000,
                               max_workspace_bytes=256_000_000):
    """Reconstruct proposed coefficients, then verify identity independently.
    Intervals describe a caller-supplied, consistently scaled candidate vector;
    missing monomials are zero. This is not an automatic numerical fit/PSLQ.
    """
    d,k,rows=_relation_inputs(maps,dimension,coefficient_intervals,max_degree,rational)
    max_work=_nat(max_work,1);cap=_nat(max_workspace_bytes,1)
    # Logical admission for this bounded front end; inherited verifier has own cap.
    if cap<65536+8192*len(rows):return ReconstructedRelationDEVResult('LIMIT',(),(),'coefficient workspace')
    if max_work<len(rows):return ReconstructedRelationDEVResult('LIMIT',(),(),'coefficient count')
    ws=[];rel=[]
    for e,lo,hi in rows:
        w=reconstruct_rational_dev(lo,hi,denominator_limit=denominator_limit)
        if w.status!='UNIQUE':return ReconstructedRelationDEVResult('UNKNOWN',(),(),w.status)
        ws.append(w)
        if w.value:rel.append((e,w.value))
    if not rel:return ReconstructedRelationDEVResult('UNKNOWN',(),(),'zero candidate')
    result=ReconstructedRelationDEVResult('FOUND',tuple(sorted(rel)),tuple(ws),'unique coefficients and exact substitution')
    if not verify_reconstructed_relation_dev(maps,d,coefficient_intervals,result,denominator_limit=denominator_limit,max_degree=k,rational=rational,max_work=max_work,max_workspace_bytes=cap):
        return ReconstructedRelationDEVResult('UNKNOWN',(),(),'identity verification unsuccessful or resource limited')
    return result
