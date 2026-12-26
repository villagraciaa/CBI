"""Bounded rational SOS discovery (CPU DEV), not a complete SOS decision method.
Sparse perfect-square recovery, candidate Gram allocations and constant
nonnegative constraint multipliers.
Every successful candidate is checked by the existing exact identity verifier.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product, combinations
from .combinatorial_dev import _nat, _guard, _CAP
from .stage73_polynomial_box_dev import _r, _checked
from .stage73_derivative_sos_dev import _poly, _acc, verify_polynomial_sos_bound_dev
from .stage73_trust_region_dev import _ldl


@dataclass(frozen=True, slots=True)
class SOSDiscoveryDEVResult:
    status: str
    factors: tuple
    trials: int


def _square_candidate(r, work):
    """Recover a single positively weighted rational polynomial square.
    Lexicographic leading-term cancellation; never assume residual is a square.
    Return factors or None, plus remaining logical work and exhaustion flag.
    """
    if len(r)>4096:return None,work,True
    a=max(r);w=r[a]
    if w<=0 or any(v%2 for v in a):return None,work,False
    lead=tuple(v//2 for v in a);q={lead:F(1)};r=dict(r);del r[a]
    while r:
        cost=2*len(q)+len(r)+1
        if work<cost or len(q)>=256:return None,work,True
        work-=cost;e=max(r);b=tuple(x-y for x,y in zip(e,lead))
        if min(b)<0 or b>=lead or b in q:return None,work,False
        c=_checked(r[e]/(2*w))
        for f,v in q.items():
            _acc(r,tuple(x+y for x,y in zip(f,b)),-2*w*v*c)
            if len(r)>4096:return None,work,True
        _acc(r,tuple(2*x for x in b),-w*c*c)
        if len(r)>4096:return None,work,True
        if r and max(r)>=e:return None,work,False
        q[b]=c
    return ((w,tuple(sorted(q.items())),None),),work,False


def discover_polynomial_sos_bound_dev(terms, dimension, bound, *, sense='lower',
        constraints=(), max_trials=256, max_work=20_000_000, max_workspace_bytes=_CAP):
    """Try a restricted Gram family for p-bound or bound-p.
    FOUND proves the requested bound; UNKNOWN/LIMIT never prove non-SOS.
    Caller supplies bound. Constraint multipliers are nonnegative constants.
    max_work is a logical search budget, not a wall-time bound; each
    final identity check has its own inherited work cap.
    """
    d=_nat(dimension,1,6); k=_nat(max_trials,1,4096); work=_nat(max_work,1)
    if sense not in ('lower','upper'):raise ValueError('invalid sense')
    _nat(len(constraints),0,16)
    count=_nat(len(terms),0,4096)+sum(_nat(len(g),0,4096) for g in constraints)
    _guard(max_workspace_bytes,65536+4096*(3*count+8192+4*32**2))
    p=_poly(terms,d); gs=tuple(_poly(g,d) for g in constraints); b=_r(bound); zero=(0,)*d
    target={e:c if sense=='lower' else -c for e,c in p.items()}
    _acc(target,zero,-b if sense=='lower' else b)
    trials=0; limited=False
    # Finite candidate family; include exact coefficient ratios and equal-weight pairs.
    def candidates():
        yield ()
        for i,g in enumerate(gs):
            vals={F(1,2),F(1),F(2),F(1,4),F(4)}
            for e,v in g.items():
                if e in target and target[e]/v>0:vals.add(_checked(target[e]/v))
            for v in sorted(vals):yield ((i,v),)
        for i,j in combinations(range(len(gs)),2):
            v=gs[i].get(zero,F(0))+gs[j].get(zero,F(0));c=target.get(zero,F(0))
            if v and c/v>0:yield ((i,_checked(c/v)),(j,_checked(c/v)))
            yield ((i,F(1)),(j,F(1)))
    for cs in candidates():
        work-=count+len(target)+1
        if work<0 or trials>=k:return SOSDiscoveryDEVResult('LIMIT',(),trials)
        r=dict(target)
        for j,w in cs:
            for e,c in gs[j].items():_acc(r,e,-w*c)
        extras=tuple((w,((zero,F(1)),),j) for j,w in cs)
        if not r:
            trials+=1
            if verify_polynomial_sos_bound_dev(terms,d,b,extras,sense=sense,constraints=constraints,max_workspace_bytes=max_workspace_bytes):
                return SOSDiscoveryDEVResult('FOUND',extras,trials)
            continue
        # First attempt exact sparse square recovery, including monomials
        # hidden by cancellation of diagonal coefficients.
        trials+=1
        try:
            sq,work,exhausted=_square_candidate(r,work)
            limited|=exhausted
            if sq is not None and verify_polynomial_sos_bound_dev(terms,d,b,sq+extras,sense=sense,constraints=constraints,max_workspace_bytes=max_workspace_bytes):
                return SOSDiscoveryDEVResult('FOUND',sq+extras,trials)
        except (ArithmeticError,ValueError):limited=True
        # Positive even terms give a restricted monomial basis. Cancellation may
        # hide needed monomials: failure of this basis has no negative meaning.
        basis=tuple(sorted(tuple(v//2 for v in e) for e,c in r.items() if c>0 and all(v%2==0 for v in e)))
        n=len(basis)
        if not n:continue
        if n>32:limited=True;continue
        work-=n*n*(d+1)+len(r)
        if work<0:return SOSDiscoveryDEVResult('LIMIT',(),trials)
        pairs={}
        for i,a in enumerate(basis):
            for j in range(i,n):
                e=tuple(x+y for x,y in zip(a,basis[j]))
                if e in r:pairs.setdefault(e,[]).append((i,j))
        if any(e not in pairs for e in r):continue
        exps=tuple(sorted(r));choices=tuple(sorted(pairs[e],key=lambda ij:(ij[0]!=ij[1],ij)) for e in exps)
        for allocation in product(*choices):
            cost=16*n**3+16*n*n+len(r)+1
            if trials>=k or work<cost:return SOSDiscoveryDEVResult('LIMIT',(),trials)
            trials+=1;work-=cost
            q=[[F(0) for _ in range(n)] for _ in range(n)]
            for e,(i,j) in zip(exps,allocation):q[i][j]=q[j][i]=r[e] if i==j else r[e]/2
            try:
                factor=_ldl(q)
                if factor is None:continue
                l,diag=factor
                factors=tuple((w,tuple((basis[i],l[i][j]) for i in range(j,n) if l[i][j]),None)
                              for j,w in enumerate(diag) if w)+extras
                if verify_polynomial_sos_bound_dev(terms,d,b,factors,sense=sense,constraints=constraints,max_workspace_bytes=max_workspace_bytes):
                    return SOSDiscoveryDEVResult('FOUND',factors,trials)
            except (ArithmeticError,ValueError):limited=True
    return SOSDiscoveryDEVResult('LIMIT' if limited else 'UNKNOWN',(),trials)
