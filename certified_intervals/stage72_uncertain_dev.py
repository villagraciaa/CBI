"""Rational interval-parameter ReLU networks. Real arithmetic, not IEEE error.
Independent parameter intervals (also sound for correlated subsets). Nominal
proof plus signed perturbation recurrence and direct interval enclosure.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from .combinatorial_dev import _CAP, _guard, _nat
from .stage72_relu_dev import _q, _checked, _prepare, _linear_bounds, _sum
from .stage72_affine_proof_dev import (ReLUAffineProofDEVResult,
    certify_relu_affine_proof_dev, verify_relu_affine_proof_dev)

@dataclass(frozen=True, slots=True)
class UncertainReLUDEVResult:
    nominal_proof: ReLUAffineProofDEVResult
    interval_bounds: tuple
    perturbation_bounds: tuple
    bounds: tuple


def _interval(x):
    if isinstance(x,(int,F)) and not isinstance(x,bool):
        l=u=_q(x)
    elif type(x) in (tuple,list) and len(x)==2:
        l,u=map(_q,x)
    else:raise TypeError('rational scalar or endpoint pair required')
    if l>u:raise ValueError('reversed parameter interval')
    return l,u


def _mid(p):return _q(_checked((p[0]+p[1])/2))
def _add(a,b):return _checked(a[0]+b[0]),_checked(a[1]+b[1])
def _scale(a,s):return tuple(_checked(x*s) for x in (a if s>=0 else a[::-1]))
def _mul(a,b):
    p=tuple(_checked(x*y) for x in a for y in b);return min(p),max(p)
def _isum(pairs,b=(F(0),F(0))):
    for p in pairs:b=_add(b,p)
    return b


def _setup(layers,box,objectives,cap,work):
    n=_nat(len(box),1,256);_nat(len(layers),1,32);s=n;w=0
    for W,b in layers:
        m=_nat(len(W),1,256)
        if len(b)!=m or any(len(row)!=n for row in W):raise ValueError('layer dimensions')
        w+=m*n;s+=m;n=m
    r=n if objectives is None else _nat(len(objectives),1,256)
    if objectives is not None and any(len(c)!=n for c in objectives):raise ValueError('objective dimensions')
    reserve=65536+4096*(12*w+20*s+8*r*n)
    _guard(cap,reserve+1)
    # Charge bounded rational operation slots separately from nominal proof budget.
    charge=64*(w*(r+1)+s+r*n)
    if charge>=_nat(work,1):raise ValueError('uncertainty work admission exceeded')
    p=tuple((tuple(tuple(_interval(x) for x in row) for row in W),tuple(map(_interval,b))) for W,b in layers)
    mid=tuple((tuple(tuple(_mid(x) for x in row) for row in W),tuple(map(_mid,b))) for W,b in p)
    mid,box,obj=_prepare(mid,box,objectives,cap-reserve,work-charge)
    return p,mid,box,obj,cap-reserve,work-charge


def _evaluate(p,mid,box,obj,proof):
    # Exact nominal forward interval + uncertain forward interval + signed error.
    un=nom=box;err=((F(0),F(0)),)*len(box)
    for i,((W,b),(M,c)) in enumerate(zip(p,mid)):
        delta=tuple(tuple((_checked(l-v),_checked(u-v)) for (l,u),v in zip(row,mrow)) for row,mrow in zip(W,M))
        db=tuple((_checked(l-v),_checked(u-v)) for (l,u),v in zip(b,c))
        if i==len(p)-1:
            final_box=tuple(_isum((_mul(a,x) for a,x in zip(row,un)),t) for row,t in zip(W,b))
            ibp=tuple(_linear_bounds(o,F(0),final_box) for o in obj)
            local_delta=tuple(_isum((_mul(a,x) for a,x in zip(row,un)),t) for row,t in zip(delta,db))
            out=[]
            # Combine nominal coefficients before bounding shared error variables.
            for o in obj:
                merged=tuple(_sum(v*row[j] for v,row in zip(o,M)) for j in range(len(un)))
                de=_linear_bounds(merged,F(0),err)
                for v,term in zip(o,local_delta):
                    if v:de=_add(de,_scale(term,v))
                out.append(de)
            perturb=tuple(out)
            expanded=tuple(_add(a,b) for a,b in zip(proof.bounds,perturb))
            final=tuple((max(a,c),min(b,d)) for (a,b),(c,d) in zip(ibp,expanded))
            if any(l>u for l,u in final):raise ArithmeticError('inconsistent certified bounds')
            return UncertainReLUDEVResult(proof,ibp,perturb,final)
        up=tuple(_isum((_mul(a,x) for a,x in zip(row,un)),t) for row,t in zip(W,b))
        np=tuple(_linear_bounds(row,t,nom) for row,t in zip(M,c))
        ep=tuple(_add(_linear_bounds(row,F(0),err),_isum((_mul(a,x) for a,x in zip(drow,un)),t)) for row,drow,t in zip(M,delta,db))
        next_err=[]
        for (l,u),(nl,nu),(el,eu) in zip(up,np,ep):
            # ReLU monotonicity and 1-Lipschitz: signed difference lies between 0 and delta.
            a,b=(el,eu) if l>=0 and nl>=0 else ((F(0),F(0)) if u<=0 and nu<=0 else (min(F(0),el),max(F(0),eu)))
            a=max(a,_checked(max(F(0),l)-max(F(0),nu)))
            b=min(b,_checked(max(F(0),u)-max(F(0),nl)))
            if a>b:raise ArithmeticError('inconsistent perturbation interval')
            next_err.append((a,b))
        un=tuple((max(F(0),l),max(F(0),u)) for l,u in up)
        nom=tuple((max(F(0),l),max(F(0),u)) for l,u in np)
        err=tuple(next_err)


def certify_uncertain_relu_dev(layers,box,objectives=None,*,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    """Exact interval parameter bounds with independently verifiable nominal dual proof."""
    p,mid,box,obj,cap,work=_setup(layers,box,objectives,max_workspace_bytes,max_work)
    proof=certify_relu_affine_proof_dev(mid,box,obj,max_workspace_bytes=cap,max_work=work,max_proof_terms=max_proof_terms)
    return _evaluate(p,mid,box,obj,proof)


def verify_uncertain_relu_dev(layers,box,result,objectives=None,*,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    """Check nominal witnesses without search; replay signed interval recurrence."""
    if type(result) is not UncertainReLUDEVResult:return False
    try:
        p,mid,box,obj,cap,work=_setup(layers,box,objectives,max_workspace_bytes,max_work)
        if not verify_relu_affine_proof_dev(mid,box,result.nominal_proof,obj,max_workspace_bytes=cap,max_work=work,max_proof_terms=max_proof_terms):return False
        return result==_evaluate(p,mid,box,obj,result.nominal_proof)
    except (TypeError,ValueError,MemoryError,ArithmeticError,OverflowError,IndexError):return False
