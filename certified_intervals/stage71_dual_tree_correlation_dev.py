"""Exact finite-scale correlation counts using a disjoint dual-tree traversal.
No asymptotic dimension, probabilistic or statistical inference claim.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from bisect import bisect_left
from math import lcm
from .combinatorial_dev import _nat, _guard, _CAP
from .core import Interval
from .stage71_multiscale_dev import CorrelationDimensionDEVResult


@dataclass(slots=True)
class _Node:
    start: int
    end: int
    lo: tuple
    hi: tuple
    left: _Node | None = None
    right: _Node | None = None

    @property
    def size(self):
        return self.end-self.start


def dual_tree_correlation_dimension_dev(points, levels, *, bits=128,
        leaf_size=16, max_workspace_bytes=_CAP, max_work=100_000_000):
    """Exact alternative to dyadic_correlation_dimension_dev.
    Counts unordered distinct point-index pairs, including duplicate points.
    Logical work cap covers construction and traversal; exceeds => ValueError.
    Logical workspace excludes caller, allocator and interpreter overhead.
    Common integer lattice if denominator fits 512 bits; rational fallback.
    """
    n=_nat(len(points),2,100000);d=_nat(len(points[0]),1,16)
    k=_nat(len(levels),1,64);b=_nat(bits,1,4096);leaf=_nat(leaf_size,1,256)
    lv=tuple(_nat(s,0,64) for s in islice(iter(levels),k+1))
    if len(lv)!=k or any(x>=y for x,y in zip(lv,lv[1:])):
        raise ValueError('strictly increasing levels required')
    # Tree size <=2n-1. Reserve for coordinates, boxes, temporary sorting,
    # rational sums (denominator up to 1024*d bits), output and DFS stack.
    _guard(max_workspace_bytes,65536+n*(4096+2048*d)+65536*d+k*(8192+b*32))
    cap=_nat(max_work,1);work=0
    def charge(amount):
        nonlocal work
        work+=amount
        if work>cap:raise ValueError('dual-tree work budget exceeded')
    charge(n*d)
    a=[];scale=1
    for row in islice(iter(points),n+1):
        if len(row)!=d:raise ValueError('coordinate dimension mismatch')
        rr=[]
        for x in islice(iter(row),d+1):
            if isinstance(x,bool) or not isinstance(x,(int,Fraction)):
                raise TypeError('exact coordinates required')
            x=Fraction(x)
            if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>256:
                raise ValueError('coordinate precision cap')
            rr.append(x)
            if scale is not None:
                scale=lcm(scale,x.denominator)
                if scale.bit_length()>512:scale=None
        if len(rr)!=d:raise ValueError('dimension changed')
        a.append(tuple(rr))
    if len(a)!=n:raise ValueError('point count changed')
    if scale is not None:
        charge(n*d)
        a=[tuple(x.numerator*(scale//x.denominator) for x in row) for row in a]
        radii=[(scale*scale)>>(2*s) for s in reversed(lv)]
    else:
        radii=[Fraction(1,1<<(2*s)) for s in reversed(lv)]
    # A node owns a contiguous, disjoint segment of the mutable point list.
    def build(start,end):
        m=end-start;charge(2*m*d)
        lo=list(a[start]);hi=lo.copy()
        for i in range(start+1,end):
            for j,x in enumerate(a[i]):
                if x<lo[j]:lo[j]=x
                if x>hi[j]:hi[j]=x
        node=_Node(start,end,tuple(lo),tuple(hi))
        if m>leaf and lo!=hi:
            charge(d+m*(m.bit_length()+1))
            axis=max(range(d),key=lambda j:hi[j]-lo[j])
            a[start:end]=sorted(a[start:end],key=lambda row:row[axis])
            mid=(start+end)//2
            node.left=build(start,mid);node.right=build(mid,end)
        return node
    root=build(0,n);hist=[0]*(k+1);stack=[(root,root)]
    while stack:
        u,v=stack.pop();same=u is v
        count=u.size*(u.size-1)//2 if same else u.size*v.size
        if not count:continue
        charge(4*d+2*k.bit_length()+1)
        low=0;high=0
        for ul,uh,vl,vh in zip(u.lo,u.hi,v.lo,v.hi):
            gap=max(0,ul-vh,vl-uh);far=max(abs(ul-vh),abs(uh-vl))
            low+=gap*gap;high+=far*far
        i=bisect_left(radii,low);j=bisect_left(radii,high)
        if i==j:
            hist[i]+=count;continue
        if same and u.left is not None:
            stack.extend(((u.right,u.right),(u.left,u.right),(u.left,u.left)))
        elif not same and u.left is not None and (v.left is None or u.size>=v.size):
            stack.extend(((u.right,v),(u.left,v)))
        elif not same and v.left is not None:
            stack.extend(((u,v.right),(u,v.left)))
        else:
            charge(count*(d+k.bit_length()))
            for p in range(u.start,u.end):
                for q in range(v.start,p if same else v.end):
                    dist=sum((x-y)**2 for x,y in zip(a[p],a[q]))
                    hist[bisect_left(radii,dist)]+=1
    pairs=n*(n-1)//2
    if sum(hist)!=pairs:raise ArithmeticError('pair partition invariant failed')
    counts=[];total=0
    for h in hist[:k]:total+=h;counts.append(total)
    counts=tuple(reversed(counts))
    slopes=tuple(Interval.point(Fraction(x,y),b).log2()/Interval.point(t-s,b)
                 if y else None for s,t,x,y in zip(lv,lv[1:],counts,counts[1:]))
    return CorrelationDimensionDEVResult(lv,pairs,counts,slopes)
