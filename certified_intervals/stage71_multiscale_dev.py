"""DEV77 finite exact Markov diagnostics, correlation slopes and graph exchange.
No asymptotic dimension or statistical confidence claim. Logical budgets only.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from bisect import bisect_left
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import os
from .combinatorial_dev import _nat,_guard,_CAP
from .core import Interval
from .graph_theory_dev import GraphCSRDEV


def _transition_counts(counts,cap,work):
    n=_nat(len(counts),1,128);_guard(cap,32768+2048*n*n)
    if n**3>_nat(work,1):raise ValueError('Markov work admission exceeded')
    a=tuple(tuple(_nat(x,0,(1<<256)-1) for x in islice(iter(row),n+1)) for row in islice(iter(counts),n+1))
    if len(a)!=n or any(len(row)!=n or not sum(row) for row in a):raise ValueError('positive row totals and square count table required')
    return a,tuple(map(sum,a))


@dataclass(frozen=True,slots=True)
class MarkovMixingBoundDEVResult:
    contraction:Fraction
    steps:int
    tv_bound:Fraction
    stationary_candidate_error:Fraction|None


def markov_mixing_bound_dev(counts,steps,*,stationary_counts=None,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Exact Dobrushin one-step contraction, uniform TV distance to a stationary
    distribution <= tau**steps. If tau<1, stationary distribution unique, and
    approximate normalized candidate error <= ||mu P-mu||_TV/(1-tau).
    Tau=1 produces only the trivial bound; no convergence claim in that case.
    """
    a,r=_transition_counts(counts,max_workspace_bytes,max_work);n=len(a);steps=_nat(steps,0,4096)
    tau=Fraction(0)
    for i in range(n):
        for j in range(i):
            den=r[i]*r[j];overlap=sum(min(a[i][k]*r[j],a[j][k]*r[i]) for k in range(n));tau=max(tau,Fraction(den-overlap,den))
    _guard(max_workspace_bytes,32768+2048*n*n+4*steps*((tau.denominator.bit_length()+7)//8+64))
    error=None
    if stationary_counts is not None:
        s=tuple(_nat(x,0,(1<<256)-1) for x in islice(iter(stationary_counts),n+1))
        if len(s)!=n or not sum(s):raise ValueError('invalid stationary candidate counts')
        S=sum(s);mu=tuple(Fraction(x,S) for x in s)
        residual=sum(abs(sum(mu[i]*Fraction(a[i][j],r[i]) for i in range(n))-mu[j]) for j in range(n))/2
        if tau<1:error=min(Fraction(1),residual/(1-tau))
        elif residual==0:error=Fraction(0) # distance to a stationary distribution, not uniqueness
    return MarkovMixingBoundDEVResult(tau,steps,tau**steps,error)


def markov_lumpability_dev(counts,labels,*,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Return exact quotient transition rows if strongly lumpable, else None.
    Label values must be consecutive nonnegative integers. No statistical test.
    """
    a,r=_transition_counts(counts,max_workspace_bytes,max_work);n=len(a);lab=tuple(_nat(x,0,n-1) for x in islice(iter(labels),n+1))
    if len(lab)!=n or set(lab)!=set(range(max(lab)+1)):raise ValueError('invalid consecutive labels')
    q=max(lab)+1;out=[None]*q
    for i in range(n):
        sums=[0]*q
        for j,x in enumerate(a[i]):sums[lab[j]]+=x
        row=tuple(Fraction(x,r[i]) for x in sums);k=lab[i]
        if out[k] is None:out[k]=row
        elif out[k]!=row:return None
    return tuple(out)


@dataclass(frozen=True,slots=True)
class CorrelationDimensionDEVResult:
    levels:tuple
    pair_count:int
    close_counts:tuple
    slopes:tuple


def dyadic_correlation_dimension_dev(points,levels,*,bits=128,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Exact count of unordered distinct point-index pairs with Euclidean
    distance <= 2^-s. Duplicates count as zero-distance pairs. Finite-scale
    log slopes only, None for zero counts, not an asymptotic dimension proof.
    """
    n=_nat(len(points),2,100000);d=_nat(len(points[0]),1,16);k=_nat(len(levels),1,64);b=_nat(bits,1,4096)
    lv=tuple(_nat(s,0,64) for s in islice(iter(levels),k+1))
    if len(lv)!=k or any(x>=y for x,y in zip(lv,lv[1:])):raise ValueError('strictly increasing levels required')
    pairs=n*(n-1)//2
    if pairs*(d+k.bit_length())>_nat(max_work,1):raise ValueError('pair work admission exceeded')
    _guard(max_workspace_bytes,32768+n*d*1024+k*2048)
    a=[]
    for row in islice(iter(points),n+1):
        if len(row)!=d:raise ValueError('coordinate dimension mismatch')
        rr=[]
        for x in islice(iter(row),d+1):
            if isinstance(x,bool) or not isinstance(x,(int,Fraction)):raise TypeError('exact coordinates required')
            x=Fraction(x)
            if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>256:raise ValueError('coordinate precision cap')
            rr.append(x)
        if len(rr)!=d:raise ValueError('dimension changed')
        a.append(tuple(rr))
    if len(a)!=n:raise ValueError('point count changed')
    # Ascending squared radii. Count each pair once in a difference histogram;
    # suffix contribution via prefix sums, no all-pairs storage.
    radii=[Fraction(1,1<<(2*s)) for s in reversed(lv)];hist=[0]*(k+1)
    for i,row in enumerate(a):
        for j in range(i):
            dist=sum((x-y)**2 for x,y in zip(row,a[j]));idx=bisect_left(radii,dist)
            if idx<k:hist[idx]+=1
    counts=[];v=0
    for h in hist[:k]:v+=h;counts.append(v)
    counts=tuple(reversed(counts));slopes=tuple(Interval.point(Fraction(x,y),b).log2()/Interval.point(t-s,b) if y else None for s,t,x,y in zip(lv,lv[1:],counts,counts[1:]))
    return CorrelationDimensionDEVResult(lv,pairs,counts,slopes)


def write_graph_matrix_market_dev(graph,path,*,max_file_bytes=1_000_000_000):
    """Strict Matrix Market coordinate integer square graph. One-based IDs;
    undirected stored lower triangular, directed general, no diagonal/duplicates.
    Return SHA256 of exact file bytes. Atomic POSIX replacement.
    """
    if not isinstance(graph,GraphCSRDEV):raise TypeError('GraphCSRDEV required')
    cap=_nat(max_file_bytes,1);p=Path(path);name=None;h=sha256();size=0
    m=graph.arc_count if graph.directed else graph.arc_count//2
    try:
        with NamedTemporaryFile(dir=p.parent,prefix='.mm-',delete=False) as f:
            name=f.name
            def emit(s):
                nonlocal size
                b=s.encode('ascii');size+=len(b)
                if size>cap:raise MemoryError('Matrix Market byte cap')
                h.update(b);f.write(b)
            emit('%%MatrixMarket matrix coordinate integer '+('general' if graph.directed else 'symmetric')+'\n');emit(f'{graph.n} {graph.n} {m}\n')
            for u in range(graph.n):
                for v,w in graph.neighbors(u):
                    if graph.directed or u>v:emit(f'{u+1} {v+1} {w}\n')
            f.flush();os.fsync(f.fileno())
        os.replace(name,p);name=None
    finally:
        if name is not None:os.unlink(name)
    return h.hexdigest()


def read_graph_matrix_market_dev(path,*,expected_sha256=None,max_file_bytes=1_000_000_000,max_workspace_bytes=_CAP):
    """Strict integer general/symmetric coordinate subset; no pattern/real,
    duplicate coordinates, diagonals, rectangular matrices or upper triangles.
    Optional external content digest. Bounded line length and file bytes.
    """
    cap=_nat(max_file_bytes,1);p=Path(path);h=sha256();size=0
    with p.open('rb') as f:
        if os.fstat(f.fileno()).st_size>cap:raise MemoryError('Matrix Market byte cap')
        def line():
            nonlocal size
            b=f.readline(4097);size+=len(b)
            if len(b)>4096 or size>cap:raise ValueError('Matrix Market line/byte cap')
            h.update(b);return b
        head=line().strip().lower().split()
        if len(head)!=5 or head[:4]!=[b'%%matrixmarket',b'matrix',b'coordinate',b'integer'] or head[4] not in (b'general',b'symmetric'):raise ValueError('unsupported Matrix Market header')
        directed=head[4]==b'general'
        def data_line():
            while True:
                b=line()
                if not b:return None
                s=b.strip()
                if s and not s.startswith(b'%'):return s.split()
        dim=data_line()
        if dim is None or len(dim)!=3:raise ValueError('missing dimensions')
        n,n2,m=map(int,dim);_nat(n,0,2**63-1);_nat(m,0,2**63-1)
        if n!=n2:raise ValueError('square graph required')
        def edges():
            for _ in range(m):
                row=data_line()
                if row is None or len(row)!=3:raise ValueError('missing/invalid matrix entry')
                u,v,w=map(int,row)
                if not directed and u<=v:raise ValueError('strict lower-triangle symmetric graph required')
                yield u-1,v-1,w
            if data_line() is not None:raise ValueError('unexpected extra entries')
        g=GraphCSRDEV(n,edges(),edge_count=m,directed=directed,max_workspace_bytes=max_workspace_bytes)
    if expected_sha256 is not None and h.hexdigest()!=expected_sha256:raise ValueError('Matrix Market SHA256 mismatch')
    return g
