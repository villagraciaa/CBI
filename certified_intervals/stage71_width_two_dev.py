"""Exact threshold certificates for partial 2-trees; no exponential enumeration.
DEV, CPU only. Reduction is a minor operation; every graph of treewidth <=k
has a vertex of degree <=k. For k<=2 low-degree elimination is safe.
"""
from dataclasses import dataclass
from collections import deque
from .combinatorial_dev import _nat,_guard,_CAP
from .graph_theory_dev import GraphCSRDEV

@dataclass(frozen=True,slots=True)
class SmallWidthDEVResult:
    status:str
    threshold:int
    order:tuple
    residual_vertices:int


def _prepare(g,k,cap,work):
    if not isinstance(g,GraphCSRDEV) or g.directed:raise ValueError('undirected simple CSR required')
    k=_nat(k,0,2);n=_nat(g.n,0,1_000_000);a=len(g.indices)
    # No fill-edge count increase; include adjacency sets, queue and certificate.
    _guard(cap,65536+768*n+384*a)
    if 24*(n+a+1)>_nat(work,1):raise ValueError('small-width work admission')
    return n,k,[set(g.indices[g.indptr[i]:g.indptr[i+1]]) for i in range(n)]


def certify_small_width_dev(graph,width=2,*,max_work=100_000_000,max_workspace_bytes=_CAP):
    """O(n+m) expected set-operation work; O(n+m) auxiliary objects.
    Negative certificate is an elimination prefix leaving a minor of minimum
    degree >k. Empty graph width convention zero. Weights are ignored.
    """
    n,k,a=_prepare(graph,width,max_workspace_bytes,max_work)
    live=bytearray([1])*n;queued=bytearray(n);q=deque();order=[]
    for v in range(n):
        if len(a[v])<=k:q.append(v);queued[v]=1
    while q:
        v=q.popleft();queued[v]=0
        if not live[v] or len(a[v])>k:continue
        ns=tuple(a[v]);order.append(v);live[v]=0
        for u in ns:a[u].remove(v)
        if len(ns)==2:
            u,w=ns;a[u].add(w);a[w].add(u)
        a[v].clear()
        for u in ns:
            if len(a[u])<=k and not queued[u]:q.append(u);queued[u]=1
    rem=n-len(order)
    return SmallWidthDEVResult('NO' if rem else 'YES',k,tuple(order),rem)


def verify_small_width_dev(graph,result,*,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Independent replay of arbitrary valid prefix, no generator queue.
    For NO, residual minimum degree exceeds threshold. Each reduction is
    vertex deletion or degree-two edge contraction, so residual is a minor.
    For YES, complete elimination gives a width witness.
    """
    try:
        if not isinstance(result,SmallWidthDEVResult):return False
        n,k,a=_prepare(graph,result.threshold,max_workspace_bytes,max_work)
        if not isinstance(result.order,tuple) or len(result.order)>n:return False
        if type(result.residual_vertices) is not int or result.residual_vertices!=n-len(result.order):return False
        live=bytearray([1])*n
        for v in result.order:
            if type(v) is not int or not 0<=v<n or not live[v] or len(a[v])>k:return False
            ns=tuple(a[v]);live[v]=0
            if len(ns)==2:
                u,w=ns;a[u].add(w);a[w].add(u)
            for u in ns:a[u].remove(v)
            a[v].clear()
        if result.status=='YES':return result.residual_vertices==0
        return result.status=='NO' and result.residual_vertices>0 and all(len(a[v])>k for v in range(n) if live[v])
    except (ValueError,TypeError,MemoryError,OverflowError):return False
