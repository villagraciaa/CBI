"""Bounded exact threshold treewidth search. Exponential worst case, not FPT.
A successful ordering is independently verifiable; LIMIT is never a negative result.
"""
from dataclasses import dataclass
from .combinatorial_dev import _nat,_guard,_bits,_CAP
from .graph_theory_dev import GraphCSRDEV
from .stage71_proof_search_dev import verify_elimination_width_dev

@dataclass(frozen=True,slots=True)
class WidthDiscoveryDEVResult:
    status:str
    order:tuple
    threshold:int
    work:int


def discover_bounded_width_dev(graph,width,*,max_work=10_000_000,max_workspace_bytes=_CAP):
    """Complete branch search on <=128 vertices if work permits. Safe simplicial
    and degree-two elimination; heuristic fast path for larger graphs <=4096.
    NO is exhaustive search outcome, not an independently verified lower proof.
    """
    if not isinstance(graph,GraphCSRDEV) or graph.directed:raise ValueError('undirected CSR required')
    n=_nat(graph.n,0,4096);k=_nat(width,0,n);limit=_nat(max_work,1)
    _guard(max_workspace_bytes,65536+512*n+16*n*((n+7)//8)+128*len(graph.indices))
    a=tuple(sum(1<<int(v) for v in graph.indices[graph.indptr[u]:graph.indptr[u+1]]) for u in range(n));work=0
    class Limit(Exception):pass
    def tick(t):
        nonlocal work
        work+=t
        if work>limit:raise Limit
    def eliminate(a,live,v):
        s=a[v]&live;tick(s.bit_count()+1);a=list(a)
        for j in _bits(s):a[j]|=s&~(1<<j)
        return tuple(a),live&~(1<<v)
    def candidates(a,live):
        tick(live.bit_count());return sorted(( (a[v]&live).bit_count(),v) for v in _bits(live))
    def search(a,live):
        prefix=[]
        while live:
            cand=candidates(a,live)
            if cand[0][0]>k:return None
            safe=None
            for deg,v in cand:
                if deg>k:break
                # Simplicial vertices: clique neighbors. Degree 2 suppression is a minor.
                s=a[v]&live;tick(deg+1)
                if deg<=2 or all((s&~(1<<j))&~a[j]==0 for j in _bits(s)):
                    safe=v;break
            if safe is None:break
            a,live=eliminate(a,live,safe);prefix.append(safe)
        if not live:return tuple(prefix)
        if n>128:raise Limit
        for deg,v in cand:
            if deg>k:break
            aa,ll=eliminate(a,live,v);suffix=search(aa,ll)
            if suffix is not None:return tuple(prefix)+(v,)+suffix
        return None
    try:
        # Fast greedy attempt before recursive memory admission.
        live=(1<<n)-1;aa=a;order=[]
        while live:
            deg,v=candidates(aa,live)[0]
            if deg>k:break
            aa,live=eliminate(aa,live,v);order.append(v)
        if not live:return WidthDiscoveryDEVResult('YES',tuple(order),k,work)
        if n<=128:_guard(max_workspace_bytes,65536+512*n+128*len(graph.indices)+n*n*(128+8*((n+7)//8)))
        result=search(a,(1<<n)-1)
        return WidthDiscoveryDEVResult('NO' if result is None else 'YES',() if result is None else result,k,work)
    except Limit:return WidthDiscoveryDEVResult('LIMIT',(),k,min(work,limit))


def verify_width_discovery_dev(graph,result,*,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Independent YES witness check only; NO and LIMIT are not certificates."""
    return isinstance(result,WidthDiscoveryDEVResult) and result.status=='YES' and verify_elimination_width_dev(graph,result.order,result.threshold,max_work=max_work,max_workspace_bytes=max_workspace_bytes)
