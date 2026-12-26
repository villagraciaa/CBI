"""DEV constructive FPT treewidth approximation by exact terminal separators.
Uncapped: if tw(G)<=k, returns a decomposition of width <=4(k+1).
UNKNOWN is not a certified lower bound. LIMIT supplies no certificate.
Integer-only, undirected structural graph; weights ignored. CPU implementation.
"""
from dataclasses import dataclass
from itertools import combinations
from collections import deque
from .combinatorial_dev import _nat, _guard, _bits, _CAP
from .graph_theory_dev import GraphCSRDEV

@dataclass(frozen=True, slots=True)
class BalancedWidthDEVResult:
    status: str
    threshold: int
    width: int
    bags: tuple  # vertex masks
    parents: tuple  # root -1, all other parents precede child
    work: int
    flow_trials: int

class _Limit(Exception):
    pass

def _admit(graph, threshold, work, cap):
    if not isinstance(graph, GraphCSRDEV) or graph.directed:
        raise ValueError('undirected simple CSR required')
    n = _nat(graph.n, 0, 4096)
    k = _nat(threshold, 0, n)
    limit = _nat(work, 1)
    # Bitsets, pending tasks, certificate, residual dictionary network,
    # temporary combinations and verification adjacency unions. Logical cap.
    _guard(cap, 65536 + 16*n*n + 2048*(n+graph.arc_count))
    return n,k,limit

def _components(a, live, tick):
    while live:
        todo=live&-live; live^=todo; comp=0
        while todo:
            b=todo&-todo; todo^=b; comp|=b; tick(1)
            nxt=a[b.bit_length()-1]&live; live^=nxt; todo|=nxt
        yield comp

def _cut(a, live, left, right, budget, tick):
    """Exact bounded integral vertex cut. Terminals/graph arcs capacity budget+1."""
    if not left or not right: return 0
    n=len(a); src=2*n; sink=src+1; inf=budget+1
    tick(2*n+2); res=[{} for _ in range(2*n+2)]; terminals=left|right
    def arc(u,v,c):
        res[u][v]=res[u].get(v,0)+c
        res[v].setdefault(u,0)
    for u in _bits(live):
        tick(1); b=1<<u
        arc(2*u,2*u+1,inf if terminals&b else 1)
        if left&b: arc(src,2*u,inf)
        if right&b: arc(2*u+1,sink,inf)
        for v in _bits(a[u]&live):
            tick(1); arc(2*u+1,2*v,inf)
    flow=0
    while flow<=budget:
        tick(2*n+2); par=[-1]*(2*n+2); par[src]=src; q=deque([src])
        while q and par[sink]<0:
            u=q.popleft()
            for v,c in res[u].items():
                tick(1)
                if c and par[v]<0:
                    par[v]=u; q.append(v)
                    if v==sink: break
        if par[sink]<0:
            cut=0
            for u in _bits(live):
                tick(1)
                if par[2*u]>=0 and par[2*u+1]<0: cut|=1<<u
            if cut&terminals or cut.bit_count()!=flow: raise RuntimeError('invalid residual cut')
            return cut
        v=sink; amount=inf
        while v!=src:
            tick(1); u=par[v]; amount=min(amount,res[u][v]); v=u
        if flow+amount>budget: return None
        v=sink
        while v!=src:
            tick(1); u=par[v]; res[u][v]-=amount; res[v][u]+=amount; v=u
        flow+=amount
    return None

def approximate_balanced_width_dev(graph, threshold, *, max_work=10_000_000, max_workspace_bytes=_CAP):
    """Return UPPER (independently checkable bags), UNKNOWN, or LIMIT.
    If tw<=k, absent resource limits the construction succeeds. No claim that
    UPPER decides tw<=k, nor that UNKNOWN is an independently verified NO.
    """
    n,k,limit=_admit(graph,threshold,max_work,max_workspace_bytes)
    work=trials=0; s=k+1; w=3*s+1; balance=2*s
    bags=[]; parents=[]
    def tick(q):
        nonlocal work
        if q>limit-work: raise _Limit
        work+=q
    def result(status):
        return BalancedWidthDEVResult(status,k,max(0,max((b.bit_count()-1 for b in bags),default=0)) if status=='UPPER' else -1,tuple(bags) if status=='UPPER' else (),tuple(parents) if status=='UPPER' else (),work,trials)
    try:
        tick(n+graph.arc_count)
        a=tuple(sum(1<<int(v) for v in graph.indices[graph.indptr[u]:graph.indptr[u+1]]) for u in range(n))
        def separator(live,W):
            nonlocal trials
            # Empty cut first, then exact terminal partition enumeration.
            if all((c&W).bit_count()<=balance for c in _components(a,live,tick)): return 0
            # Cheap checked BFS-layer candidates. The proof does not rely on
            # this heuristic; failed candidates fall through to exact search.
            start=W&-W; front=start; remaining=live^start; before=0
            while front:
                tick(1); hits=(front&W).bit_count()
                if front.bit_count()<=s and before<=balance and w-before-hits<=balance:
                    if all((c&W).bit_count()<=balance for c in _components(a,live^front,tick)): return front
                nxt=0
                for u in _bits(front): tick(1); nxt|=a[u]&remaining
                remaining^=nxt; front=nxt; before+=hits
            # Size-two adjacent separators are useful for partial 2-trees.
            if s>=2:
                for u in _bits(live):
                    for v in _bits(a[u]&live&~((1<<(u+1))-1)):
                        tick(1); sep=(1<<u)|(1<<v)
                        if all((c&W).bit_count()<=balance for c in _components(a,live^sep,tick)): return sep
            terminals=tuple(_bits(W))
            for j in range(min(s,len(terminals))+1):
                for removed in combinations(terminals,j):
                    tick(w); z=sum(1<<u for u in removed); rest=W^z; count=rest.bit_count()
                    # Symmetry breaking: smallest surviving terminal in left.
                    first=rest&-rest; tail=tuple(_bits(rest^first)) if first else ()
                    for lsize in range(max(1,count-balance),min(count,balance)+1):
                        for group in combinations(tail,lsize-1):
                            tick(w); left=first|sum(1<<u for u in group); right=rest^left
                            trials+=1; x=_cut(a,live^z,left,right,s-j,tick)
                            if x is not None:
                                sep=z|x
                                # Check actual component balance, not just claimed cut.
                                if sep.bit_count()>s or any((c&W).bit_count()>balance for c in _components(a,live^sep,tick)):
                                    raise RuntimeError('separator invariant failed')
                                return sep
            return None
        stack=[((1<<n)-1,0,-1)]
        while stack:
            live,bound,parent=stack.pop(); tick(1)
            idx=len(bags)
            if live.bit_count()<=w:
                bag=live; bags.append(bag); parents.append(parent); continue
            W=bound
            # Spread new terminals through canonical vertex order, without
            # changing the boundary inclusion or separator guarantee.
            fresh=tuple(_bits(live^bound)); need=w-bound.bit_count(); tick(len(fresh))
            for i in range(need): W|=1<<fresh[(2*i+1)*len(fresh)//(2*need)]
            assert W.bit_count()==w
            sep=separator(live,W)
            if sep is None: return result('UNKNOWN')
            bag=W|sep; bags.append(bag); parents.append(parent)
            children=[]
            for c in _components(a,live^sep,tick):
                if not c&~W: continue  # fully covered by parent bag
                child=c|sep; boundary=(c&W)|sep
                if boundary.bit_count()>=w or child==live: raise RuntimeError('nonprogressing separator')
                children.append((child,boundary,idx))
            stack.extend(reversed(children))
        return result('UPPER')
    except _Limit:
        return result('LIMIT')

def verify_balanced_width_dev(graph, result, *, max_work=100_000_000, max_workspace_bytes=_CAP):
    """Independent tree decomposition replay, without separators or max flow.
    For each vertex, occurrence count minus containing tree edges must be one.
    Every graph edge must be covered. Verifies only the reported upper bound.
    """
    if type(result) is not BalancedWidthDEVResult or result.status!='UPPER': return False
    try:
        n,k,limit=_admit(graph,result.threshold,max_work,max_workspace_bytes)
        if type(result.bags) is not tuple or type(result.parents) is not tuple: return False
        b=result.bags; p=result.parents
        if not 1<=len(b)<=max(1,n) or len(p)!=len(b): return False
        if type(result.width) is not int or not 0<=result.width<=4*(k+1): return False
        if limit<n+graph.arc_count: return False
        work=n+graph.arc_count; full=(1<<n)-1; counts=[0]*n; edges=[0]*n; cover=[0]*n; width=0
        for i,(mask,parent) in enumerate(zip(b,p)):
            if type(mask) is not int or not 0<=mask<=full or type(parent) is not int: return False
            if (i==0 and parent!=-1) or (i>0 and not 0<=parent<i): return False
            if n and not mask: return False
            width=max(width,mask.bit_count()-1); inter=mask&b[parent] if i else 0
            work+=1+mask.bit_count()+inter.bit_count()
            if work>limit:return False
            for u in _bits(mask): counts[u]+=1; cover[u]|=mask
            for u in _bits(inter): edges[u]+=1
        if width!=result.width or any(c-e!=1 for c,e in zip(counts,edges)): return False
        for u,v,_ in graph.arcs():
            if not cover[u]&(1<<v):return False
        return True
    except (ValueError,TypeError,MemoryError,IndexError,OverflowError):
        return False
