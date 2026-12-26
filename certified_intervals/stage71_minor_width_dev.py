"""Exact minor-safe preprocessing plus bounded residual closure (not general FPT)."""
from collections import deque
from dataclasses import dataclass
from .combinatorial_dev import _nat, _guard, _CAP
from .graph_theory_dev import GraphCSRDEV
from .stage71_width_closure_dev import certify_width_threshold_dev, verify_width_threshold_dev, WidthClosureDEVResult

@dataclass(frozen=True, slots=True)
class MinorWidthDEVResult:
    status: str
    threshold: int
    reductions: tuple
    suffix: tuple
    obstruction: tuple
    closure: object
    work: int

class _Limit(Exception): pass

def _prepare(g,k,cap):
    if not isinstance(g,GraphCSRDEV) or g.directed: raise ValueError('undirected simple graph required')
    n=_nat(g.n,0,1_000_000); k=_nat(k,0,128)
    base=65536+1024*n+384*len(g.indices)
    _guard(cap,base)
    return n,k,base,[set(g.indices[g.indptr[i]:g.indptr[i+1]]) for i in range(n)]

def _exception(a,ns,tick):
    # Every missing edge must touch a single exceptional neighbor.
    # Intersect endpoints of missing edges; -1 means simplicial.
    candidates=None
    for i,u in enumerate(ns):
        for w in ns[i+1:]:
            tick(1)
            if w not in a[u]:
                candidates={u,w} if candidates is None else candidates&{u,w}
                if not candidates:return None
    return -1 if candidates is None else min(candidates)

def _reduce(a,v,ns):
    for u in ns:a[u].remove(v)
    for i,u in enumerate(ns):
        for w in ns[i+1:]:a[u].add(w);a[w].add(u)
    a[v].clear()

def _core(a,vs,cap):
    index={v:i for i,v in enumerate(vs)}
    edges=[(i,index[w]) for i,v in enumerate(vs) for w in a[v] if w in index and v<w]
    return GraphCSRDEV(len(vs),edges,edge_count=len(edges),directed=False,max_workspace_bytes=cap)

def certify_minor_width_dev(graph,width,*,max_work=100_000_000,max_states=1_000_000,max_workspace_bytes=_CAP):
    """Safe reductions: delete simplicial v or contract v to an exceptional
    neighbor w for which N(v)\\{w} is a clique, provided degree(v)<=k.
    Residual components <=128 vertices use exact closure; larger unresolved
    components return LIMIT unless a minimum-degree obstruction is found.
    Work is a logical operation budget, not elapsed time. No FPT claim.
    """
    n,k,base,a=_prepare(graph,width,max_workspace_bytes);limit=_nat(max_work,1);states=_nat(max_states,1,1_000_000);work=0
    live=bytearray([1])*n;queued=bytearray(n);q=deque();prefix=[];suffix=[]
    def tick(x):
        nonlocal work
        work+=x
        if work>limit:raise _Limit
    def enqueue(v):
        if live[v] and not queued[v] and len(a[v])<=k:queued[v]=1;q.append(v)
    def result(status,obs=(),closure=None):
        return MinorWidthDEVResult(status,k,tuple(prefix),tuple(suffix) if status=='YES' else (),obs,closure,min(work,limit))
    try:
        tick(n+len(graph.indices))
        for v in range(n):enqueue(v)
        while q:
            v=q.popleft();queued[v]=0;tick(1)
            if not live[v] or len(a[v])>k:continue
            ns=sorted(a[v]);tick(len(ns)+1);w=_exception(a,ns,tick)
            if w is None:continue
            tick(len(ns)**2+1);_reduce(a,v,ns);live[v]=0;prefix.append((v,w))
            # Only degrees/neighborhoods of ns changed; for another vertex
            # the clique test can change only if it neighbors a fill endpoint.
            for u in ns:
                enqueue(u);tick(len(a[u])+1)
                for j in a[u]:enqueue(j)
        seen=bytearray(n);unresolved=False
        for v in range(n):
            tick(1)
            if not live[v] or seen[v]:continue
            comp=[v];seen[v]=1
            for u in comp:
                tick(len(a[u])+1)
                for j in a[u]:
                    if not seen[j]:seen[j]=1;comp.append(j)
            vs=tuple(sorted(comp));tick(len(vs))
            if all(len(a[u])>k for u in vs):return result('NO',vs)
            if len(vs)>128:unresolved=True;continue
            remaining=max_workspace_bytes-base
            if remaining<=0:raise _Limit
            g=_core(a,vs,remaining)
            # Do not feed k>core size to inherited closure admission.
            if k>=len(vs)-1:suffix.extend(vs);continue
            if work>=limit:raise _Limit
            z=certify_width_threshold_dev(g,k,max_states=states,max_work=limit-work,max_workspace_bytes=remaining)
            tick(z.work)
            if z.status=='NO':return result('NO',vs,z)
            if z.status=='LIMIT':unresolved=True
            else:suffix.extend(vs[i] for i in z.order)
        return result('LIMIT' if unresolved else 'YES')
    except (_Limit,MemoryError):return result('LIMIT')

def verify_minor_width_dev(graph,result,*,max_work=100_000_000,max_states=1_000_000,max_workspace_bytes=_CAP):
    """Independently replay minor reductions, then a width witness or lower
    certificate on an induced residual minor. Never accepts LIMIT."""
    if not isinstance(result,MinorWidthDEVResult) or result.status not in ('YES','NO'):return False
    try:
        n,k,base,a=_prepare(graph,result.threshold,max_workspace_bytes);limit=_nat(max_work,1);work=n+len(graph.indices);live=bytearray([1])*n;arcs=len(graph.indices)
        def tick(x):
            nonlocal work
            work+=x
            if work>limit:raise _Limit
        def eliminate(v,w,minor):
            nonlocal arcs
            if type(v) is not int or not 0<=v<n or not live[v] or len(a[v])>k:return False
            ns=tuple(a[v]);tick(1+len(ns)**2)
            if minor and (type(w) is not int or (w!=-1 and w not in a[v])):return False
            # Independent predicate: check all pairs not incident to w.
            missing=0
            for i,u in enumerate(ns):
                for j in ns[i+1:]:
                    if j not in a[u]:
                        if minor and w not in (u,j):return False
                        missing+=1
            arcs+=2*(missing-len(ns));_guard(max_workspace_bytes,base+384*max(0,arcs-len(graph.indices)))
            _reduce(a,v,ns);live[v]=0;return True
        tick(0)
        if not isinstance(result.reductions,tuple) or len(result.reductions)>n:return False
        for v,w in result.reductions:
            if not eliminate(v,w,True):return False
        if result.status=='YES':
            if result.obstruction or result.closure is not None or not isinstance(result.suffix,tuple) or len(result.suffix)!=n-len(result.reductions):return False
            return all(eliminate(v,-1,False) for v in result.suffix) and not any(live)
        vs=result.obstruction
        if result.suffix or not isinstance(vs,tuple) or not vs or len(vs)>n or any(type(v) is not int or not 0<=v<n or not live[v] for v in vs) or len(set(vs))!=len(vs):return False
        selected=set(vs)
        if result.closure is None:
            tick(sum(len(a[v])+1 for v in vs));return all(sum(w in selected for w in a[v])>k for v in vs)
        z=result.closure
        if len(vs)>128 or tuple(sorted(vs))!=vs or not isinstance(z,WidthClosureDEVResult) or z.status!='NO' or z.threshold!=k:return False
        tick(sum(len(a[v])+1 for v in vs));return verify_width_threshold_dev(_core(a,vs,max_workspace_bytes-base),z,max_states=max_states,max_work=limit-work,max_workspace_bytes=max_workspace_bytes-base)
    except (TypeError,ValueError,MemoryError,OverflowError,IndexError,_Limit):return False
