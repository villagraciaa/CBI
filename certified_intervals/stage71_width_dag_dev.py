"""DEV exact bounded treewidth threshold decision with checkable NO proof DAG.
The eliminated-set torso is order independent. Exponential worst case, not FPT.
No floating-point arithmetic. Logical budgets are not RSS guarantees.
"""
from dataclasses import dataclass
from .combinatorial_dev import _nat, _guard, _bits, _CAP
from .graph_theory_dev import GraphCSRDEV
from .stage71_proof_search_dev import verify_elimination_width_dev


@dataclass(frozen=True, slots=True)
class WidthDAGDEVResult:
    status: str
    threshold: int
    order: tuple
    negative_nodes: tuple  # (live mask, forced vertex or -1 for all children)
    work: int
    cache_hits: int


class _Limit(Exception):
    pass


def _admit(graph, width, states, work, cap):
    if not isinstance(graph, GraphCSRDEV) or graph.directed:
        raise ValueError('undirected simple CSR required')
    n = _nat(graph.n, 0, 128)
    k = _nat(width, 0, n)
    states = _nat(states, 1, 10_000_000)
    work = _nat(work, 1)
    # Allow recursion frames, persistent bitset torsos, proof dict, sorting,
    # output tuples, and verifier lookup/visited sets. Excludes caller data.
    base = 65536 + 256*n*n + 128*len(graph.indices)
    _guard(cap, base + 512)
    states = min(states, (cap-base)//512)
    a = tuple(sum(1 << int(v) for v in graph.indices[graph.indptr[u]:graph.indptr[u+1]]) for u in range(n))
    return n, k, states, work, a


def decide_width_dag_dev(graph, width, *, max_states=100000, max_work=10000000, max_workspace_bytes=_CAP):
    """YES gives order; NO gives a closed failed-state DAG; LIMIT gives neither.
    Safe forced steps: simplicial elimination or contraction to an exceptional
    neighbor incident to every missing neighborhood edge.
    Search memoizes negative live sets, not their elimination permutations.
    """
    n,k,cap,limit,a = _admit(graph,width,max_states,max_work,max_workspace_bytes)
    failed = {}; work = hits = 0
    def tick(count):
        nonlocal work
        if count > limit-work: raise _Limit
        work += count
    def visit(adj,live):
        nonlocal hits
        tick(1)
        if not live: return ()
        if live in failed:
            hits += 1; return None
        candidates = []
        for v in _bits(live):
            tick(1); s = adj[v]&live
            if s.bit_count() <= k: candidates.append((s.bit_count(),v,s))
        candidates.sort()
        forced = -1
        for d,v,s in candidates:
            # If missing edges all meet one neighbor, fill is precisely a
            # contraction minor; otherwise the branch cannot be forced.
            tick(d+1)
            exceptional=s
            for u in _bits(s):
                missing=(s^(1<<u))&~adj[u]
                if missing:
                    exceptional &= (1<<u) | (missing if missing.bit_count()==1 else 0)
                    if not exceptional: break
            if d <= 2 or exceptional:
                forced = v; candidates = [(d,v,s)]; break
        for d,v,s in candidates:
            tick(n+d+1); b = list(adj)
            for u in _bits(s): b[u] |= s ^ (1<<u)
            suffix = visit(tuple(b), live ^ (1<<v))
            if suffix is not None: return (v,)+suffix
        if len(failed) >= cap: raise _Limit
        failed[live] = forced
        return None
    try:
        order = visit(a,(1<<n)-1)
        if order is not None: return WidthDAGDEVResult('YES',k,order,(),work,hits)
        return WidthDAGDEVResult('NO',k,(),tuple(sorted(failed.items())),work,hits)
    except _Limit:
        return WidthDAGDEVResult('LIMIT',k,(),(),work,hits)


def verify_width_dag_dev(graph, result, *, max_states=100000, max_work=100000000, max_workspace_bytes=_CAP):
    """Independent NO replay from original graph via eliminated components.
    A proof node must close every legal transition, or a verified safe forced
    transition. Induction in decreasing live-set size proves infeasibility.
    """
    if not isinstance(result,WidthDAGDEVResult): return False
    try:
        n,k,cap,limit,a = _admit(graph,result.threshold,max_states,max_work,max_workspace_bytes)
        if type(result.order) is not tuple or type(result.negative_nodes) is not tuple: return False
        if result.status == 'YES':
            return not result.negative_nodes and verify_elimination_width_dev(graph,result.order,k,max_work=limit,max_workspace_bytes=max_workspace_bytes)
        if result.status != 'NO' or result.order or not 0<len(result.negative_nodes)<=cap: return False
        full = (1<<n)-1; nodes={}; used=0
        def tick(count):
            nonlocal used
            if count > limit-used: raise _Limit
            used+=count
        for row in result.negative_nodes:
            tick(1)
            if type(row) is not tuple or len(row)!=2: return False
            live,forced=row
            if type(live) is not int or not 0<live<=full or live in nodes: return False
            if type(forced) is not int or not -1<=forced<n: return False
            nodes[live]=forced
        seen=set(); scheduled={full}; stack=[full]
        while stack:
            live=stack.pop()
            if live in seen: continue
            if live not in nodes: return False
            seen.add(live); forced=nodes[live]
            # Reconstruct the torso from original edges, not search fill states.
            tick(n); torso=[a[v]&live for v in range(n)]
            remaining=full^live
            while remaining:
                front=remaining&-remaining; remaining^=front; boundary=0
                while front:
                    bit=front&-front; front^=bit; tick(1)
                    adj=a[bit.bit_length()-1]; boundary|=adj&live
                    new=adj&remaining; remaining^=new; front|=new
                for v in _bits(boundary): tick(1); torso[v]|=boundary^(1<<v)
            legal=[]
            for v in _bits(live):
                tick(1)
                if torso[v].bit_count()<=k: legal.append(v)
            if forced!=-1:
                if forced not in legal: return False
                s=torso[forced]; neighbors=tuple(_bits(s)); exceptional=None
                for i,u in enumerate(neighbors):
                    for v in neighbors[i+1:]:
                        tick(1)
                        if not torso[u]&(1<<v):
                            pair={u,v}
                            exceptional=pair if exceptional is None else exceptional&pair
                            if not exceptional: return False
                legal=[forced]
            for v in legal:
                tick(1); child=live^(1<<v)
                if not child or child not in nodes: return False
                if child not in scheduled:
                    scheduled.add(child); stack.append(child)
        return len(seen)==len(nodes)
    except (ValueError,TypeError,MemoryError,OverflowError,_Limit):
        return False
