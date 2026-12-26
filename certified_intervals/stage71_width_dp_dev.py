"""Exact weighted independent set on a supplied bounded-width elimination order.
The order is a width witness, not a proof of minimum treewidth. DEV only.
"""
from dataclasses import dataclass
from itertools import islice
from .combinatorial_dev import _nat,_guard,_bits,_CAP
from .graph_theory_dev import GraphCSRDEV


@dataclass(frozen=True,slots=True)
class WidthIndependentSetDEVResult:
    value:int
    vertices:tuple
    width:int
    tables:tuple


def _prepare(g,weights,order,width,cap,work):
    if not isinstance(g,GraphCSRDEV) or g.directed:raise ValueError('undirected CSR required')
    n=_nat(g.n,0,100000);w=_nat(width,0,20);m=len(g.indices)
    _guard(cap,65536+1024*n+640*m+320*n*w*w)
    if n*max(1,w*w)+m>work:raise ValueError('fill work admission')
    order=tuple(_nat(v,0,n-1) for v in islice(iter(order),n+1));weights=tuple(_nat(x,0,2**63-1) for x in islice(iter(weights),n+1))
    if len(order)!=n or len(set(order))!=n or len(weights)!=n:raise ValueError('invalid order or weights')
    pos={v:i for i,v in enumerate(order)};a=[set(pos[int(v)] for v in g.indices[g.indptr[u]:g.indptr[u+1]]) for u in order]
    sep=[];forbid=[];children=[[] for _ in order];roots=[];orig=[set(x) for x in a];actual=0;used=0
    for i in range(n):
        s=tuple(sorted(a[i]));d=len(s);actual=max(actual,d)
        if d>w:raise ValueError('elimination width exceeds limit')
        sep.append(s);forbid.append(sum(1<<j for j,v in enumerate(s) if v in orig[i]));used+=1<<d
        if used*max(1,w+1)>work:raise ValueError('width DP work admission')
        for j,u in enumerate(s):
            a[u].remove(i);a[u].update(s[:j]);a[u].update(s[j+1:])
        a[i].clear()
        if s:children[s[0]].append(i)
        else:roots.append(i)
    _guard(cap,65536+1024*n+640*m+320*n*w*w+96*used)
    # Each child separator is contained in parent's bag by fill construction.
    maps=[]
    for i in range(n):
        bag={v:j+1 for j,v in enumerate(sep[i])};bag[i]=0
        maps.append(tuple((c,tuple(bag[v] for v in sep[c])) for c in children[i]))
    effort=sum((1<<len(sep[i]))*(1+sum(1+len(p) for _,p in maps[i]))*2 for i in range(n))
    if effort>work:raise ValueError('width DP transition work admission')
    return order,weights,sep,forbid,roots,maps,actual


def _index(mask,projection):
    return sum(((mask>>j)&1)<<k for k,j in enumerate(projection))


def _options(i,mask,weights,order,forbid,maps,tables):
    z=mask<<1;v0=sum(tables[c][_index(z,p)] for c,p in maps[i]);v1=None
    if not(mask&forbid[i]):v1=weights[order[i]]+sum(tables[c][_index(z|1,p)] for c,p in maps[i])
    return v0,v1


def width_independent_set_dev(graph,weights,order,*,max_width=16,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Nonnegative integer vertex weights. FPT DP in supplied width w, not
    FPT search for a decomposition. Returns complete local Bellman tables.
    """
    o,a,s,f,r,m,w=_prepare(graph,weights,order,max_width,max_workspace_bytes,_nat(max_work,1));tables=[]
    for i,sep in enumerate(s):
        row=[]
        for mask in range(1<<len(sep)):
            x,y=_options(i,mask,a,o,f,m,tables);row.append(x if y is None else max(x,y))
        tables.append(tuple(row))
    chosen=set()
    for i in range(len(o)-1,-1,-1):
        mask=sum(1<<j for j,v in enumerate(s[i]) if v in chosen)
        x,y=_options(i,mask,a,o,f,m,tables)
        if y is not None and y>x:chosen.add(i)
    return WidthIndependentSetDEVResult(sum(tables[i][0] for i in r),tuple(sorted(o[i] for i in chosen)),w,tuple(tables))


def verify_width_independent_set_dev(graph,weights,order,result,*,max_width=16,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Check every Bellman equality and feasible original-graph witness. No search replay.
    A complete checked table is an exact upper bound by induction.
    """
    if not isinstance(result,WidthIndependentSetDEVResult):return False
    try:
        o,a,s,f,r,m,w=_prepare(graph,weights,order,max_width,max_workspace_bytes,_nat(max_work,1));n=len(o);t=result.tables;total=sum(a)
        if w!=result.width or len(t)!=n:return False
        for i,sep in enumerate(s):
            if len(t[i])!=1<<len(sep):return False
            for mask,val in enumerate(t[i]):
                if type(val) is not int or val<0 or val>total:return False
                expected=[]
                for take in (0,1):
                    if take and mask&f[i]:continue
                    assignment=2*mask+take;bound=take*a[o[i]]
                    for child,p in m[i]:bound+=t[child][_index(assignment,p)]
                    expected.append(bound)
                if val!=max(expected):return False
        z=tuple(_nat(v,0,n-1) for v in islice(iter(result.vertices),n+1));chosen=set(z)
        return len(z)==len(chosen) and len(z)<=n and all(int(v) not in chosen for u in chosen for v in graph.indices[graph.indptr[u]:graph.indptr[u+1]]) and sum(a[u] for u in z)==result.value==sum(t[i][0] for i in r)
    except (ValueError,TypeError,IndexError,MemoryError,KeyError):return False
