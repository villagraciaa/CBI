"""DEV78 external sort, bounded graph ingestion and exact temporal reachability."""
from __future__ import annotations
from array import array
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from pathlib import Path
import heapq,struct
from dataclasses import dataclass
from itertools import islice
from .graph_theory_dev import GraphCSRDEV,_int,_readonly,_admit
from .combinatorial_dev import _nat,_guard,_CAP

_RECORD=struct.Struct('<QQq')


def _records(f):
    while True:
        b=f.read(_RECORD.size)
        if not b:return
        if len(b)!=_RECORD.size:raise ValueError('truncated external graph run')
        yield _RECORD.unpack(b)


def graph_from_edges_external_dev(n,edges,*,edge_count,directed=True,chunk_arcs=65536,fan_in=32,max_run_files=65536,max_disk_bytes=4_000_000_000,max_workspace_bytes=_CAP,temp_directory=None):
    """Sort fixed-width runs, bounded fan-in merge, construct canonical CSR.
    Reject loops/duplicates and count mismatch. Scratch runs removed on exit.
    Final CSR remains resident. Disk/RSS estimates exclude filesystem metadata,
    Python allocator overhead and caller storage. No MPI or GPU claim.
    """
    n=_nat(n,0,2**63-1);m=_nat(edge_count,0,2**62-1)
    if not isinstance(directed,bool):raise TypeError('directed flag must be bool')
    a=m if directed else 2*m;chunk=_nat(chunk_arcs,2,1_000_000);fan=_nat(fan_in,2,128);runs=(a+chunk-1)//chunk if directed or chunk%2==0 else (a+chunk-2)//(chunk-1)
    # Undirected append occurs twice; round the effective run size down to even.
    if not directed:chunk-=chunk%2;runs=(a+chunk-1)//chunk
    if runs>_nat(max_run_files,1,1_000_000):raise ValueError('external run count limit')
    if 2*a*_RECORD.size>_nat(max_disk_bytes,1):raise ValueError('external disk scratch admission exceeded')
    code='I' if max(n,a)<=2**32-1 else 'Q';w=4 if code=='I' else 8
    if array('I').itemsize!=4 or array('Q').itemsize!=8 or array('q').itemsize!=8:raise RuntimeError('unsupported integer sizes')
    payload=w*(n+1)+(w+8)*a
    _admit(max_workspace_bytes,65536+4*payload+320*min(a,chunk)+16384*fan+512*max(1,runs))
    with TemporaryDirectory(prefix='cbi-graph-sort-',dir=temp_directory) as d:
        root=Path(d);paths=[];batch=[];it=iter(edges);serial=0
        def flush():
            nonlocal serial
            if not batch:return
            batch.sort();p=root/f'run-{serial:08d}';serial+=1
            with p.open('wb') as f:
                for row in batch:f.write(_RECORD.pack(*row))
            paths.append(p);batch.clear()
        for _ in range(m):
            try:e=next(it)
            except StopIteration as exc:raise ValueError('too few edges') from exc
            if len(e) not in (2,3):raise ValueError('edge must have two or three entries')
            u,v=_int(e[0]),_int(e[1]);q=1 if len(e)==2 else _int(e[2])
            if not 0<=u<n or not 0<=v<n or u==v or not -2**63<=q<2**63:raise ValueError('invalid arc')
            batch.append((u,v,q))
            if not directed:batch.append((v,u,q))
            if len(batch)>=chunk:flush()
        sentinel=object()
        if next(it,sentinel) is not sentinel:raise ValueError('too many edges')
        flush()
        def merged(group,stack):return heapq.merge(*(_records(stack.enter_context(p.open('rb'))) for p in group))
        while len(paths)>fan:
            next_paths=[]
            for start in range(0,len(paths),fan):
                group=paths[start:start+fan]
                if len(group)==1:next_paths.extend(group);continue
                p=root/f'run-{serial:08d}';serial+=1
                with ExitStack() as stack,p.open('wb') as out:
                    for row in merged(group,stack):out.write(_RECORD.pack(*row))
                for old in group:old.unlink()
                next_paths.append(p)
            paths=next_paths
        ptr=array(code,[0])*(n+1);dst=array(code);weights=array('q');last=None
        with ExitStack() as stack:
            for u,v,q in merged(paths,stack):
                if last==(u,v):raise ValueError('duplicate arc')
                if last is not None and (u,v)<last:raise ValueError('unsorted external run')
                last=(u,v);ptr[u+1]+=1;dst.append(v);weights.append(q)
        if len(dst)!=a:raise ValueError('external run record count mismatch')
        for u in range(n):ptr[u+1]+=ptr[u]
        g=GraphCSRDEV.__new__(GraphCSRDEV);g.n=n;g.directed=directed;g.max_workspace_bytes=_int(max_workspace_bytes)
        g.indptr=_readonly(ptr);g.indices=_readonly(dst);g.weights=_readonly(weights);g._sealed=True
        return g


@dataclass(frozen=True,slots=True)
class TemporalReachabilityDEVResult:
    source:int
    start:int
    arrival:tuple
    predecessor_event:tuple


def temporal_reachability_dev(n,events,source,start=0,*,event_count,max_workspace_bytes=_CAP,max_events=10_000_000):
    """Exact earliest arrival from a single source with waiting allowed.
    Events (u,v,departure,arrival) sorted by nondecreasing departure, strict
    arrival>departure; int64 times. Streaming O(n) labels and O(m) time.
    Predecessor event IDs witness optimal labels; no event-list retention.
    """
    n=_nat(n,1,1_000_000);m=_nat(event_count,0,_nat(max_events,0));s=_nat(source,0,n-1);t0=_int(start)
    if not -2**63<=t0<2**63:raise ValueError('start outside int64')
    _guard(max_workspace_bytes,32768+256*n);arrival=[None]*n;pred=[None]*n;arrival[s]=t0;last=None;it=iter(events)
    for i in range(m):
        try:u,v,d,a=next(it)
        except StopIteration as exc:raise ValueError('too few events') from exc
        u=_nat(u,0,n-1);v=_nat(v,0,n-1);d=_int(d);a=_int(a)
        if u==v or not -2**63<=d<a<2**63 or (last is not None and d<last):raise ValueError('invalid temporal event or order')
        last=d
        if arrival[u] is not None and arrival[u]<=d and (arrival[v] is None or a<arrival[v]):arrival[v]=a;pred[v]=i
    sentinel=object()
    if next(it,sentinel) is not sentinel:raise ValueError('too many events')
    return TemporalReachabilityDEVResult(s,t0,tuple(arrival),tuple(pred))
