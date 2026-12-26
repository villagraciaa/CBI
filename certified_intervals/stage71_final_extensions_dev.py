"""DEV79 bounded exact hybrid routing, graph reductions, temporal/hypergraph
reachability and implicit thermal dynamics. No hardware certification.
"""
from __future__ import annotations
from ._gpu_lexsort_dev import integer_lexsort
from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from heapq import heapify, heappop, heappush
from itertools import islice, groupby
from math import comb
from .combinatorial_dev import _CAP, _nat, _guard
from .advanced_quantum_dev import _collective, _same
from .stage71_optimization_dev import _matrix, _int64, HamiltonianTourDEVResult, verify_hamiltonian_tour_dev
from .stage71_recovery_dev import decomposed_treewidth_dev, verify_decomposed_treewidth_dev
from .stage71_acceleration_dev import TreewidthDEVResult
from .graph_theory_dev import GraphCSRDEV
from .external_graph_dev import TemporalReachabilityDEVResult
from .stage71_hybrid_extensions_dev import _rational, ConservativeHeatStepDEVResult


def hybrid_hamiltonian_tour_dev(cost, *, comm=None, backend='cpu', gpu_device=None,
                                tile_states=256, max_workspace_bytes=_CAP, max_work=100_000_000):
    """Rank-owned adjacent layers; vectorized exact int64 transition proposals.
    Host min reduction and object alltoall; independent serial CPU optimum check.
    No fallback from explicit GPU. Logical admission includes worst-case skew.
    """
    from contextlib import nullcontext
    rank=0 if comm is None else comm.Get_rank(); P=1 if comm is None else comm.Get_size()
    def admit():
        a=_matrix(cost,max_workspace_bytes,max_n=22); n=len(a); tile=_nat(tile_states,1,65536)
        if not n:raise ValueError('empty cost matrix')
        if n*max(abs(x) for row in a for x in row)>=1<<60:raise OverflowError('int64 tour bound')
        m=n-1; peak=max((comb(m,k)*k for k in range(1,m+1)),default=1)
        if (1<<m)*max(1,m*m)>_nat(max_work,1):raise ValueError('tour work limit')
        _guard(max_workspace_bytes,65536+128*n*n+(4*P+8)*peak*(256+48*n)+min(peak,tile)*(512+192*n)+512*P)
        return a,n,tile
    a,n,tile=_collective(comm,admit); _same(comm,(a,tile,backend,max_work,max_workspace_bytes))
    def init():
        if backend=='cpu':
            import numpy as xp
            return xp,nullcontext()
        if backend!='gpu':raise ValueError('backend must be cpu or gpu')
        import cupy as xp
        return xp,xp.cuda.Device() if gpu_device is None else xp.cuda.Device(_nat(gpu_device))
    xp,device=_collective(comm,init)
    if n==1:return HamiltonianTourDEVResult(0,(0,0))
    full=(1<<(n-1))-1
    def owner(mask,j):return (mask*2654435761+j*2246822519)%P
    with device:
        A,cols,powers=_collective(comm,lambda:(xp.asarray(a,dtype=xp.int64),xp.arange(1,n,dtype=xp.int64),1<<xp.arange(n-1,dtype=xp.int64)))
        dp={(1<<(j-1),j):(a[0][j],(j,)) for j in range(1,n) if owner(1<<(j-1),j)==rank}
        for _ in range(1,n-1):
            def propose():
                out=[{} for _ in range(P)]; it=iter(dp.items())
                while True:
                    rows=list(islice(it,tile))
                    if not rows:break
                    masks=xp.asarray([key[0] for key,_ in rows],dtype=xp.int64)
                    ends=xp.asarray([key[1] for key,_ in rows],dtype=xp.int64)
                    vals=xp.asarray([val[0] for _,val in rows],dtype=xp.int64)
                    ri,ci=xp.nonzero((masks[:,None]&powers[None,:])==0)
                    target=masks[ri]|powers[ci]; end=cols[ci]; scores=vals[ri]+A[ends[ri],end]
                    # Keep exact minimum per target within tile, ties by input row.
                    perm=integer_lexsort(xp,(ri,scores,end,target)); keys=target[perm]*n+end[perm]
                    keep=xp.empty(keys.size,dtype=xp.bool_)
                    if keys.size:
                        keep[0]=True;keep[1:]=keys[1:]!=keys[:-1]
                    ix=perm[keep]
                    for t,j,v,src in zip(target[ix].tolist(),end[ix].tolist(),scores[ix].tolist(),ri[ix].tolist()):
                        key=(t,j); cand=(v,rows[src][1][1]+(j,)); b=out[owner(t,j)]
                        if key not in b or cand<b[key]:b[key]=cand
                return out
            out=_collective(comm,propose)
            incoming=out if comm is None else comm.alltoall(out) if hasattr(comm,'alltoall') else [x[rank] for x in comm.allgather(out)]
            def merge():
                r={}
                for b in incoming:
                    for key,cand in b.items():
                        if key not in r or cand<r[key]:r[key]=cand
                return r
            dp=_collective(comm,merge)
        best=min(((v+a[j][0],path) for (_,j),(v,path) in dp.items()),default=None)
    parts=[best] if comm is None else comm.allgather(best); val,path=min(x for x in parts if x is not None)
    result=HamiltonianTourDEVResult(val,(0,*path,0))
    ok=_collective(comm,lambda:verify_hamiltonian_tour_dev(a,result,max_workspace_bytes=max_workspace_bytes,max_work=max_work) if rank==0 else True)
    if not (ok if comm is None else all(comm.allgather(ok))):raise ArithmeticError('hybrid tour verification failed')
    return result


@dataclass(frozen=True,slots=True)
class ReducedTreewidthDEVResult:
    width:int
    order:tuple
    reduced_vertices:int
    core_width:int


def _reduce_graph(g,cap,work):
    if not isinstance(g,GraphCSRDEV) or g.directed:raise ValueError('undirected CSR required')
    n=_nat(g.n,0,1_000_000); arcs=len(g.indices); base=65536+640*n+320*arcs
    _guard(cap,base)
    if 8*n+4*arcs>work:raise ValueError('reduction work admission')
    adj=[set(int(j) for j in g.indices[g.indptr[i]:g.indptr[i+1]]) for i in range(n)]
    active=bytearray([1])*n; heap=[(len(a),i) for i,a in enumerate(adj)];heapify(heap);o=[];width=0
    while heap:
        d,u=heappop(heap)
        if not active[u] or d!=len(adj[u]):continue
        if d>2:break
        # Minimum degree 2 in residual graph proves a cycle. Suppression is a minor.
        nbr=tuple(adj[u]);width=max(width,d);o.append(u);active[u]=0
        for v in nbr:adj[v].remove(u)
        if d==2:
            x,y=nbr;adj[x].add(y);adj[y].add(x)
        adj[u].clear()
        for v in nbr:heappush(heap,(len(adj[v]),v))
    verts=tuple(i for i in range(n) if active[i]);mapping={v:i for i,v in enumerate(verts)}
    m=sum(len(adj[v]) for v in verts)//2
    left=cap-base;_guard(left,32768+640*len(verts)+320*m)
    core=GraphCSRDEV(len(verts),((mapping[u],mapping[v]) for u in verts for v in sorted(adj[u]) if u<v),edge_count=m,directed=False,max_workspace_bytes=left)
    return tuple(o),width,verts,core,left,work-(8*n+4*arcs)


def reduced_treewidth_dev(graph,*,max_block_vertices=22,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Exact leaf and degree-two suppression before block decomposition.
    Reduction order is deterministic; not a general FPT treewidth solver.
    """
    o,w,vs,g,cap,work=_reduce_graph(graph,_nat(max_workspace_bytes,1),_nat(max_work,1))
    r=decomposed_treewidth_dev(g,max_block_vertices=max_block_vertices,max_workspace_bytes=cap,max_work=max(1,work))
    return ReducedTreewidthDEVResult(max(w,r.width),o+tuple(vs[i] for i in r.order),len(o),r.width)


def verify_reduced_treewidth_dev(graph,result,*,max_block_vertices=22,max_workspace_bytes=_CAP,max_work=100_000_000):
    try:
        if not isinstance(result,ReducedTreewidthDEVResult):return False
        o,w,vs,g,cap,work=_reduce_graph(graph,_nat(max_workspace_bytes,1),_nat(max_work,1));idx={v:i for i,v in enumerate(vs)}
        if result.reduced_vertices!=len(o) or result.order[:len(o)]!=o or len(result.order)!=graph.n:return False
        core=TreewidthDEVResult(result.core_width,tuple(idx[v] for v in result.order[len(o):]))
        return result.width==max(w,core.width) and verify_decomposed_treewidth_dev(g,core,max_block_vertices=max_block_vertices,max_workspace_bytes=cap,max_work=max(1,work))
    except (ValueError,TypeError,IndexError,KeyError,MemoryError):return False


def temporal_contact_closure_dev(n,events,source,start=0,*,event_count,max_epoch_events=100000,max_workspace_bytes=_CAP,max_events=10_000_000):
    """Sorted contacts, departure <= arrival. Close zero-duration reachability
    within equal-departure epoch before relaxing positive-duration events.
    Streaming O(n+largest epoch) logical storage; waiting allowed.
    """
    n=_nat(n,1,1_000_000);m=_nat(event_count,0,_nat(max_events));s=_nat(source,0,n-1);t0=_int64(start);bound=_nat(max_epoch_events,1,10_000_000)
    _guard(max_workspace_bytes,65536+384*n+384*min(m,bound));arr=[None]*n;pred=[None]*n;arr[s]=t0
    def records():
        last=None;it=iter(events)
        for i in range(m):
            try:u,v,d,a=next(it)
            except StopIteration as exc:raise ValueError('too few events') from exc
            u=_nat(u,0,n-1);v=_nat(v,0,n-1);d=_int64(d);a=_int64(a)
            if u==v or d>a or last is not None and d<last:raise ValueError('invalid contact or ordering')
            last=d;yield d,u,v,a,i
        sentinel=object()
        if next(it,sentinel) is not sentinel:raise ValueError('too many events')
    for d,group in groupby(records(),lambda x:x[0]):
        zero=defaultdict(list);positive=[];count=0
        for _,u,v,a,i in group:
            count+=1
            if count>bound:raise ValueError('epoch event limit')
            if a==d:zero[u].append((v,i))
            else:positive.append((u,v,a,i))
        queue=deque(u for u in zero if arr[u] is not None and arr[u]<=d)
        while queue:
            u=queue.popleft()
            for v,i in zero.get(u,()):
                if arr[v] is None or d<arr[v]:arr[v]=d;pred[v]=i;queue.append(v)
        for u,v,a,i in positive:
            if arr[u] is not None and arr[u]<=d and (arr[v] is None or a<arr[v]):arr[v]=a;pred[v]=i
    return TemporalReachabilityDEVResult(s,t0,tuple(arr),tuple(pred))


@dataclass(frozen=True,slots=True)
class HypergraphClosureDEVResult:
    reachable:tuple
    activation:tuple
    predecessor:tuple


def directed_hypergraph_closure_dev(n,hyperedges,seeds,*,edge_count,max_incidence=1_000_000,max_workspace_bytes=_CAP):
    """Least Horn closure: each hyperedge (tail,head) fires when all tail
    vertices are reachable. Empty tails are facts. Incidence-linear work.
    """
    n=_nat(n,0,1_000_000);m=_nat(edge_count,0,1_000_000);bound=_nat(max_incidence,0,10_000_000)
    _guard(max_workspace_bytes,65536+384*n+384*m+128*bound)
    def vertices(x):
        out=set()
        for i,v in enumerate(x):
            if i>=n:raise ValueError('duplicate or overlong vertex list')
            v=_nat(v,0,n-1)
            if v in out:raise ValueError('duplicate vertex')
            out.add(v)
        return tuple(sorted(out))
    seen=bytearray(n);pred=[None]*n;order=[];q=deque();tails=[[] for _ in range(n)];heads=[];remaining=[];total=0
    def add(v,i):
        if not seen[v]:seen[v]=1;pred[v]=i;order.append(v);q.append(v)
    for v in vertices(seeds):add(v,None)
    it=iter(hyperedges)
    for i in range(m):
        try:a,b=next(it)
        except StopIteration as exc:raise ValueError('too few hyperedges') from exc
        a=vertices(a);b=vertices(b);total+=len(a)+len(b)
        if total>bound:raise ValueError('hypergraph incidence limit')
        heads.append(b);remaining.append(len(a))
        for v in a:tails[v].append(i)
        if not a:
            for v in b:add(v,i)
    sentinel=object()
    if next(it,sentinel) is not sentinel:raise ValueError('too many hyperedges')
    while q:
        u=q.popleft()
        for i in tails[u]:
            remaining[i]-=1
            if remaining[i]==0:
                for v in heads[i]:add(v,i)
    return HypergraphClosureDEVResult(tuple(i for i in range(n) if seen[i]),tuple(order),tuple(pred))


def implicit_heat_step_dev(temperature,capacity,conductance,dt,*,left=None,right=None,max_cells=100000,max_rational_bits=4096,max_workspace_bytes=_CAP):
    """Exact backward Euler for fixed nonnegative conductances. Strictly
    diagonally dominant M-matrix, positivity and max principle for any dt>=0.
    Bounded rational Thomas elimination and independent exact residual checks.
    """
    n=_nat(len(temperature),1,_nat(max_cells,1,100000));bits=_nat(max_rational_bits,256,16384)
    _guard(max_workspace_bytes,65536+n*(4096+32*((bits+7)//8)))
    def vec(x,k):
        v=tuple(_rational(t) for t in islice(iter(x),k+1))
        if len(v)!=k:raise ValueError('vector length')
        return v
    t=vec(temperature,n);c=vec(capacity,n);g=list(vec(conductance,n+1));h=_rational(dt)
    l=None if left is None else _rational(left);r=None if right is None else _rational(right)
    if h<0 or min(t)<0 or min(c)<=0 or min(g)<0 or (l is not None and l<0) or (r is not None and r<0):raise ValueError('invalid heat data')
    if l is None:g[0]=Fraction(0)
    if r is None:g[-1]=Fraction(0)
    def checked(x):
        if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>bits:raise ValueError('rational bit limit')
        return x
    f=[checked(h*x) for x in g];diag=[];rhs=[]
    for i in range(n):
        d=checked(c[i]+f[i]+f[i+1]);b=checked(c[i]*t[i]+(f[0]*l if i==0 and l is not None else 0)+(f[-1]*r if i==n-1 and r is not None else 0))
        if i:
            q=checked(f[i]/diag[-1]);d=checked(d-q*f[i]);b=checked(b+q*rhs[-1])
        if d<=0:raise ArithmeticError('nonpositive Thomas pivot')
        diag.append(d);rhs.append(b)
    u=[Fraction(0)]*n
    for i in range(n-1,-1,-1):u[i]=checked((rhs[i]+(f[i+1]*u[i+1] if i+1<n else 0))/diag[i])
    lo=min((*t,*(() if l is None else (l,)),*(() if r is None else (r,))));hi=max((*t,*(() if l is None else (l,)),*(() if r is None else (r,))))
    e0=e1=Fraction(0)
    for i in range(n):
        a=u[i-1] if i else (u[i] if l is None else l);b=u[i+1] if i+1<n else (u[i] if r is None else r)
        if not lo<=u[i]<=hi or c[i]*(u[i]-t[i])!=f[i]*(a-u[i])+f[i+1]*(b-u[i]):raise ArithmeticError('implicit heat residual or maximum principle')
        e0=checked(e0+c[i]*t[i]);e1=checked(e1+c[i]*u[i])
    net=checked((f[0]*(l-u[0]) if l is not None else Fraction(0))+(f[-1]*(r-u[-1]) if r is not None else Fraction(0)))
    if e1-e0!=net:raise ArithmeticError('implicit heat energy balance')
    return ConservativeHeatStepDEVResult(tuple(u),e0,e1,net)


def hybrid_wide_knapsack_dev(weights,values,capacity,*,comm=None,backend='cpu',gpu_device=None,max_workspace_bytes=_CAP,max_work=100_000_000,max_word_work=100_000_000):
    """Rank-local vector DP with multiword uint64 witnesses, <=4096 items.
    Snapshot shifted slices before updates. Root independently replays scalar
    exact optimum. Host-staged object alltoall; no GPU fallback.
    """
    from contextlib import nullcontext
    from .stage71_optimization_dev import KnapsackDEVResult,verify_knapsack_dev
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def admit():
        n=_nat(len(weights),0,4096);C=_nat(capacity,0,100_000_000);L=max(1,(n+63)//64)
        w=tuple(_nat(x,0,2**63-1) for x in islice(iter(weights),n+1));v=tuple(_int64(x) for x in islice(iter(values),n+1))
        if len(w)!=n or len(v)!=n:raise ValueError('length mismatch')
        if sum(max(0,x) for x in v)>2**63-1:raise OverflowError('objective overflow')
        if n*(C+1)>_nat(max_work,1) or n*(C+1)*L>_nat(max_word_work,1):raise ValueError('word work admission')
        h=(C+P)//P;length=max(0,min(h,C+1-rank*h));factor=1 if comm is None or hasattr(comm,'alltoall') else P
        _guard(max_workspace_bytes,65536+512*n+512*P+(256+256*factor)*h*(L+1))
        return w,v,C,h,length,L
    w,v,C,h,length,L=_collective(comm,admit);_same(comm,(w,v,C,backend,max_workspace_bytes,max_work,max_word_work))
    def init():
        if backend=='cpu':
            import numpy as xp
            return xp,nullcontext()
        if backend!='gpu':raise ValueError('backend must be cpu or gpu')
        import cupy as xp
        return xp,xp.cuda.Device() if gpu_device is None else xp.cuda.Device(_nat(gpu_device))
    xp,device=_collective(comm,init);start=rank*h
    with device:
        score,mask=_collective(comm,lambda:(xp.zeros(length,dtype=xp.int64),xp.zeros((length,L),dtype=xp.uint64)))
        for i,(wi,vi) in enumerate(zip(w,v)):
            if wi>C or vi<=0:continue
            def pack():
                out=[None]*P;l=start+wi;r=min(start+length+wi,C+1)
                if r>l:
                    for dest in range(l//h,(r-1)//h+1):
                        a=max(l,dest*h);b=min(r,(dest+1)*h);sl=slice(a-l,b-l)
                        out[dest]=(a-dest*h,score[sl].tolist(),mask[sl].tolist())
                return out
            out=_collective(comm,pack)
            incoming=out if comm is None else comm.alltoall(out) if hasattr(comm,'alltoall') else [x[rank] for x in comm.allgather(out)]
            def merge():
                for packet in incoming:
                    if packet is None:continue
                    off,s,m=packet;sl=slice(off,off+len(s));cand=xp.asarray(s,dtype=xp.int64)+vi;cm=xp.asarray(m,dtype=xp.uint64);cm[:,i//64]|=xp.uint64(1<<(i%64));take=cand>score[sl]
                    score[sl]=xp.where(take,cand,score[sl]);mask[sl]=xp.where(take[:,None],cm,mask[sl])
                if backend=='gpu':xp.cuda.get_current_stream().synchronize()
            _collective(comm,merge)
        owner=C//h;value=_collective(comm,lambda:(int(score[C-start]),mask[C-start].tolist()) if rank==owner else None)
    value=value if comm is None else comm.allgather(value)[owner]
    result=KnapsackDEVResult(value[0],tuple(i for i in range(len(w)) if value[1][i//64]>>(i%64)&1))
    ok=_collective(comm,lambda:verify_knapsack_dev(w,v,C,result,max_workspace_bytes=max_workspace_bytes,max_work=max_work) if rank==0 else True)
    if not (ok if comm is None else all(comm.allgather(ok))):raise ArithmeticError('wide knapsack verification failed')
    return result


def distributed_shannon_counts_dev(local_counts,*,comm=None,bits=128,max_categories=100000,max_count_bits=4096,max_workspace_bytes=_CAP):
    """Shannon entropy of disjoint category shards. Each rank supplies
    (category_id,count) records owned by category_id % P. Sparse categories;
    duplicates rejected. Scalar totals and interval endpoints only exchanged.
    Exact count normalization; no statistical uncertainty claim.
    """
    from .core import Interval
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def admit():
        b=_nat(bits,1,4096);m=_nat(max_categories,1,1_000_000);eb=_nat(max_count_bits,1,65536)
        _guard(max_workspace_bytes,65536+512*P+m*(192+(eb+7)//8)+64*(b+eb))
        return b,m,eb
    b,m,eb=_collective(comm,admit);_same(comm,(b,m,eb,max_workspace_bytes))
    def ingest():
        a={}
        for i,(key,v) in enumerate(local_counts):
            if i>=m:raise ValueError('category cap')
            key=_nat(key,0,2**63-1);v=_nat(v)
            if key%P!=rank or key in a or v.bit_length()>eb:raise ValueError('category owner, duplicate or count cap')
            a[key]=v
        return a,sum(a.values())
    a,Nlocal=_collective(comm,ingest);p=(len(a),Nlocal);parts=[p] if comm is None else comm.allgather(p)
    N=sum(x[1] for x in parts)
    if not N or sum(x[0] for x in parts)>m:raise ValueError('global category cap or zero total')
    def local():
        out=Interval.point(0,b)
        for c in a.values():
            if c:out+=Interval.point(Fraction(c,N),b)*Interval.point(Fraction(N,c),b).log2()
        return out.lo,out.hi
    p=_collective(comm,local);parts=[p] if comm is None else comm.allgather(p)
    return Interval(max(0,sum(x[0] for x in parts)),sum(x[1] for x in parts),b)
