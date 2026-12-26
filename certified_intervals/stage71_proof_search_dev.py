"""Stage 71 DEV75: bounded exact conflict learning, assignment and flow proofs.
Logical workspace estimates exclude Python allocator and caller storage.
MPI source paths are not runtime-certified.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import islice
from operator import index
from .combinatorial_dev import CNFDEV, _nat, _guard, _bits, verify_sat_assignment_dev
from .sharded_search_dev import _CAP
from .stage71_paged_cnf_dev import _new_clause_db
from .advanced_quantum_dev import _collective, _same
from .stage71_optimization_dev import AssignmentDEVResult, _int64, verify_distributed_assignment_dev

@dataclass(frozen=True,slots=True)
class CDCLDEVResult:
    status:str
    assignment:int|None
    proof:tuple
    clause_visits:int

class _Limit(Exception):pass

def _rup(db,cl,n,tick,*,use_frontier=True):
    # Assume negation of the candidate clause, then unit propagate independently.
    p,q=cl
    if p&q:return True
    t,f=q,p
    while True:
        changed=False
        rows=db.rup_rows(lambda:(t,f)) if use_frontier and getattr(db,"frontier",None) is not None else db
        for row in rows:
            tick()
            if row is None:continue
            a,b=row
            if a&b or a&t or b&f:continue
            x=(a|b)&~(t|f)
            if not x:return True
            if not x&(x-1):
                if a&x:t|=x
                else:f|=x
                changed=True
        if not changed:return False

def verify_cdcl_dev(cnf,result,*,max_clause_visits=100_000_000,max_learned=100_000,max_workspace_bytes=_CAP):
    if not isinstance(cnf,CNFDEV) or not isinstance(result,CDCLDEVResult):return False
    if result.status=='SAT':
        try:return verify_sat_assignment_dev(cnf,result.assignment)
        except (TypeError,ValueError):return False
    if result.status!='UNSAT' or result.assignment is not None:return False
    try:
        k=_nat(len(result.proof),1,_nat(max_learned,1));limit=_nat(max_clause_visits,1)
        _guard(max_workspace_bytes,cnf.logical_bytes+16384+256*cnf.n+k*(256+4*((cnf.n+7)//8)))
        db=_new_clause_db(cnf);visits=0;mask=(1<<cnf.n)-1
        def tick():
            nonlocal visits
            visits+=1
            if visits>limit:raise _Limit
        for i,cl in enumerate(result.proof):
            p,q=cl;p=_nat(p,0,mask);q=_nat(q,0,mask)
            if p&q or (not (p|q) and i!=k-1) or not _rup(db,(p,q),cnf.n,tick,use_frontier=False):return False
            db.append((p,q))
        return db[-1]==(0,0)
    except (TypeError,ValueError,MemoryError,_Limit):return False

def solve_cdcl_dev(cnf,*,max_clause_visits=10_000_000,max_learned=10000,max_workspace_bytes=_CAP):
    """First-UIP resolution learning and nonchronological backjump; full scans,
    deterministic lowest-free-variable branching. RUP additions, no deletion.
    LIMIT is not a certificate. SAT witness checked separately.
    """
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    n=cnf.n;limit=_nat(max_clause_visits,1);k=_nat(max_learned,1)
    _guard(max_workspace_bytes,cnf.logical_bytes+16384+256*n+k*(256+4*((n+7)//8)))
    db=list(cnf.clauses);proof=[];trail=[];levels=[0]*n;reason=[None]*n
    t=f=0;level=0;visits=0;full=(1<<n)-1
    def assign(bit,positive,why):
        nonlocal t,f
        j=bit.bit_length()-1;levels[j]=level;reason[j]=why;trail.append(bit)
        if positive:t|=bit
        else:f|=bit
    def backjump(target):
        nonlocal t,f,level
        while trail and levels[trail[-1].bit_length()-1]>target:
            bit=trail.pop();j=bit.bit_length()-1;t&=~bit;f&=~bit;levels[j]=0;reason[j]=None
        level=target
    def learn(cl):
        if len(proof)>=k:raise _Limit
        proof.append(cl);db.append(cl)
    try:
        while True:
            conflict=None
            while True:
                changed=False
                for ci,(p,q) in enumerate(db):
                    visits+=1
                    if visits>limit:raise _Limit
                    if p&q or p&t or q&f:continue
                    x=(p|q)&~(t|f)
                    if not x:conflict=ci;break
                    if not x&(x-1):assign(x,bool(p&x),ci);changed=True
                if conflict is not None or not changed:break
            if conflict is not None:
                if level==0:
                    learn((0,0));return CDCLDEVResult('UNSAT',None,tuple(proof),visits)
                p,q=db[conflict]
                current=sum(1<<j for j in _bits(p|q) if levels[j]==level)
                # Resolve most recent current-level implied literal until one remains.
                for bit in reversed(trail):
                    if not current&(current-1):break
                    if not current&bit:continue
                    ci=reason[bit.bit_length()-1]
                    if ci is None:raise RuntimeError('invalid conflict implication graph')
                    a,b=db[ci];p=(p|a)&~bit;q=(q|b)&~bit
                    if p&q:raise RuntimeError('tautological conflict resolvent')
                    current=sum(1<<j for j in _bits(p|q) if levels[j]==level)
                if not current:raise RuntimeError('missing asserting literal')
                target=max((levels[j] for j in _bits((p|q)&~current)),default=0)
                learn((p,q));backjump(target);continue
            free=full&~(t|f)
            if not free:return CDCLDEVResult('SAT',t,tuple(proof),visits)
            level+=1;assign(free&-free,True,None)
    except _Limit:return CDCLDEVResult('LIMIT',None,tuple(proof),visits)


def distributed_assignment_dev(n,local_rows,*,comm=None,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Owner-local Hungarian search. One active row exchanged per augmentation
    step; potentials and O(n) search state replicated, no global matrix gather.
    """
    rank=0 if comm is None else comm.Get_rank();size=1 if comm is None else comm.Get_size()
    gather=lambda x:[x] if comm is None else comm.allgather(x)
    def admission():
        N=_nat(n,0,4096);limit=_nat(max_work,1);k=_nat(len(local_rows),0,N)
        _guard(max_workspace_bytes,16384+128*k*N+2048*N+128*size)
        if N**3>limit:raise ValueError('assignment work admission exceeded')
        rows={}
        for i,row in islice(iter(local_rows),k+1):
            i=_nat(i,0,N-1);a=tuple(_int64(x) for x in islice(iter(row),N+1))
            if i%size!=rank or i in rows or len(a)!=N:raise ValueError('invalid owner row')
            rows[i]=a
        if len(rows)!=k or k!=len(range(rank,N,size)):raise ValueError('incomplete owner rows')
        return N,rows
    N,rows=_collective(comm,admission);_same(comm,N)
    u=[0]*(N+1);v=[0]*(N+1);p=[0]*(N+1);way=[0]*(N+1)
    for i in range(1,N+1):
        p[0]=i;j0=0;used=bytearray(N+1);d=[None]*(N+1)
        while True:
            used[j0]=1;i0=p[j0];owner=(i0-1)%size
            # A single row, not all rows. bcast in real MPI, allgather fallback for simulators.
            if comm is not None and hasattr(comm,'bcast'):
                row=comm.bcast(rows.get(i0-1),root=owner)
            else:row=gather(rows.get(i0-1))[owner]
            delta=None;j1=0
            for j in range(1,N+1):
                if used[j]:continue
                x=row[j-1]-u[i0]-v[j]
                if d[j] is None or x<d[j]:d[j]=x;way[j]=j0
                if delta is None or d[j]<delta:delta=d[j];j1=j
            for j in range(N+1):
                if used[j]:u[p[j]]+=delta;v[j]-=delta
                elif d[j] is not None:d[j]-=delta
            j0=j1
            if not p[j0]:break
        while j0:
            j1=way[j0];p[j0]=p[j1];j0=j1
    cols=[0]*N
    for j in range(1,N+1):cols[p[j]-1]=j-1
    cost=sum(gather(sum(a[cols[i]] for i,a in rows.items())))
    return AssignmentDEVResult(tuple(cols),cost,tuple(u[1:]),tuple(v[1:]))


def verify_flow_infeasible_cut_dev(n,edges,source,sink,demand,cut,*,max_workspace_bytes=_CAP):
    """A directed s-t cut of capacity strictly less than demand proves infeasibility."""
    from .stage71_optimization_dev import _flow_input
    N,a,s,t,d=_flow_input(n,edges,source,sink,demand,max_workspace_bytes)
    try:
        c=_nat(cut,0,(1<<N)-1)
        return bool(c>>s&1) and not (c>>t&1) and sum(k for u,v,k,_ in a if c>>u&1 and not c>>v&1)<d
    except (TypeError,ValueError):return False


def verify_elimination_width_dev(graph,order,width,*,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Verify an elimination ordering's induced width (treewidth upper bound only)."""
    from .graph_theory_dev import GraphCSRDEV
    if not isinstance(graph,GraphCSRDEV) or graph.directed:raise ValueError('undirected graph required')
    n=_nat(graph.n,0,4096);w=_nat(width,0);limit=_nat(max_work,1)
    _guard(max_workspace_bytes,16384+n*(256+4*((n+7)//8)))
    o=tuple(_nat(x,0,n-1) for x in islice(iter(order),n+1))
    if len(o)!=n or len(set(o))!=n:return False
    a=[sum(1<<int(j) for j in graph.indices[graph.indptr[i]:graph.indptr[i+1]]) for i in range(n)]
    live=(1<<n)-1;work=0
    for v in o:
        live&=~(1<<v);s=a[v]&live;k=s.bit_count()
        if k>w:return False
        work+=k
        if work>limit:return False
        for j in _bits(s):a[j]|=s&~(1<<j)
    return True


def flow_infeasibility_cut_dev(n,edges,source,sink,demand,*,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Bounded Edmonds-Karp feasibility search. Return a strict cut or None if
    demand is feasible. Work limit raises; it never returns a false certificate.
    """
    from collections import deque
    from .stage71_optimization_dev import _flow_input
    N,a,s,t,d=_flow_input(n,edges,source,sink,demand,max_workspace_bytes)
    limit=_nat(max_work,1);adj=[[] for _ in range(N)];res=[]
    for u,v,k,_ in a:
        i=len(res);res.extend([k,0]);adj[u].append((v,i));adj[v].append((u,i+1))
    sent=work=0
    while sent<d:
        prev={s:None};queue=deque([s])
        while queue and t not in prev:
            u=queue.popleft()
            for v,i in adj[u]:
                work+=1
                if work>limit:raise ValueError('flow work limit exceeded')
                if res[i] and v not in prev:prev[v]=(u,i);queue.append(v)
        if t not in prev:return sum(1<<u for u in prev)
        v=t;delta=d-sent
        while v!=s:
            u,i=prev[v];delta=min(delta,res[i]);v=u
        v=t
        while v!=s:
            u,i=prev[v];res[i]-=delta;res[i^1]+=delta;v=u
        sent+=delta
    return None


def min_degree_elimination_dev(graph,*,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Deterministic min-degree elimination, returns an upper-bound witness."""
    from .graph_theory_dev import GraphCSRDEV
    if not isinstance(graph,GraphCSRDEV) or graph.directed:raise ValueError('undirected graph required')
    n=_nat(graph.n,0,4096);limit=_nat(max_work,1)
    _guard(max_workspace_bytes,16384+n*(256+4*((n+7)//8)))
    a=[sum(1<<int(j) for j in graph.indices[graph.indptr[i]:graph.indptr[i+1]]) for i in range(n)]
    live=(1<<n)-1;order=[];width=work=0
    while live:
        work+=live.bit_count()
        if work>limit:raise ValueError('elimination work limit exceeded')
        v=min(_bits(live),key=lambda j:(a[j]&live).bit_count());s=a[v]&live;live&=~(1<<v)
        k=s.bit_count();width=max(width,k);work+=k
        if work>limit:raise ValueError('elimination work limit exceeded')
        for j in _bits(s):a[j]|=s&~(1<<j)
        order.append(v)
    return tuple(order),width


@dataclass(frozen=True,slots=True)
class GraphColoringDEVResult:
    colors:tuple
    chromatic_number:int
    lower_proof:CDCLDEVResult|None


def _color_cnf(graph,k,cap):
    from .graph_theory_dev import GraphCSRDEV
    if not isinstance(graph,GraphCSRDEV) or graph.directed:raise ValueError('undirected graph required')
    n=_nat(graph.n,0,4096);k=_nat(k,0,n)
    if n*k>4096:raise ValueError('color CNF variable limit exceeded')
    m=len(graph.indices)//2;count=n+n*k*(k-1)//2+m*k
    _nat(count,0,1_000_000)
    def clauses():
        for i in range(n):
            a=i*k+1;yield range(a,a+k)
            for c in range(k):
                for d in range(c+1,k):yield (-a-c,-a-d)
        for i in range(n):
            for j in graph.indices[graph.indptr[i]:graph.indptr[i+1]]:
                if j>i:
                    for c in range(k):yield (-(i*k+c+1),-(j*k+c+1))
    return CNFDEV(n*k,clauses(),clause_count=count,max_literals=n*k+2*(count-n),max_workspace_bytes=cap)


def exact_graph_coloring_dev(graph,*,max_clause_visits=10_000_000,max_learned=10000,max_workspace_bytes=_CAP):
    """Exact small graph coloring via monotone SAT decision and final lower RUP proof.
    Resource exhaustion raises rather than claiming optimality. Visit cap per SAT call.
    """
    from .graph_theory_dev import GraphCSRDEV
    if not isinstance(graph,GraphCSRDEV) or graph.directed:raise ValueError('undirected graph required')
    n=_nat(graph.n,0,4096)
    if not n:return GraphColoringDEVResult((),0,None)
    # Greedy witness, no n*n CNF allocation unless required by binary search.
    _guard(max_workspace_bytes,16384+256*n)
    colors=[]
    for i in range(n):
        used={colors[j] for j in graph.indices[graph.indptr[i]:graph.indptr[i+1]] if j<i}
        c=0
        while c in used:c+=1
        colors.append(c)
    hi=max(colors)+1;lo=0;lower=None
    while hi-lo>1:
        k=(lo+hi)//2;c=_color_cnf(graph,k,max_workspace_bytes)
        r=solve_cdcl_dev(c,max_clause_visits=max_clause_visits,max_learned=max_learned,max_workspace_bytes=max_workspace_bytes)
        if r.status=='LIMIT':raise ValueError('coloring search limit exceeded')
        if r.status=='UNSAT':lo=k;lower=r
        else:
            colors=[next(j for j in range(k) if r.assignment>>(i*k+j)&1) for i in range(n)];hi=k
    if lower is None:
        c=_color_cnf(graph,0,max_workspace_bytes);lower=solve_cdcl_dev(c,max_clause_visits=max_clause_visits,max_learned=max_learned,max_workspace_bytes=max_workspace_bytes)
        if lower.status!='UNSAT':raise ValueError('coloring lower proof unavailable')
    return GraphColoringDEVResult(tuple(colors),hi,lower)


def verify_exact_graph_coloring_dev(graph,result,*,max_clause_visits=100_000_000,max_learned=100_000,max_workspace_bytes=_CAP):
    from .graph_theory_dev import GraphCSRDEV
    if not isinstance(graph,GraphCSRDEV) or graph.directed or not isinstance(result,GraphColoringDEVResult):return False
    n=_nat(graph.n,0,4096)
    try:
        k=_nat(result.chromatic_number,0,n)
        if not n:return k==0 and result.colors==() and result.lower_proof is None
        if not k or len(result.colors)!=n:return False
        a=tuple(_nat(c,0,k-1) for c in result.colors)
        if any(a[i]==a[j] for i in range(n) for j in graph.indices[graph.indptr[i]:graph.indptr[i+1]]):return False
        if not isinstance(result.lower_proof,CDCLDEVResult) or result.lower_proof.status!='UNSAT':return False
        return verify_cdcl_dev(_color_cnf(graph,k-1,max_workspace_bytes),result.lower_proof,max_clause_visits=max_clause_visits,max_learned=max_learned,max_workspace_bytes=max_workspace_bytes)
    except (TypeError,ValueError,MemoryError):return False


def verify_distributed_min_cost_flow_dev(n,m,local_arcs,source,sink,demand,potentials,cost,*,comm=None,max_workspace_bytes=_CAP):
    """Independent owner-local certificate. Rows (edge_id,u,v,cap,cost,flow),
    edge_id % P == rank. Allgather sparse balance contributions, not edges.
    Potential and exact total cost must agree on every rank.
    """
    rank=0 if comm is None else comm.Get_rank();size=1 if comm is None else comm.Get_size()
    gather=lambda x:[x] if comm is None else comm.allgather(x)
    def admission():
        N=_nat(n,2,1_000_000);M=_nat(m,0,10_000_000);s=_nat(source,0,N-1);t=_nat(sink,0,N-1);d=_nat(demand,0,2**63-1)
        if s==t:raise ValueError('distinct terminals required')
        _guard(max_workspace_bytes,32768+512*N+768*len(local_arcs)+256*size*N)
        p=tuple(index(x) for x in islice(iter(potentials),N+1))
        if len(p)!=N:raise ValueError('potential length mismatch')
        return N,M,s,t,d,p,index(cost)
    N,M,s,t,d,p,total=_collective(comm,admission);_same(comm,(N,M,s,t,d,p,total))
    try:
        b={};seen=set();local_cost=0;ok=True
        for eid,u,v,k,c,f in islice(iter(local_arcs),len(range(rank,M,size))+1):
            eid=_nat(eid,0,M-1);u=_nat(u,0,N-1);v=_nat(v,0,N-1);k=_nat(k,0,2**63-1);c=_int64(c);f=_nat(f,0,k)
            if eid%size!=rank or eid in seen or u==v:ok=False;break
            seen.add(eid);r=c+p[u]-p[v]
            if (f<k and r<0) or (f>0 and r>0):ok=False;break
            b[u]=b.get(u,0)+f;b[v]=b.get(v,0)-f;local_cost+=c*f
        ok=ok and len(seen)==len(range(rank,M,size)) and len(seen)==len(local_arcs)
    except (TypeError,ValueError,OverflowError):ok=False;b={};local_cost=0
    data=gather((ok,b,local_cost))
    if not all(x[0] for x in data) or sum(x[2] for x in data)!=total:return False
    net=[0]*N
    for _,balance,_ in data:
        for i,v in balance.items():net[i]+=v
    return all(v==(d if i==s else -d if i==t else 0) for i,v in enumerate(net))


@dataclass(frozen=True,slots=True)
class DistributedMinCostFlowDEVResult:
    local_flows:tuple
    cost:int
    potentials:tuple


def distributed_min_cost_flow_dev(n,m,local_edges,source,sink,demand,*,comm=None,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Owner-local residual arcs, exact successive shortest paths.
    Edge tuples (id,u,v,capacity,cost), id%P=rank. Vertex state replicated.
    Sparse relaxations exchanged each settled vertex; no full edge gather.
    Raises on infeasibility/limits; independently verify local output arcs.
    """
    from heapq import heappop,heappush,heapify
    rank=0 if comm is None else comm.Get_rank();size=1 if comm is None else comm.Get_size()
    gather=lambda x:[x] if comm is None else comm.allgather(x)
    def admission():
        N=_nat(n,2,1_000_000);M=_nat(m,0,10_000_000);s=_nat(source,0,N-1);t=_nat(sink,0,N-1);d=_nat(demand,0,2**63-1);limit=_nat(max_work,1)
        if s==t:raise ValueError('distinct terminals required')
        k=_nat(len(local_edges),0,M)
        _guard(max_workspace_bytes,32768+2048*N+1024*k+512*size*(N+2))
        a={}
        for eid,u,v,cap,c in islice(iter(local_edges),k+1):
            eid=_nat(eid,0,M-1);u=_nat(u,0,N-1);v=_nat(v,0,N-1)
            if eid%size!=rank or eid in a or u==v:raise ValueError('invalid owner edge')
            a[eid]=(u,v,_nat(cap,0,2**63-1),_int64(c))
        if len(a)!=k or k!=len(range(rank,M,size)):raise ValueError('incomplete owner edges')
        return N,M,s,t,d,limit,a
    N,M,s,t,d,limit,a=_collective(comm,admission);_same(comm,(N,M,s,t,d,limit))
    S=N;T=N+1;V=N+2;adj=[[] for _ in range(V)];f={};capacities={};b={}
    def add(eid,u,v,k,c,flow):
        f[eid]=flow;capacities[eid]=k;adj[u].append((v,eid,1,c));adj[v].append((u,eid,-1,-c))
    for eid,(u,v,k,c) in a.items():
        flow=k if c<0 else 0;add(eid,u,v,k,c,flow);b[u]=b.get(u,0)-flow;b[v]=b.get(v,0)+flow
    balance=[0]*N;balance[s]=d;balance[t]=-d
    for part in gather(b):
        for i,x in part.items():balance[i]+=x
    total=sum(max(x,0) for x in balance)
    for i,x in enumerate(balance):
        eid=M+i
        if eid%size!=rank:continue
        if x>0:add(eid,S,i,x,0,0)
        elif x<0:add(eid,i,T,-x,0,0)
    p=[0]*V;sent=work=0
    while sent<total:
        dist=[None]*V;prev=[None]*V;dist[S]=0;heap=[(0,S)];settled=bytearray(V)
        while heap:
            dd,u=heappop(heap)
            if settled[u] or dist[u]!=dd:continue
            settled[u]=1
            if u==T:break
            offers={};bad=False
            for v,eid,sign,c in adj[u]:
                cap=capacities[eid]-f[eid] if sign==1 else f[eid]
                if not cap or settled[v]:continue
                rc=c+p[u]-p[v]
                if rc<0:bad=True;continue
                offer=(dd+rc,eid,sign,cap)
                if v not in offers or offer<offers[v]:offers[v]=offer
            parts=gather((bad,len(adj[u]),offers));work+=sum(x[1] for x in parts)
            if any(x[0] for x in parts):raise ArithmeticError('negative reduced cost invariant')
            if work>limit:raise ValueError('flow work limit exceeded')
            merged={}
            for _,_,offers in parts:
                for v,offer in offers.items():
                    if v not in merged or offer<merged[v]:merged[v]=offer
            for v,(nd,eid,sign,cap) in merged.items():
                if dist[v] is None or nd<dist[v]:dist[v]=nd;prev[v]=(u,eid,sign,cap);heappush(heap,(nd,v))
            # Bound stale heap records; rebuild only after the size threshold.
            if len(heap)>2*V:
                heap=[(di,i) for i,di in enumerate(dist) if di is not None and not settled[i]];heapify(heap)
        if not settled[T]:raise ValueError('requested flow infeasible')
        D=dist[T]
        for i,di in enumerate(dist):p[i]+=D if di is None else min(di,D)
        delta=total-sent;v=T;path=[]
        while v!=S:
            u,eid,sign,cap=prev[v];delta=min(delta,cap);path.append((eid,sign));v=u
        for eid,sign in path:
            if eid%size==rank:f[eid]+=sign*delta
        sent+=delta
    cost=sum(gather(sum(f[eid]*arc[3] for eid,arc in a.items())))
    return DistributedMinCostFlowDEVResult(tuple((eid,f[eid]) for eid in sorted(a)),cost,tuple(p[:N]))
