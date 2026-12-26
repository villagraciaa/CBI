"""Exact bounded Stage 71 DEV optimization and finite information measures.
No auto backend promotion; memory estimates are logical, not allocator/RSS caps.
"""
from __future__ import annotations
from dataclasses import dataclass
from operator import index
from heapq import heappush, heappop
from fractions import Fraction
from collections import Counter
from itertools import islice
from .combinatorial_dev import _nat, _guard, CNFDEV
from .sharded_search_dev import _CAP
from .advanced_quantum_dev import _collective, _same
from .stage71_consolidated_dev import BipartiteMatchingDEVResult, _counts, shannon_entropy_counts_dev
from .core import Interval


def _int64(v):
    if isinstance(v,bool): raise TypeError('integer required')
    v=index(v)
    if not -(1<<63)<=v<(1<<63): raise ValueError('signed 64-bit input required')
    return v


def _matrix(cost,cap,max_n=4096):
    n=_nat(len(cost),0,max_n)
    _guard(cap,16384+128*n*n+1024*n)
    rows=tuple(tuple(_int64(x) for x in islice(iter(row),n+1)) for row in islice(iter(cost),n+1))
    if len(rows)!=n or any(len(row)!=n for row in rows):raise ValueError('square cost matrix required')
    return rows


@dataclass(frozen=True,slots=True)
class AssignmentDEVResult:
    columns:tuple
    cost:int
    row_dual:tuple
    column_dual:tuple


def exact_assignment_dev(cost,*,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Integer Hungarian primal-dual assignment; complete square matrix, signed costs."""
    a=_matrix(cost,max_workspace_bytes);n=len(a);limit=_nat(max_work,1)
    if n**3>limit:raise ValueError('assignment work admission exceeded')
    u=[0]*(n+1);v=[0]*(n+1);p=[0]*(n+1);way=[0]*(n+1)
    for i in range(1,n+1):
        p[0]=i;j0=0;used=bytearray(n+1);d=[None]*(n+1)
        while True:
            used[j0]=1;i0=p[j0];delta=None;j1=0
            for j in range(1,n+1):
                if used[j]:continue
                x=a[i0-1][j-1]-u[i0]-v[j]
                if d[j] is None or x<d[j]:d[j]=x;way[j]=j0
                if delta is None or d[j]<delta:delta=d[j];j1=j
            for j in range(n+1):
                if used[j]:u[p[j]]+=delta;v[j]-=delta
                elif d[j] is not None:d[j]-=delta
            j0=j1
            if not p[j0]:break
        while j0:
            j1=way[j0];p[j0]=p[j1];j0=j1
    cols=[0]*n
    for j in range(1,n+1):cols[p[j]-1]=j-1
    return AssignmentDEVResult(tuple(cols),sum(a[i][j] for i,j in enumerate(cols)),tuple(u[1:]),tuple(v[1:]))


def verify_assignment_dev(cost,result,*,max_workspace_bytes=_CAP):
    """Independent weak-duality witness: u_i+v_j<=c_ij, equality on matching."""
    if not isinstance(result,AssignmentDEVResult):return False
    a=_matrix(cost,max_workspace_bytes);n=len(a)
    try:
        cols=tuple(_nat(x,0,n-1) for x in result.columns)
        u=tuple(index(x) for x in result.row_dual);v=tuple(index(x) for x in result.column_dual)
        if len(cols)!=n or len(set(cols))!=n or len(u)!=n or len(v)!=n:return False
        return (sum(a[i][j] for i,j in enumerate(cols))==index(result.cost)==sum(u)+sum(v)
                and all(u[i]+v[j]<=c for i,row in enumerate(a) for j,c in enumerate(row)))
    except (TypeError,ValueError,OverflowError):return False


@dataclass(frozen=True,slots=True)
class MinCostFlowDEVResult:
    flows:tuple
    cost:int
    potentials:tuple


def _flow_input(n,edges,source,sink,demand,cap):
    n=_nat(n,2,1_000_000);s=_nat(source,0,n-1);t=_nat(sink,0,n-1);d=_nat(demand,0,2**63-1)
    if s==t:raise ValueError('distinct terminals required')
    m=_nat(len(edges),0,10_000_000);_guard(cap,32768+1024*n+768*m)
    a=[]
    for u,v,k,c in islice(iter(edges),m+1):
        u=_nat(u,0,n-1);v=_nat(v,0,n-1)
        if u==v:raise ValueError('self loops unsupported')
        a.append((u,v,_nat(k,0,2**63-1),_int64(c)))
    if len(a)!=m:raise ValueError('edge count changed')
    return n,tuple(a),s,t,d


def exact_min_cost_flow_dev(n,edges,source,sink,demand,*,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Fixed-value integer flow, signed costs, parallel arcs, no self loops.
    Saturate negative arcs first, then solve nonnegative residual transshipment.
    Infeasibility or work exhaustion raises; no infeasibility proof claimed.
    """
    n,a,s,t,d=_flow_input(n,edges,source,sink,demand,max_workspace_bytes);limit=_nat(max_work,1)
    S=n;T=n+1;N=n+2;adj=[[] for _ in range(N)];balance=[0]*n;balance[s]=d;balance[t]=-d
    def add(u,v,k,c,back=0):
        i=len(adj[u]);j=len(adj[v]);adj[u].append([v,j,k,c]);adj[v].append([u,i,back,-c]);return i
    ptr=[]
    for u,v,k,c in a:
        f=k if c<0 else 0;balance[u]-=f;balance[v]+=f
        ptr.append((u,add(u,v,k-f,c,f),k))
    total=0
    for i,b in enumerate(balance):
        if b>0:add(S,i,b,0);total+=b
        elif b<0:add(i,T,-b,0)
    pot=[0]*N;sent=0;work=0
    while sent<total:
        dist=[None]*N;pred=[None]*N;dist[S]=0;heap=[(0,S)]
        while heap:
            dd,u=heappop(heap)
            if dist[u]!=dd:continue
            if u==T:break
            for i,(v,_,k,c) in enumerate(adj[u]):
                work+=1
                if work>limit:raise ValueError('flow work limit exceeded')
                if not k:continue
                rc=c+pot[u]-pot[v]
                if rc<0:raise ArithmeticError('negative reduced cost invariant')
                nd=dd+rc
                if dist[v] is None or nd<dist[v]:dist[v]=nd;pred[v]=(u,i);heappush(heap,(nd,v))
        if dist[T] is None:raise ValueError('requested flow infeasible')
        D=dist[T]
        for i,di in enumerate(dist):pot[i]+=D if di is None else min(di,D)
        k=total-sent;v=T
        while v!=S:
            u,i=pred[v];k=min(k,adj[u][i][2]);v=u
        v=T
        while v!=S:
            u,i=pred[v];e=adj[u][i];e[2]-=k;adj[v][e[1]][2]+=k;v=u
        sent+=k
    flows=tuple(k-adj[u][i][2] for u,i,k in ptr)
    return MinCostFlowDEVResult(flows,sum(f*e[3] for f,e in zip(flows,a)),tuple(pot[:n]))


def verify_min_cost_flow_dev(n,edges,source,sink,demand,result,*,max_workspace_bytes=_CAP):
    """Feasible fixed flow and all residual reduced costs nonnegative prove optimum."""
    if not isinstance(result,MinCostFlowDEVResult):return False
    n,a,s,t,d=_flow_input(n,edges,source,sink,demand,max_workspace_bytes)
    try:
        if len(result.flows)!=len(a) or len(result.potentials)!=n:return False
        p=tuple(index(x) for x in result.potentials);b=[0]*n;cost=0
        for (u,v,k,c),f in zip(a,result.flows):
            f=_nat(f,0,k);b[u]+=f;b[v]-=f;cost+=c*f;r=c+p[u]-p[v]
            if (f<k and r<0) or (f>0 and r>0):return False
        return cost==index(result.cost) and all(x==(d if i==s else -d if i==t else 0) for i,x in enumerate(b))
    except (TypeError,ValueError,OverflowError):return False


@dataclass(frozen=True,slots=True)
class KnapsackDEVResult:
    value:int
    selected:tuple


def _knapsack(weights,values,capacity,cap,work,witness):
    n=_nat(len(weights),0,1_000_000);C=_nat(capacity,0,100_000_000)
    if len(values)!=n:raise ValueError('length mismatch')
    _guard(cap,16384+128*n+(C+1)*(80+(64+(n+7)//8 if witness else 0)))
    if n*(C+1)>_nat(work,1):raise ValueError('knapsack work admission exceeded')
    w=tuple(_nat(x,0,2**63-1) for x in islice(iter(weights),n+1));v=tuple(_int64(x) for x in islice(iter(values),n+1))
    if len(w)!=n or len(v)!=n:raise ValueError('length changed')
    dp=[0]*(C+1);masks=[0]*(C+1) if witness else None
    for i,(wi,vi) in enumerate(zip(w,v)):
        if vi<=0 or wi>C:continue
        for j in range(C,wi-1,-1):
            x=dp[j-wi]+vi
            if x>dp[j]:
                dp[j]=x
                if witness:masks[j]=masks[j-wi]|(1<<i)
    return dp[C], (tuple(i for i in range(n) if masks[C]>>i&1) if witness else ())


def exact_knapsack_dev(weights,values,capacity,*,max_workspace_bytes=_CAP,max_work=100_000_000):
    """0/1 integer knapsack, zero weights and signed values allowed."""
    return KnapsackDEVResult(*_knapsack(weights,values,capacity,max_workspace_bytes,max_work,True))


def verify_knapsack_dev(weights,values,capacity,result,*,max_workspace_bytes=_CAP,max_work=100_000_000):
    if not isinstance(result,KnapsackDEVResult):return False
    optimum,_=_knapsack(weights,values,capacity,max_workspace_bytes,max_work,False)
    try:
        ids=tuple(_nat(i,0,len(weights)-1) for i in result.selected)
        return len(set(ids))==len(ids) and sum(index(weights[i]) for i in ids)<=capacity and sum(index(values[i]) for i in ids)==index(result.value)==optimum
    except (TypeError,ValueError,OverflowError):return False


@dataclass(frozen=True,slots=True)
class HamiltonianTourDEVResult:
    cost:int
    tour:tuple


def _tour(cost,cap,work,witness):
    a=_matrix(cost,cap,max_n=22);n=len(a)
    if n==0:raise ValueError('nonempty complete directed cost matrix required')
    if n==1:return 0,(0,0) if witness else ()
    N=1<<(n-1);_guard(cap,16384+N*(n-1)*(224 if witness else 160))
    if N*(n-1)**2>_nat(work,1):raise ValueError('tour work admission exceeded')
    dp={};parent={} if witness else None
    for j in range(1,n):dp[1<<(j-1),j]=a[0][j]
    for mask in range(1,N):
        bits=mask
        while bits:
            bit=bits&-bits;bits^=bit;j=bit.bit_length();prev=mask^bit
            if not prev:continue
            candidates=prev;best=None;bestk=None
            while candidates:
                z=candidates&-candidates;candidates^=z;k=z.bit_length();x=dp[prev,k]+a[k][j]
                if best is None or x<best:best=x;bestk=k
            dp[mask,j]=best
            if witness:parent[mask,j]=bestk
    val,j=min((dp[N-1,j]+a[j][0],j) for j in range(1,n));path=[]
    if witness:
        mask=N-1
        while mask:
            path.append(j);k=parent.get((mask,j));mask^=1<<(j-1);j=k
    return val,(0,*reversed(path),0) if witness else ()


def exact_hamiltonian_tour_dev(cost,*,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Held-Karp exact directed TSP on complete integer-cost matrix, start at zero."""
    return HamiltonianTourDEVResult(*_tour(cost,max_workspace_bytes,max_work,True))


def verify_hamiltonian_tour_dev(cost,result,*,max_workspace_bytes=_CAP,max_work=100_000_000):
    if not isinstance(result,HamiltonianTourDEVResult):return False
    val,_=_tour(cost,max_workspace_bytes,max_work,False);n=len(cost)
    try:
        tour=tuple(_nat(i,0,n-1) for i in result.tour)
        return len(tour)==n+1 and tour[0]==tour[-1]==0 and len(set(tour[:-1]))==n and (0 if n==1 else sum(index(cost[u][v]) for u,v in zip(tour,tour[1:])))==index(result.cost)==val
    except (TypeError,ValueError,OverflowError):return False


def finite_domain_cnf_dev(domain_sizes,forbidden_pairs,*,max_workspace_bytes=_CAP,max_clauses=1_000_000):
    """One-hot encoding of finite domains indexed 0..d-1; binary forbidden tuples (i,a,j,b)."""
    sizes=tuple(_nat(d,1,4096) for d in islice(iter(domain_sizes),4097));n=len(sizes);total=sum(sizes)
    if total>4096:raise ValueError('Boolean variable cap exceeded')
    offsets=[0]
    for d in sizes:offsets.append(offsets[-1]+d)
    m=_nat(len(forbidden_pairs),0,1_000_000);count=n+sum(d*(d-1)//2 for d in sizes)+m
    if count>_nat(max_clauses,0,1_000_000):raise ValueError('clause cap exceeded')
    def clauses():
        for off,d in zip(offsets,sizes):
            yield range(off+1,off+d+1)
            for a in range(1,d+1):
                for b in range(a+1,d+1):yield (-off-a,-off-b)
        for i,a,j,b in forbidden_pairs:
            i=_nat(i,0,n-1);j=_nat(j,0,n-1)
            if i==j:raise ValueError('distinct CSP variables required')
            a=_nat(a,0,sizes[i]-1);b=_nat(b,0,sizes[j]-1)
            yield (-offsets[i]-a-1,-offsets[j]-b-1)
    return CNFDEV(total,clauses(),clause_count=count,max_literals=2*count+total,max_workspace_bytes=max_workspace_bytes)


def renyi_integer_entropy_counts_dev(counts,order,*,bits=128,max_categories=100_000,max_count_bits=4096,max_workspace_bytes=_CAP):
    """Integer order 2..64, finite counts, exact powers then outward log2."""
    q=_nat(order,2,64);b=_nat(bits,1,4096);a=_counts(counts,max_categories,max_count_bits,max_workspace_bytes);N=sum(a)
    _guard(max_workspace_bytes,16384+len(a)*(128+(max_count_bits+7)//8)+32*q*((N.bit_length()+7)//8))
    return Interval.point(Fraction(N**q,sum(c**q for c in a)),b).log2()/Interval.point(q-1,b)


def permutation_entropy_dev(sequence,order,*,delay=1,bits=128,max_symbols=1_000_000,max_categories=100_000,max_workspace_bytes=_CAP):
    """Overlapping ordinal patterns; exact integer samples; ties by earlier index."""
    k=_nat(order,2,32);d=_nat(delay,1,1_000_000);n=_nat(len(sequence),0,max_symbols)
    span=(k-1)*d+1
    if n<span:raise ValueError('no complete ordinal pattern')
    cats=_nat(max_categories,1,1_000_000);_guard(max_workspace_bytes,16384+80*n+min(cats,n-span+1)*(256+48*k))
    x=tuple(_int64(v) for v in islice(iter(sequence),n+1))
    if len(x)!=n:raise ValueError('length changed')
    counts=Counter()
    for i in range(n-span+1):
        pattern=tuple(sorted(range(k),key=lambda j:x[i+j*d]));counts[pattern]+=1
        if len(counts)>cats:raise ValueError('ordinal category cap exceeded')
    return shannon_entropy_counts_dev(tuple(counts.values()),bits=bits,max_categories=cats,max_workspace_bytes=max_workspace_bytes)


def _local_matching(nl,nr,edges,rank,size,cap):
    nl=_nat(nl,0,1_000_000);nr=_nat(nr,0,1_000_000);m=_nat(len(edges),0,10_000_000)
    _guard(cap,32768+512*(nl+nr)+256*m+192*size*nr)
    rows={};count=0
    for u,v in islice(iter(edges),m+1):
        u=_nat(u,0,nl-1);v=_nat(v,0,nr-1)
        if u%size!=rank:raise ValueError('edge not owned by rank')
        row=rows.setdefault(u,set())
        if v in row:raise ValueError('duplicate edge')
        row.add(v);count+=1
    if count!=m:raise ValueError('edge count changed')
    return nl,nr,{u:tuple(sorted(row)) for u,row in rows.items()}


def distributed_bipartite_matching_dev(n_left,n_right,local_edges,*,comm=None,max_edge_visits=100_000_000,max_workspace_bytes=_CAP):
    """Owner-local edges u%P=rank; replicated matching, level-synchronous alternating BFS.
    Object collectives, no GPU; real MPI execution pending. LIMIT is not optimal.
    """
    rank=0 if comm is None else comm.Get_rank();size=1 if comm is None else comm.Get_size()
    nl,nr,rows=_collective(comm,lambda:_local_matching(n_left,n_right,local_edges,rank,size,max_workspace_bytes))
    limit=_collective(comm,lambda:_nat(max_edge_visits,1));_same(comm,(nl,nr,limit))
    gather=lambda x:[x] if comm is None else comm.allgather(x)
    left=[-1]*nl;right=[-1]*nr;visits=0
    def result(status,lc=(),rc=()):return BipartiteMatchingDEVResult(status,tuple((u,v) for u,v in enumerate(left) if v>=0),tuple(lc),tuple(rc))
    while True:
        frontier=[u for u in range(nl) if left[u]<0];seen=set(frontier);parents={};free=-1
        while frontier:
            found={};local_work=0
            for u in frontier:
                for v in rows.get(u,()):
                    local_work+=1
                    if left[u]!=v and v not in parents and (v not in found or u<found[v]):found[v]=u
            packets=gather((local_work,found));visits+=sum(k for k,_ in packets)
            if visits>limit:return result('LIMIT')
            merged={}
            for _,packet in packets:
                for v,u in packet.items():
                    if v not in merged or u<merged[v]:merged[v]=u
            frontier=[]
            for v,u in sorted(merged.items()):
                parents[v]=u;w=right[v]
                if w<0:
                    free=v;break
                if w not in seen:seen.add(w);frontier.append(w)
            if free>=0:break
        if free<0:return result('OPTIMAL_CANDIDATE',(u for u in range(nl) if u not in seen),sorted(parents))
        while free>=0:
            u=parents[free];old=left[u];left[u]=free;right[free]=u;free=old


def verify_distributed_bipartite_matching_dev(n_left,n_right,local_edges,result,*,comm=None,max_workspace_bytes=_CAP):
    rank=0 if comm is None else comm.Get_rank();size=1 if comm is None else comm.Get_size()
    nl,nr,rows=_collective(comm,lambda:_local_matching(n_left,n_right,local_edges,rank,size,max_workspace_bytes))
    _same(comm,(nl,nr));gather=lambda x:[x] if comm is None else comm.allgather(x)
    if not all(gather(isinstance(result,BipartiteMatchingDEVResult))):return False
    _same(comm,result)
    try:
        lc=set(_nat(u,0,nl-1) for u in result.left_cover);rc=set(_nat(v,0,nr-1) for v in result.right_cover)
        match=tuple((_nat(u,0,nl-1),_nat(v,0,nr-1)) for u,v in result.matching)
        ok=(result.status=='OPTIMAL_CANDIDATE' and len(lc)==len(result.left_cover) and len(rc)==len(result.right_cover) and len(match)==len(lc)+len(rc)
            and len({u for u,v in match})==len(match)==len({v for u,v in match})
            and all(v in rows.get(u,()) for u,v in match if u%size==rank)
            and all(u in lc or v in rc for u,row in rows.items() for v in row))
    except (TypeError,ValueError,OverflowError):ok=False
    return all(gather(ok))


def verify_distributed_assignment_dev(n,local_rows,result,*,comm=None,max_workspace_bytes=_CAP):
    """Check a replicated assignment/dual against rows owned by i%P=rank.
    Input is (row_index,row_costs) pairs. No global matrix gather.
    """
    rank=0 if comm is None else comm.Get_rank();size=1 if comm is None else comm.Get_size()
    gather=lambda x:[x] if comm is None else comm.allgather(x)
    def admission():
        N=_nat(n,0,4096);k=_nat(len(local_rows),0,N)
        _guard(max_workspace_bytes,16384+128*k*N+1024*N)
        rows={}
        for i,row in islice(iter(local_rows),k+1):
            i=_nat(i,0,N-1)
            if i%size!=rank or i in rows:raise ValueError('invalid row ownership')
            a=tuple(_int64(x) for x in islice(iter(row),N+1))
            if len(a)!=N:raise ValueError('invalid row length')
            rows[i]=a
        if len(rows)!=k or k!=len(range(rank,N,size)):raise ValueError('incomplete owner rows')
        return N,rows
    N,rows=_collective(comm,admission);_same(comm,N)
    if not all(gather(isinstance(result,AssignmentDEVResult))):return False
    _same(comm,result)
    try:
        cols=tuple(_nat(x,0,N-1) for x in result.columns);u=tuple(index(x) for x in result.row_dual);v=tuple(index(x) for x in result.column_dual)
        ok=(len(cols)==len(set(cols))==len(u)==len(v)==N and sum(u)+sum(v)==index(result.cost))
        ok=ok and all(u[i]+v[j]<=c for i,row in rows.items() for j,c in enumerate(row))
        local_cost=sum(row[cols[i]] for i,row in rows.items()) if ok else 0
    except (TypeError,ValueError,IndexError,OverflowError):ok=False;local_cost=0
    a=gather((ok,local_cost));return all(x for x,_ in a) and sum(y for _,y in a)==result.cost


@dataclass(frozen=True,slots=True)
class SetCoverDEVResult:
    cost:int
    selected:tuple


def _setcover(universe_size,sets,costs,cap,work,witness):
    n=_nat(universe_size,0,24);m=_nat(len(sets),0,1_000_000);N=1<<n
    if len(costs)!=m:raise ValueError('length mismatch')
    _guard(cap,16384+128*m+N*(176 if witness else 96))
    if N*m>_nat(work,1):raise ValueError('set cover work admission exceeded')
    a=tuple(_nat(x,0,N-1) for x in islice(iter(sets),m+1));c=tuple(_nat(x,0,2**63-1) for x in islice(iter(costs),m+1))
    if len(a)!=m or len(c)!=m:raise ValueError('length changed')
    dp=[None]*N;dp[0]=0;prev=[None]*N if witness else None
    # Monotonic state DAG: a strictly enlarged mask is numerically greater.
    # Nonnegative costs mean a set that adds nothing never improves the optimum.
    for mask in range(N):
        if dp[mask] is None:continue
        for i,(s,v) in enumerate(zip(a,c)):
            dest=mask|s
            if dest==mask:continue
            x=dp[mask]+v
            if dp[dest] is None or x<dp[dest]:
                dp[dest]=x
                if witness:prev[dest]=(mask,i)
    if dp[-1] is None:raise ValueError('universe not coverable')
    ids=[];mask=N-1
    if witness:
        while mask:
            mask,i=prev[mask];ids.append(i)
    return dp[-1],tuple(reversed(ids))


def exact_set_cover_dev(universe_size,sets,costs,*,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Weighted exact set cover over small universe bitmasks; nonnegative costs."""
    return SetCoverDEVResult(*_setcover(universe_size,sets,costs,max_workspace_bytes,max_work,True))


def verify_set_cover_dev(universe_size,sets,costs,result,*,max_workspace_bytes=_CAP,max_work=100_000_000):
    if not isinstance(result,SetCoverDEVResult):return False
    opt,_=_setcover(universe_size,sets,costs,max_workspace_bytes,max_work,False)
    try:
        ids=tuple(_nat(i,0,len(sets)-1) for i in result.selected);mask=0
        for i in ids:mask|=index(sets[i])
        return len(set(ids))==len(ids) and mask==(1<<universe_size)-1 and sum(index(costs[i]) for i in ids)==index(result.cost)==opt
    except (ValueError,TypeError,OverflowError):return False


def sample_entropy_dev(sequence,order,tolerance,*,scale=1,bits=128,max_symbols=100_000,max_pair_work=100_000_000,max_workspace_bytes=_CAP):
    """Finite sample entropy in bits, common N-m template starts, unordered distinct pairs.
    Nonoverlapping scale blocks use exact averages, integer samples, rational tolerance.
    Zero m+1 matches is infinite/undefined and raises rather than fabricating a finite result.
    """
    m=_nat(order,1,64);s=_nat(scale,1,1_000_000);n=_nat(len(sequence),0,max_symbols);b=_nat(bits,1,4096)
    if isinstance(tolerance,(bool,float)):raise TypeError('exact rational tolerance required')
    tol=Fraction(tolerance)
    if tol<0 or max(tol.numerator.bit_length(),tol.denominator.bit_length())>4096:raise ValueError('invalid tolerance')
    N=n//s;starts=N-m
    if starts<2:raise ValueError('insufficient complete template pairs')
    if starts*(starts-1)//2*(m+1)>_nat(max_pair_work,1):raise ValueError('pair work admission exceeded')
    _guard(max_workspace_bytes,16384+160*N+4096)
    it=iter(sequence);x=[]
    for _ in range(N):
        total=0
        for _ in range(s):total+=_int64(next(it))
        x.append(total)
    # |sum1-sum2|/scale <= tolerance; since differences are integers, floor exactly.
    threshold=(tol.numerator*s)//tol.denominator;B=A=0
    for i in range(starts):
        for j in range(i+1,starts):
            if all(abs(x[i+k]-x[j+k])<=threshold for k in range(m)):
                B+=1;A+=abs(x[i+m]-x[j+m])<=threshold
    if not A:raise ValueError('sample entropy infinite or undefined (zero extended matches)')
    return Interval.point(Fraction(B,A),b).log2()
