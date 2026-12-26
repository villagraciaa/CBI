"""DEV76 exact watched-literal CDCL, capacity-sharded DP and finite scale counts.
Logical admission excludes interpreter, MPI internals and caller-owned inputs.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from .combinatorial_dev import CNFDEV,_nat,_guard,_bits,_CAP
from .stage71_proof_search_dev import CDCLDEVResult,_Limit,verify_elimination_width_dev
from .stage71_optimization_dev import KnapsackDEVResult,_int64
from .advanced_quantum_dev import _collective,_same
from .graph_theory_dev import GraphCSRDEV
from .stage71_consolidated_dev import Interval


def solve_watched_cdcl_dev(cnf,*,max_clause_visits=10_000_000,max_learned=10000,max_workspace_bytes=_CAP):
    """Exact first-UIP watched-literal CPU search; independent RUP verifier."""
    return _solve_watched_cdcl(cnf,max_clause_visits=max_clause_visits,max_learned=max_learned,max_workspace_bytes=max_workspace_bytes)


def _solve_watched_cdcl(cnf,*,max_clause_visits,max_learned,max_workspace_bytes,proposer=None):
    """Exact first-UIP CDCL with two watched literals, RUP additions and no deletions.
    Counts initialization, watch visits and resolution steps; LIMIT is not proof.
    Independent verifier: verify_cdcl_dev (full-scan RUP).
    """
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    n=cnf.n;k=_nat(max_learned,1);limit=_nat(max_clause_visits,1)
    _guard(max_workspace_bytes,cnf.logical_bytes+16384+512*n+512*len(cnf.clauses)+k*(768+4*((n+7)//8)))
    db=list(cnf.clauses);proof=[];watch=[None]*len(db);lists=[[] for _ in range(2*n)]
    trail=[];levels=[0]*n;reason=[None]*n;t=f=0;level=head=visits=0;full=(1<<n)-1
    def tick(count=1):
        nonlocal visits
        visits+=count
        if visits>limit:raise _Limit
    def lit(j,p):return 2*j+(0 if p else 1)
    def truth(l):
        b=1<<(l//2)
        return 1 if (f if l&1 else t)&b else -1 if (t if l&1 else f)&b else 0
    def assign(l,why):
        nonlocal t,f
        j=l//2;b=1<<j;levels[j]=level;reason[j]=why;trail.append(l)
        if l&1:f|=b
        else:t|=b
    def register(ci,a,b):
        watch[ci]=[a,b];lists[a].append(ci)
        if a!=b:lists[b].append(ci)
    def learn(cl):
        if len(proof)>=k:raise _Limit
        proof.append(cl);db.append(cl);watch.append(None);return len(db)-1
    def propagate():
        nonlocal head
        while head<len(trail):
            dead=trail[head]^1;head+=1;bucket=lists[dead];i=0
            proposals={} if proposer is None else proposer(db,watch,bucket,dead,t,f,n,tick)
            while i<len(bucket):
                tick();ci=bucket[i];a,b=watch[ci];other=b if a==dead else a
                if truth(other)==1:i+=1;continue
                p,q=db[ci];exclude=(1<<(dead//2))|(1<<(other//2))
                new=proposals.get(ci)
                # Device proposals are hints only. Sequential host assignments may
                # invalidate a replacement found in an earlier bucket snapshot.
                if new is not None:
                    bit=1<<(new//2)
                    if not ((q if new&1 else p)&bit) or exclude&bit or truth(new)<0:new=None
                if new is None:
                    pp=p&~f&~exclude;qq=q&~t&~exclude
                    if pp or qq:
                        bit=(pp&-pp) if pp else (qq&-qq);new=lit(bit.bit_length()-1,bool(pp))
                if new is not None:
                    if a==dead:watch[ci][0]=new
                    else:watch[ci][1]=new
                    bucket[i]=bucket[-1];bucket.pop();lists[new].append(ci);continue
                z=truth(other)
                if z<0:return ci
                if z==0:assign(other,ci)
                i+=1
        return None
    def backjump(target):
        nonlocal t,f,head,level
        while trail and levels[trail[-1]//2]>target:
            l=trail.pop();j=l//2;b=1<<j;t&=~b;f&=~b;levels[j]=0;reason[j]=None
        head=min(head,len(trail));level=target
    try:
        conflict=None
        for ci,(p,q) in enumerate(db):
            tick()
            if p&q:continue
            if not p|q:conflict=ci;break
            z=p|q;j=(z&-z).bit_length()-1;a=lit(j,bool(p>>j&1));z&=~(1<<j)
            if not z:
                register(ci,a,a)
                if truth(a)<0:conflict=ci;break
                if truth(a)==0:assign(a,ci)
            else:
                j=(z&-z).bit_length()-1;register(ci,a,lit(j,bool(p>>j&1)))
        while True:
            if conflict is None:conflict=propagate()
            if conflict is not None:
                if level==0:
                    learn((0,0));return CDCLDEVResult('UNSAT',None,tuple(proof),visits)
                p,q=db[conflict];current=sum(1<<j for j in _bits(p|q) if levels[j]==level)
                for l in reversed(trail):
                    if not current&(current-1):break
                    j=l//2;b=1<<j
                    if not current&b:continue
                    tick();ci=reason[j]
                    if ci is None:raise RuntimeError('invalid implication graph')
                    a,c=db[ci];p=(p|a)&~b;q=(q|c)&~b
                    if p&q:raise RuntimeError('tautological resolvent')
                    current=sum(1<<j for j in _bits(p|q) if levels[j]==level)
                if not current:raise RuntimeError('missing asserting literal')
                j=current.bit_length()-1;a=lit(j,bool(p&current));rest=(p|q)&~current
                h=max(_bits(rest),key=lambda x:levels[x],default=None);target=0 if h is None else levels[h]
                ci=learn((p,q));backjump(target);register(ci,a,a if h is None else lit(h,bool(p>>h&1)))
                if truth(a)!=0:raise RuntimeError('nonasserting learned clause')
                assign(a,ci);conflict=None;continue
            free=full&~(t|f)
            if not free:return CDCLDEVResult('SAT',t,tuple(proof),visits)
            level+=1;assign(lit((free&-free).bit_length()-1,True),None)
    except _Limit:return CDCLDEVResult('LIMIT',None,tuple(proof),visits)


def distributed_knapsack_dev(weights,values,capacity,*,comm=None,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Capacity-sharded 0/1 DP, at most two shifted chunks per item/rank.
    MPI alltoall sends only destination slices; simulator allgather fallback.
    Exact witnesses, independently checkable with verify_knapsack_dev.
    """
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    gather=lambda x:[x] if comm is None else comm.allgather(x)
    def admission():
        n=_nat(len(weights),0,4096);C=_nat(capacity,0,100_000_000)
        if len(values)!=n:raise ValueError('length mismatch')
        w=tuple(_nat(x,0,2**63-1) for x in islice(iter(weights),n+1));v=tuple(_int64(x) for x in islice(iter(values),n+1))
        if len(w)!=n or len(v)!=n:raise ValueError('length changed')
        if n*(C+1)>_nat(max_work,1):raise ValueError('global work admission exceeded')
        h=(C+P)//P;local=max(0,min(h,C+1-rank*h));factor=1 if comm is None or hasattr(comm,'alltoall') else P
        _guard(max_workspace_bytes,16384+256*n+256*P+(4+2*factor)*h*(192+(n+7)//8))
        return w,v,C,h,local
    w,v,C,h,local=_collective(comm,admission);_same(comm,(w,v,C));start=rank*h;dp=[(0,0)]*local
    for i,(wi,vi) in enumerate(zip(w,v)):
        if wi>C or vi<=0:continue
        packets=[None]*P;left=start+wi;right=min(start+local+wi,C+1)
        if right>left:
            for dest in range(left//h,(right-1)//h+1):
                a=max(left,dest*h);b=min(right,(dest+1)*h)
                packets[dest]=(a-dest*h,dp[a-left:b-left])
        if comm is None:incoming=packets
        elif hasattr(comm,'alltoall'):incoming=comm.alltoall(packets)
        else:incoming=[a[rank] for a in gather(packets)]
        for packet in incoming:
            if packet is None:continue
            off,vals=packet
            for j,(score,mask) in enumerate(vals,off):
                z=score+vi
                if z>dp[j][0]:dp[j]=(z,mask|(1<<i))
    owner=C//h;value,mask=gather(dp[C-start] if rank==owner else None)[owner]
    return KnapsackDEVResult(value,tuple(_bits(mask)))


@dataclass(frozen=True,slots=True)
class TreewidthDEVResult:
    width:int
    order:tuple


def _tw_admit(graph,cap,work):
    if not isinstance(graph,GraphCSRDEV) or graph.directed:raise ValueError('undirected graph required')
    n=_nat(graph.n,0,22);N=1<<n
    _guard(cap,16384+4*N+1024*n)
    if N*max(1,n)**2>_nat(work,1):raise ValueError('treewidth work admission exceeded')
    a=[sum(1<<int(j) for j in graph.indices[graph.indptr[i]:graph.indptr[i+1]]) for i in range(n)]
    return n,N,a


def _torso_degree(a,S,v):
    """Neighbors connected to v by a path with interior vertices in S."""
    reach=a[v];front=reach&S;seen=0
    while front:
        bit=front&-front;front^=bit;seen|=bit;reach|=a[bit.bit_length()-1];front|=reach&S&~seen
    return (reach&~S&~(1<<v)).bit_count()


def exact_treewidth_dev(graph,*,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Subset DP for exact induced width, bounded n and work admission."""
    n,N,a=_tw_admit(graph,max_workspace_bytes,max_work);dp=bytearray([n])*N;parent=bytearray(N);dp[0]=0;full=N-1
    for S in range(N):
        for v in _bits(full^S):
            T=S|(1<<v);z=max(dp[S],_torso_degree(a,S,v))
            if z<dp[T]:dp[T]=z;parent[T]=v
    order=[];S=full
    while S:
        v=parent[S];order.append(v);S^=1<<v
    return TreewidthDEVResult(dp[full],tuple(reversed(order)))


def verify_exact_treewidth_dev(graph,result,*,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Verify upper witness then independent threshold reachability of subsets."""
    if not isinstance(result,TreewidthDEVResult):return False
    n,N,a=_tw_admit(graph,max_workspace_bytes,max_work)
    try:
        w=_nat(result.width,0,max(0,n-1))
        if not verify_elimination_width_dev(graph,result.order,w,max_workspace_bytes=max_workspace_bytes,max_work=max_work):return False
        if not w:return True
        # Reachability of all elimination subsets under a width w-1 cap.
        reachable=bytearray(N);reachable[0]=1;full=N-1
        for S in range(N):
            if not reachable[S]:continue
            for v in _bits(full^S):
                if _torso_degree(a,S,v)<w:reachable[S|(1<<v)]=1
        return not reachable[full]
    except (TypeError,ValueError):return False


@dataclass(frozen=True,slots=True)
class DyadicBoxCountDEVResult:
    levels:tuple
    counts:tuple
    slopes:tuple


def dyadic_box_count_dev(points,levels,*,bits=128,max_points=100000,max_dimension=16,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Exact finite dyadic grid occupancies and outward secant slopes in log2.
    Coordinates are integers or Fractions, grid anchored at zero; no asymptotic dimension claim.
    """
    n=_nat(len(points),1,_nat(max_points,1));d=_nat(len(points[0]),1,_nat(max_dimension,1));b=_nat(bits,1,4096)
    k=_nat(len(levels),1,64);lv=tuple(_nat(x,0,64) for x in levels)
    if len(lv)!=k or any(x>=y for x,y in zip(lv,lv[1:])):raise ValueError('strictly increasing levels required')
    if n*d*k>_nat(max_work,1):raise ValueError('box counting work admission exceeded')
    _guard(max_workspace_bytes,16384+n*d*512+1024*k)
    a=[]
    for row in islice(iter(points),n+1):
        if len(row)!=d:raise ValueError('dimension mismatch')
        r=[]
        for x in row:
            if not isinstance(x,(int,Fraction)) or isinstance(x,bool):raise TypeError('exact rational coordinates required')
            x=Fraction(x)
            if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>256:raise ValueError('coordinate precision cap')
            r.append(x)
        a.append(tuple(r))
    if len(a)!=n:raise ValueError('point count changed')
    counts=tuple(len({tuple((x.numerator<<s)//x.denominator for x in row) for row in a}) for s in lv)
    slopes=tuple(Interval.point(Fraction(c1,c0),b).log2()/Interval.point(s1-s0,b) for s0,s1,c0,c1 in zip(lv,lv[1:],counts,counts[1:]))
    return DyadicBoxCountDEVResult(lv,counts,slopes)


def _cut_inputs(n,m,local_edges,source,sink,demand,comm,cap):
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def local():
        N=_nat(n,2,1_000_000);M=_nat(m,0,10_000_000);s=_nat(source,0,N-1);t=_nat(sink,0,N-1);d=_nat(demand,0,2**63-1)
        if s==t:raise ValueError('distinct terminals required')
        k=_nat(len(local_edges),0,M);_guard(cap,32768+2048*N+1024*k+512*P*N)
        a={}
        for eid,u,v,costcap,cost in islice(iter(local_edges),k+1):
            eid=_nat(eid,0,M-1);u=_nat(u,0,N-1);v=_nat(v,0,N-1);_int64(cost)
            if eid%P!=rank or eid in a or u==v:raise ValueError('invalid owner edge')
            a[eid]=(u,v,_nat(costcap,0,2**63-1))
        if len(a)!=k or k!=len(range(rank,M,P)):raise ValueError('incomplete owner edges')
        return N,M,s,t,d,a
    N,M,s,t,d,a=_collective(comm,local);_same(comm,(N,M,s,t,d));return rank,P,N,M,s,t,d,a


def distributed_flow_infeasibility_cut_dev(n,m,local_edges,source,sink,demand,*,comm=None,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Owner-local Edmonds-Karp. Global vertex BFS proposals only; no edge gather.
    Return strict s-t cut mask or None (demand feasible), not a cost optimum.
    """
    from collections import deque
    rank,P,N,M,s,t,d,a=_cut_inputs(n,m,local_edges,source,sink,demand,comm,max_workspace_bytes)
    limit=_collective(comm,lambda:_nat(max_work,1));_same(comm,limit)
    gather=lambda x:[x] if comm is None else comm.allgather(x)
    adj=[[] for _ in range(N)];flow={eid:0 for eid in a}
    for eid,(u,v,k) in a.items():adj[u].append((v,eid,1));adj[v].append((u,eid,-1))
    sent=work=0
    while sent<d:
        prev={s:None};queue=deque([s])
        while queue and t not in prev:
            u=queue.popleft();offers={}
            for v,eid,sign in adj[u]:
                if v in prev:continue
                avail=a[eid][2]-flow[eid] if sign==1 else flow[eid]
                if avail:
                    prop=(eid,sign,avail)
                    if v not in offers or prop<offers[v]:offers[v]=prop
            parts=gather((len(adj[u]),offers));work+=sum(x[0] for x in parts)
            if work>limit:raise ValueError('flow cut work limit exceeded')
            merged={}
            for _,part in parts:
                for v,prop in part.items():
                    if v not in merged or prop<merged[v]:merged[v]=prop
            for v,(eid,sign,avail) in sorted(merged.items()):prev[v]=(u,eid,sign,avail);queue.append(v)
        if t not in prev:return sum(1<<v for v in prev)
        path=[];delta=d-sent;v=t
        while v!=s:
            u,eid,sign,avail=prev[v];delta=min(delta,avail);path.append((eid,sign));v=u
        for eid,sign in path:
            if eid%P==rank:flow[eid]+=sign*delta
        sent+=delta
    return None


def verify_distributed_flow_infeasibility_cut_dev(n,m,local_edges,source,sink,demand,cut,*,comm=None,max_workspace_bytes=_CAP):
    """Independent exact rank-local crossing-capacity sum."""
    rank,P,N,M,s,t,d,a=_cut_inputs(n,m,local_edges,source,sink,demand,comm,max_workspace_bytes)
    c=_collective(comm,lambda:_nat(cut,0,(1<<N)-1));_same(comm,c)
    if not c>>s&1 or c>>t&1:return False
    k=sum(cap for u,v,cap in a.values() if c>>u&1 and not c>>v&1)
    return sum([k] if comm is None else comm.allgather(k))<d


@dataclass(frozen=True,slots=True)
class PrefixCDCLDEVResult:
    status:str
    assignment:int|None
    depth:int
    proofs:tuple


def _prefix_cnf(cnf,depth,task,cap):
    from .stage71_paged_cnf_dev import _PagedCNF
    if isinstance(cnf,_PagedCNF):return cnf.prefix(depth,task,cap)
    def clauses():
        for p,q in cnf.clauses:yield tuple(j+1 for j in _bits(p))+tuple(-j-1 for j in _bits(q))
        for j in range(depth):yield (j+1 if task>>j&1 else -j-1,)
    return CNFDEV(cnf.n,clauses(),clause_count=len(cnf.clauses)+depth,max_literals=2*cnf.n*len(cnf.clauses)+depth,max_workspace_bytes=cap)


def distributed_prefix_cdcl_dev(cnf,*,depth=2,comm=None,max_clause_visits=10_000_000,max_learned=10000,max_workspace_bytes=_CAP):
    """Static prefix tasks with local watched CDCL. Replicated input and gathered
    UNSAT proofs; intentionally bounded alternative to persistent shard search.
    Per-task limits; no clause sharing or dynamic stealing.
    """
    from .combinatorial_dev import verify_sat_assignment_dev
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def admission():
        if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
        d=_nat(depth,0,min(12,cnf.n));k=_nat(max_learned,1);v=_nat(max_clause_visits,1)
        # Aggregate proof/wire copies included; per-task solver cap also checked.
        _guard(max_workspace_bytes,32768+3*cnf.logical_bytes+1024*cnf.n+512*len(cnf.clauses)+((1<<d)*k*4)*(256+4*((cnf.n+7)//8)))
        return d,k,v
    d,k,v=_collective(comm,admission)
    # Full tuple signature is bounded by the input admission, but avoid transferring
    # clauses by hashing their canonical fixed-width representation.
    from hashlib import sha256
    w=max(1,(cnf.n+7)//8);h=sha256(cnf.n.to_bytes(4,'little'))
    for p,q in cnf.clauses:h.update(p.to_bytes(w,'little'));h.update(q.to_bytes(w,'little'))
    _same(comm,(h.hexdigest(),d,k,v))
    def local():
        results=[]
        for task in range(rank,1<<d,P):
            c=_prefix_cnf(cnf,d,task,max_workspace_bytes);r=solve_watched_cdcl_dev(c,max_clause_visits=v,max_learned=k,max_workspace_bytes=max_workspace_bytes)
            results.append((task,r))
            if r.status=='SAT':break
        return results
    local_results=_collective(comm,local);parts=[local_results] if comm is None else comm.allgather(local_results)
    all_results=sorted((x for part in parts for x in part),key=lambda x:x[0])
    for _,r in all_results:
        if r.status=='SAT':
            if not verify_sat_assignment_dev(cnf,r.assignment):raise ArithmeticError('invalid SAT witness')
            return PrefixCDCLDEVResult('SAT',r.assignment,d,())
    if len(all_results)==1<<d and all(r.status=='UNSAT' for _,r in all_results):return PrefixCDCLDEVResult('UNSAT',None,d,tuple(all_results))
    return PrefixCDCLDEVResult('LIMIT',None,d,())


def verify_prefix_cdcl_dev(cnf,result,*,max_clause_visits=100_000_000,max_learned=100_000,max_workspace_bytes=_CAP):
    """Independent CPU replay of every disjoint prefix refutation, or SAT witness."""
    from .stage71_proof_search_dev import verify_cdcl_dev
    from .combinatorial_dev import verify_sat_assignment_dev
    if not isinstance(cnf,CNFDEV) or not isinstance(result,PrefixCDCLDEVResult):return False
    try:
        d=_nat(result.depth,0,min(12,cnf.n));k=_nat(max_learned,1)
        if result.status=='SAT':return not result.proofs and verify_sat_assignment_dev(cnf,result.assignment)
        if result.status!='UNSAT' or result.assignment is not None or len(result.proofs)!=1<<d:return False
        for i,(task,r) in enumerate(result.proofs):
            if task!=i or not isinstance(r,CDCLDEVResult) or r.status!='UNSAT' or len(r.proof)>k:return False
            if not verify_cdcl_dev(_prefix_cnf(cnf,d,task,max_workspace_bytes),r,max_clause_visits=max_clause_visits,max_learned=k,max_workspace_bytes=max_workspace_bytes):return False
        return True
    except (TypeError,ValueError,MemoryError):return False
