"""Stage 71R exact bounded combinatorial candidates and independent proof replay.
DEV only. CPU Python integer bitsets; no runtime certification or coupled MPI.
Logical workspace estimates exclude caller objects, interpreter and allocator overhead.
"""
from __future__ import annotations
from dataclasses import dataclass
from operator import index
from time import monotonic
from math import isfinite
from itertools import islice
from .graph_theory_dev import GraphCSRDEV

_CAP=256*1024**2

def _nat(x,minimum=0,maximum=None):
    if isinstance(x,bool): raise TypeError('integer required')
    x=index(x)
    if x<minimum or (maximum is not None and x>maximum): raise ValueError('integer outside limits')
    return x

def _guard(cap,need):
    if need>_nat(cap,1): raise MemoryError('logical workspace admission exceeded')

def _deadline(seconds):
    if seconds is None:return float('inf')
    seconds=float(seconds)
    if not isfinite(seconds) or seconds<=0:raise ValueError('positive finite time limit required')
    return monotonic()+seconds

def _bits(mask):
    while mask:
        b=mask&-mask;yield b.bit_length()-1;mask^=b

class CNFDEV:
    """Immutable bounded CNF, literals ±1..n; empty clause allowed; duplicates removed.
    Tautological clauses retained, not used as unit/conflict witnesses.
    """
    __slots__=('n','clauses','max_workspace_bytes','_sealed')
    def __setattr__(self,k,v):
        if getattr(self,'_sealed',False):raise AttributeError('immutable CNF')
        object.__setattr__(self,k,v)
    def __delattr__(self,k):raise AttributeError('immutable CNF')
    def __init__(self,n,clauses,*,clause_count,max_literals=1_000_000,max_workspace_bytes=_CAP):
        n=_nat(n,0,4096);m=_nat(clause_count,0,1_000_000);lim=_nat(max_literals,0)
        w=64+(n+7)//8
        _guard(max_workspace_bytes,4096+160*m+4*w*m)
        out=[];seen=0;it=iter(clauses)
        for _ in range(m):
            try:cl=next(it)
            except StopIteration as exc:raise ValueError('too few clauses') from exc
            p=q=0
            for lit in cl:
                if isinstance(lit,bool):raise TypeError('integer literal required')
                lit=index(lit);seen+=1
                if seen>lim:raise ValueError('literal count limit exceeded')
                if not 1<=abs(lit)<=n:raise ValueError('invalid literal')
                if lit>0:p|=1<<(lit-1)
                else:q|=1<<(-lit-1)
            out.append((p,q))
        sentinel=object()
        if next(it,sentinel) is not sentinel:raise ValueError('too many clauses')
        self.n=n;self.clauses=tuple(out);self.max_workspace_bytes=_nat(max_workspace_bytes,1);self._sealed=True
    @property
    def logical_bytes(self):return 4096+len(self.clauses)*(160+4*(64+(self.n+7)//8))

def _assume(cnf,assumptions):
    t=f=0
    for i,lit in enumerate(assumptions):
        if i>=cnf.n:raise ValueError('too many assumptions')
        if isinstance(lit,bool):raise TypeError('integer literal required')
        lit=index(lit)
        if not 1<=abs(lit)<=cnf.n:raise ValueError('invalid assumption')
        b=1<<(abs(lit)-1)
        if (t|f)&b:raise ValueError('duplicate or contradictory assumption')
        if lit>0:t|=b
        else:f|=b
    return t,f

@dataclass(frozen=True,slots=True)
class SATSearchDEVResult:
    status:str
    assignment:int|None
    proof:tuple
    steps:int
    clause_visits:int


def verify_sat_assignment_dev(cnf,assignment,*,assumptions=()):
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    t,f=_assume(cnf,assumptions);x=_nat(assignment,0,(1<<cnf.n)-1)
    return (x&t)==t and not (x&f) and all((p&x) or (q&~x) for p,q in cnf.clauses)


def _scan_clauses(cnf,t,f,allowance,end=float('inf'),offset=0):
    """Shared deterministic clause scan, with explicit visit accounting."""
    used=t|f; unit=None; conflict=None; branch=0; visits=0
    for i,(p,q) in enumerate(cnf.clauses):
        if visits>=allowance or ((offset+visits)&1023)==0 and monotonic()>=end:
            return conflict,unit,branch,visits,True
        visits+=1
        if p&q or p&t or q&f:continue
        a=(p|q)&~used
        if not a:conflict=i;break
        if not branch:branch=a&-a
        if unit is None and not a&(a-1):unit=(i,a,bool(p&a))
    return conflict,unit,branch,visits,False


def solve_sat_dev(cnf,*,assumptions=(),max_steps=100_000,max_clause_visits=10_000_000,max_proof_tokens=100_000,seconds=None,max_workspace_bytes=_CAP):
    """DPLL with unit propagation and chronological DFS. Tokens: split +v (1-based),
    unit -(clause+1), conflict n+1+clause. True branch first. UNSAT_CANDIDATE
    needs independent complete proof replay; LIMIT has no exclusion claim.
    """
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    ms=_nat(max_steps,1);mv=_nat(max_clause_visits,1);mp=_nat(max_proof_tokens,1)
    n=cnf.n;w=64+(n+7)//8
    _guard(min(cnf.max_workspace_bytes,_nat(max_workspace_bytes,1)),cnf.logical_bytes+256+(n+1)*(160+4*w)+96*mp)
    start=_assume(cnf,assumptions);stack=[start];proof=[];steps=visits=0;end=_deadline(seconds)
    while stack:
        if steps>=ms or len(proof)>=mp or monotonic()>=end:return SATSearchDEVResult('LIMIT',None,(),steps,visits)
        t,f=stack.pop();steps+=1;used=t|f;unit=None;conflict=None;branch=0
        conflict,unit,branch,scanned,limited=_scan_clauses(cnf,t,f,mv-visits,end,visits)
        visits+=scanned
        if limited:return SATSearchDEVResult('LIMIT',None,(),steps,visits)
        if conflict is not None:proof.append(n+1+conflict);continue
        if unit is not None:
            i,b,positive=unit;proof.append(-i-1);stack.append((t|b,f) if positive else (t,f|b));continue
        if not branch:return SATSearchDEVResult('SAT_CANDIDATE',t,(),steps,visits)
        proof.append(branch.bit_length());stack.append((t,f|branch));stack.append((t|branch,f))
    return SATSearchDEVResult('UNSAT_CANDIDATE',None,tuple(proof),steps,visits)


def verify_unsat_proof_dev(cnf,proof,*,assumptions=(),max_tokens=100_000,max_workspace_bytes=_CAP):
    """Independent local logical checker. No solver heuristic is trusted.
    Each split covers both truth values; unit is a necessary consequence;
    every terminal branch must falsify an original clause. Incomplete => False.
    """
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    n=cnf.n;cap=_nat(max_tokens,1);w=64+(n+7)//8
    _guard(min(cnf.max_workspace_bytes,_nat(max_workspace_bytes,1)),cnf.logical_bytes+(n+1)*(160+4*w)+4096)
    stack=[_assume(cnf,assumptions)]
    for i,token in enumerate(proof):
        if i>=cap or not stack or isinstance(token,bool):return False
        try:token=index(token)
        except TypeError:return False
        t,f=stack.pop()
        if 1<=token<=n:
            b=1<<(token-1)
            if (t|f)&b:return False
            stack.append((t,f|b));stack.append((t|b,f));continue
        j=-token-1 if token<0 else token-n-1
        if token==0 or not 0<=j<len(cnf.clauses):return False
        p,q=cnf.clauses[j]
        if p&q or p&t or q&f:return False
        a=(p|q)&~(t|f)
        if token<0:
            if not a or a&(a-1):return False
            stack.append((t|a,f) if p&a else (t,f|a))
        elif a:return False
    return not stack


def _adj(graph,independent,cap,extra=0):
    if not isinstance(graph,GraphCSRDEV) or graph.directed:raise ValueError('undirected GraphCSRDEV required')
    n=_nat(graph.n,0,4096);w=64+(n+7)//8
    _guard(min(graph.max_workspace_bytes,_nat(cap,1)),graph.storage_bytes+(n+1)*(384+8*w)+extra+4096)
    allmask=(1<<n)-1;adj=[]
    for u in range(n):
        b=0
        for v,_ in graph.neighbors(u):b|=1<<v
        adj.append((allmask^b^(1<<u)) if independent else b)
    return adj

def _color(P,adj):
    k=0
    while P:
        k+=1;available=P
        while available:
            b=available&-available;P^=b;available&=~(b|adj[b.bit_length()-1])
    return k

def _checked_color(P,adj):
    # Independently construct and check a proper color partition.
    todo=P;k=0;covered=0
    while todo:
        group=0;scan=todo
        for v in _bits(scan):
            b=1<<v
            if not (adj[v]&group):group|=b
        if not group or group&covered or group&~P:raise ArithmeticError('invalid partition')
        for v in _bits(group):
            if adj[v]&group:raise ArithmeticError('invalid color class')
        todo^=group;covered|=group;k+=1
    if covered!=P:raise ArithmeticError('incomplete partition')
    return k

@dataclass(frozen=True,slots=True)
class CliqueSearchDEVResult:
    status:str
    vertices:tuple
    lower:int
    upper:int
    proof:tuple
    nodes:int
    independent:bool


def solve_max_clique_dev(graph,*,independent=False,max_nodes=100_000,max_proof_tokens=100_000,seconds=None,max_workspace_bytes=_CAP):
    """Bitset include/exclude B&B; greedy proper coloring bounds each subtree.
    A completed proof is replayable with the FINAL incumbent. Complement mode
    solves independent set. Upper bound on LIMIT is root coloring (not measured).
    """
    if not isinstance(independent,bool):raise TypeError('bool required')
    limit=_nat(max_nodes,1);mp=_nat(max_proof_tokens,1)
    adj=_adj(graph,independent,max_workspace_bytes,96*mp);P=(1<<graph.n)-1
    root=_color(P,adj);stack=[(0,P)];best=0;proof=[];nodes=0;end=_deadline(seconds)
    while stack:
        if nodes>=limit or len(proof)>=mp or monotonic()>=end:
            return CliqueSearchDEVResult('LIMIT',tuple(_bits(best)),best.bit_count(),root,(),nodes,independent)
        S,P=stack.pop();nodes+=1
        if S.bit_count()>best.bit_count():best=S
        if S.bit_count()+_color(P,adj)<=best.bit_count():proof.append(0);continue
        b=P&-P;v=b.bit_length()-1;proof.append(v+1)
        Q=P^b;stack.append((S,Q));stack.append((S|b,Q&adj[v]))
    k=best.bit_count()
    return CliqueSearchDEVResult('OPTIMAL_CANDIDATE',tuple(_bits(best)),k,k,tuple(proof),nodes,independent)


def verify_clique_witness_dev(graph,vertices,*,independent=False):
    if not isinstance(graph,GraphCSRDEV) or graph.directed or not isinstance(independent,bool):return False
    # Bounded witness materialization.
    graph._guard(160*(graph.n+1))
    seq=[];seen=set()
    for v in vertices:
        if len(seq)>=graph.n:return False
        try:v=_nat(v,0,graph.n-1)
        except (ValueError,TypeError):return False
        if v in seen:return False
        for u in seq:
            if (graph.edge_weight(u,v) is not None)==independent:return False
        seen.add(v);seq.append(v)
    return True


def verify_clique_optimum_dev(graph,result,*,max_tokens=100_000,max_workspace_bytes=_CAP):
    if not isinstance(result,CliqueSearchDEVResult) or result.status!='OPTIMAL_CANDIDATE':return False
    adj=_adj(graph,result.independent,max_workspace_bytes)
    if not verify_clique_witness_dev(graph,result.vertices,independent=result.independent):return False
    k=len(result.vertices)
    if result.lower!=k or result.upper!=k:return False
    stack=[(0,(1<<graph.n)-1)]
    cap=_nat(max_tokens,1)
    for i,t in enumerate(result.proof):
        if i>=cap or not stack or isinstance(t,bool):return False
        try:t=index(t)
        except TypeError:return False
        S,P=stack.pop()
        if t==0:
            if S.bit_count()+_checked_color(P,adj)>k:return False
        else:
            if not 1<=t<=graph.n:return False
            b=1<<(t-1)
            if not P&b:return False
            Q=P^b;stack.append((S,Q));stack.append((S|b,Q&adj[t-1]))
    return not stack


def greedy_graph_coloring_dev(graph,*,max_workspace_bytes=_CAP):
    """Deterministic degree-first first-fit, not optimal coloring."""
    adj=_adj(graph,False,max_workspace_bytes);n=graph.n;colors=[-1]*n
    for v in sorted(range(n),key=lambda x:(-adj[x].bit_count(),x)):
        used=0
        for u in _bits(adj[v]):
            if colors[u]>=0:used|=1<<colors[u]
        colors[v]=((~used)&(used+1)).bit_length()-1
    return tuple(colors)


def verify_graph_coloring_dev(graph,colors):
    if not isinstance(graph,GraphCSRDEV) or graph.directed or len(colors)!=graph.n:return False
    try:
        if any(_nat(c,0,max(0,graph.n-1))!=c for c in colors):return False
    except (TypeError,ValueError):return False
    return all(colors[u]!=colors[v] for u,v,_ in graph.arcs())

@dataclass(frozen=True,slots=True)
class SubsetSumDEVResult:
    status:str
    indices:tuple
    target:int


def _weights(values,target,cap,history):
    n=_nat(len(values),0,100_000);target=_nat(target,0,10_000_000)
    # CPython integer digit padding plus transient shift, snapshots and input tuple.
    w=128+((target+30)//30)*4
    _guard(cap,4096+128*n+(n+5 if history else 5)*w)
    a=tuple(_nat(x,0,2**63-1) for x in islice(iter(values),n+1))
    if len(a)!=n:raise ValueError('length changed')
    return a,target


def subset_sum_dev(values,target,*,max_workspace_bytes=_CAP,max_bit_work=100_000_000_000):
    """Exact nonnegative 0/1 subset sum. Pseudopolynomial bitset DP; retained
    prefix snapshots for witness reconstruction, separately admitted memory.
    """
    a,t=_weights(values,target,max_workspace_bytes,True)
    if len(a)*(t+1)>_nat(max_bit_work,1):return SubsetSumDEVResult('LIMIT',(),t)
    mask=(1<<(t+1))-1;reach=1;hist=[reach]
    for x in a:
        if x<=t:reach|=(reach<<x)&mask
        hist.append(reach)
    if not (reach>>t)&1:return SubsetSumDEVResult('INFEASIBLE_CANDIDATE',(),t)
    out=[];r=t
    for i in range(len(a)-1,-1,-1):
        if (hist[i]>>r)&1:continue
        r-=a[i];out.append(i)
    if r:raise ArithmeticError('witness reconstruction failed')
    return SubsetSumDEVResult('FEASIBLE_CANDIDATE',tuple(reversed(out)),t)


def verify_subset_sum_dev(values,result,*,max_workspace_bytes=_CAP,max_bit_work=100_000_000_000):
    if not isinstance(result,SubsetSumDEVResult):return False
    a,t=_weights(values,result.target,max_workspace_bytes,False)
    if result.status=='FEASIBLE_CANDIDATE':
        prev=-1;s=0
        for i in result.indices:
            try:i=_nat(i,0,len(a)-1)
            except (ValueError,TypeError):return False
            if i<=prev:return False
            s+=a[i];prev=i
        return s==t
    if result.status!='INFEASIBLE_CANDIDATE' or result.indices:return False
    if len(a)*(t+1)>_nat(max_bit_work,1):return False
    mask=(1<<(t+1))-1;reach=1
    for x in a:
        if x<=t:reach|=(reach<<x)&mask
    return not ((reach>>t)&1)

@dataclass(frozen=True,slots=True)
class MaxFlowDEVResult:
    status:str
    value:int
    flows:tuple
    cut:tuple
    work:int


def max_flow_dev(graph,source,sink,*,max_work=10_000_000,seconds=None,max_workspace_bytes=_CAP):
    """Sparse iterative Dinic on directed integer-capacity graph; independent
    reverse arcs even for antiparallel original arcs. Work limits count scans.
    Returns feasible flow on LIMIT, no optimality claim. Exact integer sums.
    """
    from collections import deque
    if not isinstance(graph,GraphCSRDEV) or not graph.directed:raise ValueError('directed GraphCSRDEV required')
    s=graph._vertex(source);t=graph._vertex(sink)
    if s==t:raise ValueError('distinct terminals required')
    n=graph.n;m=graph.arc_count;cap=min(graph.max_workspace_bytes,_nat(max_workspace_bytes,1))
    _guard(cap,graph.storage_bytes+512*(n+1)+640*m+4096)
    limit=_nat(max_work,1);end=_deadline(seconds)
    adj=[[] for _ in range(n)];dst=[];res=[];original=[]
    for u,v,c in graph.arcs():
        if c<0:raise ValueError('negative capacity')
        j=len(dst);adj[u].append(j);adj[v].append(j+1);dst.extend((v,u));res.extend((c,0));original.append(c)
    work=0;value=0
    def finish(status,cut=()):
        return MaxFlowDEVResult(status,value,tuple(c-res[2*i] for i,c in enumerate(original)),tuple(cut),work)
    def tick():
        nonlocal work
        if work>=limit or (work&1023)==0 and monotonic()>=end:return False
        work+=1;return True
    while True:
        level=[-1]*n;level[s]=0;q=deque([s])
        while q:
            u=q.popleft()
            for e in adj[u]:
                if not tick():return finish('LIMIT')
                v=dst[e]
                if res[e]>0 and level[v]<0:level[v]=level[u]+1;q.append(v)
        if level[t]<0:return finish('OPTIMAL_CANDIDATE',(i for i in range(n) if level[i]>=0))
        cur=[0]*n;path=[];u=s
        while True:
            if monotonic()>=end:return finish('LIMIT')
            if u==t:
                # Augment atomically: no resource interruption inside update.
                if len(path)>limit-work:return finish('LIMIT')
                amount=min(res[e] for e in path)
                for e in path:res[e]-=amount;res[e^1]+=amount
                work+=len(path);value+=amount;path.clear();u=s;continue
            if cur[u]>=len(adj[u]):
                level[u]=-1
                if not path:break
                e=path.pop();u=dst[e^1];cur[u]+=1;continue
            if not tick():return finish('LIMIT')
            e=adj[u][cur[u]];v=dst[e]
            if res[e]>0 and level[v]==level[u]+1:path.append(e);u=v
            else:cur[u]+=1


def verify_max_flow_dev(graph,source,sink,result,*,max_workspace_bytes=_CAP):
    """Exact capacity/conservation and matching cut upper bound. LIMIT checks
    only feasibility; returns (feasible, optimal). Flow order = graph.arcs().
    """
    if not isinstance(graph,GraphCSRDEV) or not graph.directed or not isinstance(result,MaxFlowDEVResult):return False,False
    s=graph._vertex(source);t=graph._vertex(sink);n=graph.n
    if s==t or len(result.flows)!=graph.arc_count or result.status not in ('LIMIT','OPTIMAL_CANDIDATE'):return False,False
    _guard(min(graph.max_workspace_bytes,_nat(max_workspace_bytes,1)),graph.storage_bytes+256*(n+1)+4096)
    bal=[0]*n
    try:
        value=_nat(result.value,0)
        for (u,v,c),f in zip(graph.arcs(),result.flows):
            f=_nat(f,0,c);bal[u]-=f;bal[v]+=f
    except (ValueError,TypeError):return False,False
    if any(x!=(-value if i==s else value if i==t else 0) for i,x in enumerate(bal)):return False,False
    if result.status=='LIMIT':return True,False
    side=bytearray(n)
    try:
        for u in result.cut:
            u=_nat(u,0,n-1)
            if side[u]:return True,False
            side[u]=1
    except (ValueError,TypeError):return True,False
    if not side[s] or side[t]:return True,False
    return True,sum(c for u,v,c in graph.arcs() if side[u] and not side[v])==value
