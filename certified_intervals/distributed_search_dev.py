"""Stage 71R-D1: coordinated bounded SAT and clique search. DEV only.
Replicated immutable input, rank-local resumable DFS, collective epoch scheduling.
No collective inside a task or proof callback; no gathered proof trees.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from time import monotonic
from functools import lru_cache
from importlib import resources
from itertools import islice
from .advanced_quantum_dev import _collective, _same
from .combinatorial_dev import (CNFDEV, _nat, _guard, _assume, _bits, _adj, _color,
    _checked_color, _deadline, verify_sat_assignment_dev, verify_unsat_proof_dev,
    verify_clique_witness_dev)
from .gpu_graph_bitset_dev import GPUCNFDEV, _device, _module, _pack, _launch, _NAMES

_CAP=256*1024**2

@dataclass(frozen=True, slots=True)
class DistributedSearchDEVResult:
    status: str
    assignment: int | None
    vertices: tuple
    lower: int | None
    upper: int | None
    tasks_total: int
    tasks_closed: int
    tasks_limited: int
    epochs: int
    nodes: int
    clause_visits: int
    verification_certified: bool = False


def _prefix(n,depth,task):
    return tuple(i+1 if task>>i&1 else -i-1 for i in range(depth))


def _fingerprint(model,kind):
    h=sha256();h.update(kind.encode());h.update(model.n.to_bytes(8,'little'))
    if kind=='sat':
        w=max(1,(model.n+7)//8);h.update(len(model.clauses).to_bytes(8,'little'))
        for p,q in model.clauses:h.update(p.to_bytes(w,'little'));h.update(q.to_bytes(w,'little'))
    else:
        for a in (model.indptr,model.indices,model.weights):
            # Same logical integer representation across native endian/index width.
            h.update(len(a).to_bytes(8,'little'))
            for x in a:h.update(int(x).to_bytes(8,'little',signed=True))
    return h.hexdigest()


def _best(a,b):
    return max((a,b),key=lambda x:(x.bit_count(),-x))


def _clique_root(adj,v):
    return 1<<v,adj[v]&~((1<<(v+1))-1)


def _replay(adj,v,proof,bound,cap):
    stack=[_clique_root(adj,v)]
    for j,t in enumerate(proof):
        if j>=cap or not stack:return False
        try:t=_nat(t,0,len(adj))
        except (ValueError,TypeError):return False
        S,P=stack.pop()
        if not t:
            if S.bit_count()+_checked_color(P,adj)>bound:return False
        else:
            b=1<<(t-1)
            if not P&b:return False
            Q=P^b;stack.append((S,Q));stack.append((S|b,Q&adj[t-1]))
    return not stack


def verify_distributed_clique_task_dev(graph,task,incumbent,proof,*,independent=False,max_tokens=100_000,max_workspace_bytes=_CAP):
    """Verify exclusion of all larger cliques with minimum vertex task.
    Global proof requires all tasks 0..n-1 and one feasible final incumbent.
    """
    v=_nat(task,0,graph.n-1);mp=_nat(max_tokens,1)
    incumbent=tuple(islice(iter(incumbent),graph.n+1))
    if not verify_clique_witness_dev(graph,incumbent,independent=independent):return False
    adj=_adj(graph,independent,max_workspace_bytes)
    return _replay(adj,v,proof,len(incumbent),mp)


def verify_distributed_search_cover_dev(model,receipts,*,comm=None,kind='sat',prefix_depth=0,incumbent=(),independent=False,max_tokens=100_000,max_workspace_bytes=_CAP):
    """Independent CPU/MPI replay of rank-local streamed receipts.
    Receipt format is (task, proof, witness_at_closure), as emitted by on_proof.
    Ignore intermediate witnesses; replay every clique proof against the supplied
    final feasible incumbent. Exact coverage bitmap rejects duplicates/omissions.
    No proof tree gather; receipts may be redistributed across ranks.
    """
    from .graph_theory_dev import GraphCSRDEV
    size=1 if comm is None else comm.Get_size()
    def prepare():
        if kind not in ('sat','clique') or not isinstance(model,CNFDEV if kind=='sat' else GraphCSRDEV):raise ValueError('invalid model or kind')
        if not isinstance(independent,bool):raise TypeError('bool required')
        n=_nat(model.n,0,4096);d=_nat(prefix_depth,0,min(n,16));mp=_nat(max_tokens,1);cap=min(_nat(max_workspace_bytes,1),model.max_workspace_bytes)
        total=1<<d if kind=='sat' else n;w=64+(n+7)//8
        base=model.logical_bytes if kind=='sat' else model.storage_bytes
        _guard(cap,base+8192+(n+1)*(384+8*w)+size*(1024+2*((total+7)//8)))
        final=() if kind=='sat' else tuple(islice(iter(incumbent),n+1))
        return n,d,total,mp,cap,final,_fingerprint(model,kind)
    n,d,total,mp,cap,final,digest=_collective(comm,prepare)
    _same(comm,(kind,independent,n,d,total,mp,cap,final,digest))
    def replay():
        adj=None
        if kind=='clique':
            if not verify_clique_witness_dev(model,final,independent=independent):return -1
            adj=_adj(model,independent,cap)
        seen=0
        for i,record in enumerate(receipts):
            if i>=total:return -1
            try:
                task,proof,_=record;task=_nat(task,0,total-1)
            except (ValueError,TypeError):return -1
            b=1<<task
            if seen&b:return -1
            ok=verify_unsat_proof_dev(model,proof,assumptions=_prefix(n,d,task),max_tokens=mp,max_workspace_bytes=cap) if kind=='sat' else _replay(adj,task,proof,len(final),mp)
            if not ok:return -1
            seen|=b
        return seen
    mask=_collective(comm,replay);masks=[mask] if comm is None else comm.allgather(mask);seen=0
    for b in masks:
        if b<0 or seen&b:return False
        seen|=b
    return seen==(1<<total)-1


@lru_cache(maxsize=8)
def _color_kernel(device):
    import cupy as cp
    with cp.cuda.Device(device):
        return cp.RawKernel(resources.files('certified_intervals').joinpath('gpu','distributed_search_dev.cu').read_text(), 'cbi_search_color',options=('--std=c++14',),backend='nvrtc')


class _GPUColor:
    def __init__(self,adj,device):
        np,cp,device=_device(device);self.np=np;self.cp=cp;self.device=device;self.words=max(1,(len(adj)+63)//64)
        a=np.empty((len(adj),self.words),dtype=np.uint64)
        for i,row in enumerate(adj):_pack(np,a,i,self.words,row)
        with cp.cuda.Device(device):
            self.rows=cp.asarray(a);self.p=cp.empty(self.words,dtype=cp.uint64);self.out=cp.empty(1,dtype=cp.int32);cp.cuda.get_current_stream().synchronize()
        self.host=np.empty((1,self.words),dtype=np.uint64)
    def __call__(self,P):
        np,cp=self.np,self.cp
        with cp.cuda.Device(self.device):
            _pack(np,self.host,0,self.words,P);self.p.set(self.host[0]);_color_kernel(self.device)((1,),(64,),(self.rows,self.p,np.int32(self.words),self.out));k=int(self.out.item())
        if not 0<=k<=P.bit_count():raise ArithmeticError('invalid device coloring count')
        return k


class _GPUScan:
    def __init__(self,cnf,device,cap):
        self.g=GPUCNFDEV(cnf,gpu_device=device,max_workspace_bytes=cap);g=self.g;np,cp=g.np,g.cp
        self.host=np.empty((2,g.words),dtype=np.uint64)
        with cp.cuda.Device(g.device):self.tf=cp.empty((2,g.words),dtype=cp.uint64);self.out=cp.empty(3,dtype=cp.int32)
    def __call__(self,t,f):
        g=self.g;np,cp=g.np,g.cp;m=len(g.cnf.clauses);L=g.words
        with cp.cuda.Device(g.device):
            _pack(np,self.host,0,L,t);_pack(np,self.host,1,L,f);self.tf.set(self.host);self.out.fill(m)
            _launch(_module(g.device).get_function(_NAMES[1]),m,(g.masks,self.tf[0],self.tf[1],np.uint32(m),np.uint32(L),self.out))
            c,u,b=map(int,cp.asnumpy(self.out))
        if not all(0<=x<=m for x in (c,u,b)):raise ArithmeticError('invalid device scan')
        return c,u,b


def _cpu_scan(cnf,t,f):
    m=len(cnf.clauses);c=u=b=m
    for i,(p,q) in enumerate(cnf.clauses):
        if p&q or p&t or q&f:continue
        a=(p|q)&~(t|f)
        if not a:c=i;break
        if b==m:b=i
        if u==m and not a&(a-1):u=i
    return c,u,b


def _sat_step(cnf,stack,proof,scan):
    t,f=stack.pop();m=len(cnf.clauses);c,u,b=scan(t,f)
    j=c if c<m else u if u<m else b
    if j==m:
        if not verify_sat_assignment_dev(cnf,t):raise ArithmeticError('false SAT witness')
        return t
    p,q=cnf.clauses[j];a=(p|q)&~(t|f)
    if p&q or p&t or q&f:raise ArithmeticError('invalid clause selection')
    if c<m:
        if a:raise ArithmeticError('invalid conflict')
        proof.append(cnf.n+1+c)
    elif u<m:
        if not a or a&(a-1):raise ArithmeticError('invalid unit')
        proof.append(-u-1);stack.append((t|a,f) if p&a else (t,f|a))
    else:
        if not a:raise ArithmeticError('invalid split')
        a&=-a;proof.append(a.bit_length());stack.append((t,f|a));stack.append((t|a,f))
    return None


class DistributedSearchDEV:
    """One rank per CPU/GPU worker. Fixed disjoint task roots, dynamic idle dispatch.
    All ranks supply identical immutable model and controls. Use dedicated comm.
    Bounded per-task DFS stack/proof, epoch quanta, no full proof gather.
    on_proof(task, proof, witness) optional rank-local sink; must not call MPI.
    No runtime certificate; proof-checked candidate statuses are DEV only.
    """
    certified=False
    def __init__(self,*,comm=None,backend='cpu',gpu_device=None,max_workspace_bytes=_CAP):
        self.comm=comm;self.rank=0 if comm is None else comm.Get_rank();self.size=1 if comm is None else comm.Get_size()
        def check():
            self.cap=_nat(max_workspace_bytes,1);self.backend=backend;self.device=gpu_device
            if backend not in ('cpu','gpu'):raise ValueError('cpu or gpu required')
            _guard(self.cap,4096+1024*self.size)
            return backend,self.cap
        _same(comm,_collective(comm,check))

    def sat(self,cnf,*,prefix_depth=None,quantum=128,max_epochs=100_000,max_task_nodes=100_000,max_task_clause_visits=10_000_000,max_proof_tokens=100_000,seconds=None,on_proof=None):
        return self._run(cnf,'sat',False,prefix_depth,quantum,max_epochs,max_task_nodes,max_task_clause_visits,max_proof_tokens,seconds,on_proof)

    def clique(self,graph,*,independent=False,quantum=128,max_epochs=100_000,max_task_nodes=100_000,max_proof_tokens=100_000,seconds=None,on_proof=None):
        return self._run(graph,'clique',independent,None,quantum,max_epochs,max_task_nodes,1,max_proof_tokens,seconds,on_proof)

    def _run(self,model,kind,independent,depth,quantum,max_epochs,max_task_nodes,max_task_clause_visits,max_proof_tokens,seconds,sink):
        comm=self.comm;is_sat=kind=='sat'
        def prepare():
            from .graph_theory_dev import GraphCSRDEV
            if not isinstance(model,CNFDEV if is_sat else GraphCSRDEV):raise TypeError('invalid model')
            if not isinstance(independent,bool) or (not is_sat and model.directed):raise ValueError('invalid graph mode')
            n=_nat(model.n,0,4096);q=_nat(quantum,1,100_000);ep=_nat(max_epochs,1);mn=_nat(max_task_nodes,1);mv=_nat(max_task_clause_visits,1);mp=_nat(max_proof_tokens,1)
            d=min(n,16,(8*self.size-1).bit_length()) if depth is None else _nat(depth,0,min(n,16))
            if not is_sat:d=0
            w=64+(n+7)//8;cap=min(self.cap,model.max_workspace_bytes)
            base=model.logical_bytes if is_sat else model.storage_bytes
            extra=8192+96*mp+(n+1)*(384+12*w)+self.size*(1024+4*w)
            # Two CPU adjacency copies (candidate and independent replay), GPU masks/staging.
            gpu=(32*len(model.clauses)*max(1,(n+63)//64) if is_sat else 16*n*max(1,(n+63)//64)) if self.backend=='gpu' else 0
            _guard(cap,base+extra+gpu)
            if sink is not None and not callable(sink):raise TypeError('proof sink must be callable')
            _deadline(seconds)
            return n,d,q,ep,mn,mv,mp,cap,_fingerprint(model,kind),kind,independent,seconds
        n,d,q,ep,mn,mv,mp,cap,digest,_,_,_=_collective(comm,prepare)
        _same(comm,(n,d,q,ep,mn,mv,mp,cap,digest,kind,independent,seconds))
        def setup():
            if is_sat:return (_GPUScan(model,self.device,cap) if self.backend=='gpu' else lambda t,f:_cpu_scan(model,t,f)),None,None,None
            adj=_adj(model,independent,cap);proof_adj=_adj(model,independent,cap)
            return None,adj,proof_adj,_GPUColor(adj,self.device) if self.backend=='gpu' else lambda P:_color(P,adj)
        scan,adj,proof_adj,color=_collective(comm,setup)
        total=1<<d if is_sat else n;end=_deadline(seconds);next_task=0;idle=[True]*self.size
        task=None;stack=[];proof=[];tn=tv=0;nodes=visits=closed=limited=epochs=0;best=0;checked_best=0;assignment=None
        for epoch in range(ep):
            # All ranks compute identical dispatch from previous epoch reports.
            for r,free in enumerate(idle):
                if free and next_task<total:
                    if r==self.rank:
                        task=next_task;tn=tv=0;proof=[]
                        stack=[_assume(model,_prefix(n,d,task)) if is_sat else _clique_root(adj,task)]
                    next_task+=1
            def advance():
                nonlocal task,stack,proof,tn,tv,best,assignment,checked_best
                nc=nl=nn=nv=0
                if task is not None:
                    for _ in range(q):
                        if not stack:break
                        if tn>=mn or len(proof)>=mp or (is_sat and tv+len(model.clauses)>mv) or monotonic()>=end:break
                        tn+=1;nn+=1
                        if is_sat:
                            tv+=len(model.clauses);nv+=len(model.clauses);assignment=_sat_step(model,stack,proof,scan)
                            if assignment is not None:
                                if not verify_sat_assignment_dev(model,assignment,assumptions=_prefix(n,d,task)):raise ArithmeticError('prefix witness mismatch')
                                break
                        else:
                            S,P=stack.pop();best=_best(best,S)
                            if S.bit_count()+color(P)<=best.bit_count():proof.append(0)
                            else:
                                b=P&-P
                                if not b:raise ArithmeticError('invalid empty split')
                                v=b.bit_length()-1;proof.append(v+1);Q=P^b;stack.append((S,Q));stack.append((S|b,Q&adj[v]))
                    if assignment is not None:task=None;stack=[];proof=[]
                    elif not stack:
                        ok=(verify_unsat_proof_dev(model,proof,assumptions=_prefix(n,d,task),max_tokens=mp,max_workspace_bytes=cap) if is_sat else _replay(proof_adj,task,proof,best.bit_count(),mp))
                        if not ok:raise ArithmeticError('independent task proof rejected')
                        if sink is not None:sink(task,tuple(proof),None if is_sat else tuple(_bits(best)))
                        nc=1;task=None;proof=[]
                    elif tn>=mn or len(proof)>=mp or (is_sat and tv+len(model.clauses)>mv) or monotonic()>=end:
                        nl=1;task=None;stack=[];proof=[]
                if not is_sat and best!=checked_best:
                    if not verify_clique_witness_dev(model,_bits(best),independent=independent):raise ArithmeticError('invalid incumbent')
                    checked_best=best
                return task is None,nc,nl,nn,nv,best,assignment,monotonic()>=end
            local=_collective(comm,advance);reports=[local] if comm is None else comm.allgather(local);epochs=epoch+1
            idle=[x[0] for x in reports];closed+=sum(x[1] for x in reports);limited+=sum(x[2] for x in reports);nodes+=sum(x[3] for x in reports);visits+=sum(x[4] for x in reports)
            for x in reports:
                best=_best(best,x[5])
                if x[6] is not None:assignment=x[6]
            if assignment is not None or (next_task==total and all(idle)) or any(x[7] for x in reports):break
        if is_sat:
            status='SAT_CANDIDATE' if assignment is not None else 'UNSAT_PROOF_CHECKED_DEV' if closed==total else 'LIMIT'
            return DistributedSearchDEVResult(status,assignment,(),None,None,total,closed,limited,epochs,nodes,visits)
        k=best.bit_count();status='OPTIMAL_PROOF_CHECKED_DEV' if closed==total else 'LIMIT'
        return DistributedSearchDEVResult(status,None,tuple(_bits(best)),k,k if closed==total else _color((1<<n)-1,proof_adj),total,closed,limited,epochs,nodes,visits)
