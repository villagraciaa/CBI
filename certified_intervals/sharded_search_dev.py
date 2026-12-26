"""DEV68: disk-sharded exact branch ledger and asynchronous MPI task dispatch.
Shared directory, exclusive job ownership. No runtime certification.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from collections import deque
from itertools import islice
from time import monotonic
import json, os
from .advanced_quantum_dev import _collective, _same
from .combinatorial_dev import (_nat, _guard, _deadline, _adj, _bits, _color,
    _checked_color, verify_sat_assignment_dev, verify_clique_witness_dev, CNFDEV)
from .graph_theory_dev import GraphCSRDEV
from .distributed_search_dev import _fingerprint, _best
from .adaptive_search_dev import _children, _BatchColor
from .batched_search_dev import BatchedSATScanDEV

_CAP=256*1024**2

@dataclass(frozen=True,slots=True)
class ShardedSearchResultDEV:
    status:str
    assignment:int|None
    vertices:tuple
    lower:int|None
    upper:int|None
    completed:int
    tasks:int
    dispatches:int
    nodes:int
    directory:str
    verification_certified:bool=False

class _ShardModel:
    def __init__(self,model,kind,ind,depth,cap,records,batch,size):
        if kind not in ('sat','clique') or not isinstance(model,CNFDEV if kind=='sat' else GraphCSRDEV):raise ValueError('invalid model')
        if type(ind) is not bool or (kind=='sat' and ind) or (kind=='clique' and model.directed):raise ValueError('invalid mode')
        self.model=model;self.kind=kind;self.ind=ind;self.n=_nat(model.n,0,4096)
        self.depth=_nat(depth,0,min(16,self.n));self.tasks=1<<self.depth
        self.cap=min(cap,model.max_workspace_bytes);self.mr=_nat(records,1,1_000_000)
        w=64+(self.n+7)//8;L=max(1,(self.n+63)//64)
        base=model.logical_bytes if kind=='sat' else model.storage_bytes
        # Conservative logical budget: single replay frontier, JSON read/write copies,
        # one local batch, rank metadata, task queue, resident host/device masks.
        extra=32*(len(model.clauses) if kind=='sat' else self.n)*L
        _guard(self.cap,base+16384+(self.n+1)*(384+8*w)+(self.mr+1)*(1024+8*w)+batch*(1024+8*w)+self.tasks*128+size*(2048+4*w+(self.tasks+7)//8)+extra)
        self.adj=None if kind=='sat' else _adj(model,ind,self.cap)
        self.mask=(1<<self.n)-1
        self.digest=_fingerprint(model,kind)
        self.key=f'{kind}-{int(ind)}-{self.depth}-{self.digest}'
        self.filecap=4096+96*self.mr
    def initial(self,t):
        t=_nat(t,0,self.tasks-1);low=self.tasks-1
        if self.kind=='sat':return {0:(t,low^t)}
        p=self.mask^low
        for v in _bits(t):
            if (t^(1<<v))&~self.adj[v]:return {}  # infeasible prefix, empty subspace
            p&=self.adj[v]
        return {0:(t,p)}
    def valid_best(self,b):
        b=_nat(b,0,self.mask)
        if self.kind=='sat':
            if b:raise ValueError('SAT incumbent must be zero')
        elif not verify_clique_witness_dev(self.model,_bits(b),independent=self.ind):raise ValueError('invalid clique incumbent')
        return b
    def valid_sat(self,t,x):
        x=_nat(x,0,self.mask)
        if self.kind!='sat' or x&(self.tasks-1)!=t or not verify_sat_assignment_dev(self.model,x):raise ValueError('invalid SAT witness')
        return x
    def replay(self,t,records,best):
        pending=self.initial(t);next_id=1;self.valid_best(best)
        if type(records) is not list or len(records)>self.mr:raise ValueError('record cap')
        for rec in records:
            if type(rec) not in (list,tuple) or len(rec)!=2:raise ValueError('bad proof record')
            i=_nat(rec[0],0,2*self.mr);token=rec[1]
            if i not in pending:raise ValueError('missing or duplicate proof node')
            children=_children(self.model,self.kind,self.adj,pending.pop(i),token,best.bit_count())
            for state in children:pending[next_id]=state;next_id+=1
        return pending,next_id
    def path(self,directory,t):return directory/f'{self.key}.{t:05d}.proof'
    def read(self,directory,t):
        path=self.path(directory,t)
        try:
            with path.open('rb') as f:raw=f.read(self.filecap+1)
        except FileNotFoundError:return [],0,None,self.initial(t),1
        _guard(self.filecap,len(raw));digest,body=raw.split(b'\n',1)
        if sha256(body).hexdigest().encode()!=digest:raise ValueError('shard checksum mismatch')
        obj=json.loads(body)
        if type(obj) is not dict or set(obj)!={'schema','key','task','best','assignment','records'} or obj['schema']!=1 or obj['key']!=self.key or type(obj['task']) is not int or obj['task']!=t:raise ValueError('shard identity mismatch')
        records=obj['records'];best=self.valid_best(obj['best']);x=obj['assignment']
        if x is not None:self.valid_sat(t,x)
        pending,next_id=self.replay(t,records,best)
        return records,best,x,pending,next_id
    def write(self,directory,t,records,best,x):
        body=json.dumps({'schema':1,'key':self.key,'task':t,'best':best,'assignment':x,'records':records},separators=(',',':'),sort_keys=True).encode()
        raw=sha256(body).hexdigest().encode()+b'\n'+body;_guard(self.filecap,len(raw));tmp=None
        try:
            with NamedTemporaryFile(dir=directory,prefix='.cbi-shard-',delete=False) as f:
                tmp=f.name;f.write(raw);f.flush();os.fsync(f.fileno())
            os.replace(tmp,self.path(directory,t));tmp=None
        finally:
            if tmp is not None:os.unlink(tmp)
    def summarize(self,directory,t):
        _,best,x,pending,_=self.read(directory,t)
        upper=0 if self.kind=='sat' else max(best.bit_count(),max((s.bit_count()+_checked_color(p,self.adj) for s,p in pending.values()),default=0))
        return best,x,not pending,upper


def _summary(m,directory,comm):
    rank=0 if comm is None else comm.Get_rank();size=1 if comm is None else comm.Get_size()
    def local():
        best=0;x=None;closed=upper=open_mask=0
        for t in range(rank,m.tasks,size):
            b,a,done,u=m.summarize(directory,t);best=_best(best,b);closed+=int(done);upper=max(upper,u)
            if not done:open_mask|=1<<t
            if a is not None:x=a if x is None else min(x,a)
        return best,x,closed,upper,open_mask
    result=_collective(comm,local);parts=[result] if comm is None else comm.allgather(result)
    best=0;x=None;closed=upper=open_mask=0
    for b,a,c,u,op in parts:
        best=_best(best,b);closed+=c;upper=max(upper,u)
        if open_mask&op:raise ArithmeticError('overlapping verifier ownership')
        open_mask|=op
        if a is not None:x=a if x is None else min(x,a)
    if closed+open_mask.bit_count()!=m.tasks:raise ArithmeticError('incomplete verifier ownership')
    return best,x,closed,max(upper,best.bit_count()),open_mask


def verify_sharded_search_dev(model,directory,*,kind='sat',independent=False,depth=0,comm=None,max_records=10_000,max_workspace_bytes=_CAP):
    """Independent CPU/MPI replay of every deterministic prefix shard. No ledger gather.
    Missing nonempty shards remain open. Malformed files raise collectively.
    Returns a development result, never a production certificate.
    """
    def prepare():
        m=_ShardModel(model,kind,independent,depth,_nat(max_workspace_bytes,1),max_records,1,1 if comm is None else comm.Get_size())
        d=Path(directory).resolve(strict=True)
        if not d.is_dir():raise ValueError('shared proof directory required')
        return m,d
    m,d=_collective(comm,prepare);_same(comm,(m.key,str(d),m.mr,m.cap))
    return _result(m,d,_summary(m,d,comm),0,0)


def _result(m,d,summary,dispatches,nodes):
    best,x,closed,upper,_=summary
    if m.kind=='sat':
        status='SAT_CANDIDATE' if x is not None else 'UNSAT_PROOF_CHECKED_DEV' if closed==m.tasks else 'LIMIT'
        return ShardedSearchResultDEV(status,x,(),None,None,closed,m.tasks,dispatches,nodes,str(d))
    lo=best.bit_count();status='OPTIMAL_PROOF_CHECKED_DEV' if closed==m.tasks else 'LIMIT'
    return ShardedSearchResultDEV(status,None,tuple(_bits(best)),lo,max(lo,upper),closed,m.tasks,dispatches,nodes,str(d))


class ShardedAsyncSearchDEV:
    """Asynchronous coordinator/worker dispatch with exclusive per-prefix ownership.
    MPI rank zero schedules, does not compute for size>1. No replicated ledgers.
    Input model replicated; shared durable directory mandatory; no concurrent jobs
    on same directory/model key. Task migration is at bounded quantum boundaries.
    """
    certified=False
    _model_class=_ShardModel
    def __init__(self,*,comm=None,backend='cpu',gpu_device=None,max_workspace_bytes=_CAP):
        self.comm=comm;self.rank=0 if comm is None else comm.Get_rank();self.size=1 if comm is None else comm.Get_size()
        def prepare():
            if backend not in ('cpu','gpu'):raise ValueError('invalid backend')
            return _nat(max_workspace_bytes,1)
        self.cap=_collective(comm,prepare);self.backend=backend;self.device=gpu_device;_same(comm,(self.cap,backend))
    def sat(self,cnf,directory,**kwargs):return self._run(cnf,directory,'sat',False,**kwargs)
    def clique(self,graph,directory,*,independent=False,**kwargs):return self._run(graph,directory,'clique',independent,**kwargs)
    def _make_worker(self,m,b):
        if m.kind=='sat':return BatchedSATScanDEV(m.model,backend=self.backend,gpu_device=self.device,batch=b,max_workspace_bytes=m.cap)
        return _BatchColor(m.adj,self.device,b) if self.backend=='gpu' else lambda ps:[_color(p,m.adj) for p in ps]
    def _run(self,model,directory,kind,ind,*,depth=0,batch=32,quantum=128,max_records=10_000,max_dispatches=10_000,max_clause_visits_per_dispatch=10_000_000,seconds=None):
        comm=self.comm;root=self.rank==0
        def prepare():
            b=_nat(batch,1,4096);q=_nat(quantum,1,1_000_000);md=_nat(max_dispatches,1,10_000_000);mv=_nat(max_clause_visits_per_dispatch,1)
            m=self._model_class(model,kind,ind,depth,self.cap,max_records,b,self.size)
            d=Path(directory).resolve(strict=True)
            if not d.is_dir():raise ValueError('shared proof directory required')
            _deadline(seconds);return m,d,b,q,md,mv
        m,d,b,q,md,mv=_collective(comm,prepare);_same(comm,(m.key,str(d),m.cap,m.mr,b,q,md,mv,seconds,type(m).__name__))
        initial=_summary(m,d,comm);best,x,closed,_,open_mask=initial
        if x is not None or closed==m.tasks:return _result(m,d,initial,0,0)
        def setup():
            if root and self.size>1:return None
            return self._make_worker(m,b)
        worker=_collective(comm,setup)
        def work(t,inc):
            records,local_best,x,pending,nid=m.read(d,t);local_best=_best(local_best,m.valid_best(inc));nodes=0
            limit=min(q,m.mr-len(records))
            if kind=='sat' and model.clauses:limit=min(limit,mv//len(model.clauses))
            while pending and x is None and nodes<limit:
                items=list(islice(reversed(pending),min(b,limit-nodes)))
                states=[pending[i] for i in items]
                if kind=='sat':scans=worker(states)
                else:
                    for a,p in states:local_best=_best(local_best,a)
                    m.valid_best(local_best);counts=worker([p for a,p in states])
                for j,i in enumerate(items):
                    a,p=pending[i];nodes+=1
                    if kind=='sat':
                        c,u,k=scans[j];nc=len(model.clauses)
                        if c<nc:token=m.n+1+c
                        elif u<nc:token=-u-1
                        elif k<nc:
                            pos,neg=model.clauses[k];free=(pos|neg)&~(a|p)
                            if not free:raise ValueError('invalid split candidate')
                            token=(free&-free).bit_length()
                        else:
                            x=m.valid_sat(t,a)
                            if x&p:raise ValueError('assignment violates branch')
                            break
                    else:token=0 if a.bit_count()+counts[j]<=local_best.bit_count() else (p&-p).bit_length()
                    children=_children(model,kind,m.adj,(a,p),token,local_best.bit_count())
                    del pending[i];records.append((i,token))
                    for state in children:pending[nid]=state;nid+=1
            if nodes:m.write(d,t,records,local_best,x)
            # If no record was written, existing on-disk state remains authoritative.
            return (t,local_best,x,not pending,nodes,bool(pending and x is None and len(records)<m.mr and nodes))
        def safe_work(t,inc):
            try:return work(t,inc),None
            except Exception as e:return None,f'{type(e).__name__}: {e}'[:2048]
        dispatches=nodes=0;error=None;end=_deadline(seconds)
        # Isolate protocol tags from caller communicator. MPI process failure is not recovered.
        wire=None if comm is None or self.size==1 else comm.Dup()
        try:
            if root:
                queue=deque(_bits(open_mask));active={}
                def accept(t,reply):
                    nonlocal best,x,nodes,error
                    rec,err=reply
                    if err is not None:error=err;return
                    tid,inc,a,done,k,requeue=rec
                    if tid!=t:raise ValueError('wrong task receipt')
                    best=_best(best,m.valid_best(inc));nodes+=_nat(k,0,q)
                    if a is not None:x=m.valid_sat(t,a)
                    if requeue:queue.append(t)
                def available():return bool(queue) and x is None and error is None and dispatches<md and monotonic()<end
                if wire is None:
                    while available():
                        t=queue.popleft();dispatches+=1
                        try:accept(t,safe_work(t,best))
                        except Exception as e:error=str(e)
                else:
                    from mpi4py import MPI
                    def send(rank):
                        nonlocal dispatches
                        if available():
                            t=queue.popleft();active[rank]=t;dispatches+=1;wire.send((t,best),dest=rank,tag=1)
                        else:wire.send(None,dest=rank,tag=1)
                    # Workers are waiting for their next command, so these bounded sends
                    # do not require eager buffering. Receive any completed quantum.
                    for rank in range(1,self.size):send(rank)
                    while active:
                        st=MPI.Status();reply=wire.recv(source=MPI.ANY_SOURCE,tag=2,status=st);rank=st.Get_source();t=active.pop(rank)
                        try:accept(t,reply)
                        except Exception as e:error=str(e)
                        send(rank)
            else:
                while True:
                    job=wire.recv(source=0,tag=1)
                    if job is None:break
                    wire.send(safe_work(*job),dest=0,tag=2)
        finally:
            if wire is not None:wire.Free()
        control=(error,dispatches,nodes) if comm is None else comm.bcast((error,dispatches,nodes) if root else None,root=0)
        if control[0] is not None:raise ValueError('sharded worker: '+control[0])
        # No scheduler claim is authoritative. Re-read all task shards on distributed
        # CPU verifiers; verified feasible incumbents from every shard are combined.
        return _result(m,d,_summary(m,d,comm),control[1],control[2])
