"""Stage 71R-D2: bounded epoch-synchronous branch migration and replayable restart.
DEV only. Coordinator owns bounded branch ledger; immutable model replicated.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from functools import lru_cache
from importlib import resources
from operator import index
import json, os
from .advanced_quantum_dev import _collective, _same
from .combinatorial_dev import (CNFDEV, _nat, _guard, _deadline, _adj, _bits,
    _checked_color, _color, verify_sat_assignment_dev, verify_clique_witness_dev)
from .graph_theory_dev import GraphCSRDEV
from .distributed_search_dev import _fingerprint, _best, _cpu_scan, _GPUScan
from .gpu_graph_bitset_dev import _device, _pack

_CAP=256*1024**2

@dataclass(frozen=True, slots=True)
class AdaptiveSearchCheckpointDEV:
    """Canonical replay ledger; records are (node_id, signed proof token).
    No serialized active states are trusted; all are derived from root replay.
    """
    model_sha256:str
    kind:str
    independent:bool
    best:int
    records:tuple

    def save(self,path,*,max_bytes=32*1024**2):
        """Atomic same-directory replacement, fsync file. Digest detects corruption,
        not malicious rewriting. Caller owns path and concurrent-writer exclusion.
        """
        cap=_nat(max_bytes,1);p=Path(path)
        if type(self.records) is not tuple:raise TypeError('tuple ledger required')
        if (type(self.model_sha256) is not str or len(self.model_sha256)!=64 or any(c not in '0123456789abcdef' for c in self.model_sha256) or self.kind not in ('sat','clique') or type(self.independent) is not bool):raise ValueError('invalid checkpoint header')
        # Bound before materializing the JSON payload. Model cap ensures small tokens.
        _guard(cap,4096+96*len(self.records))
        if (type(self.best) is not int or self.best<0 or self.best.bit_length()>4096
            or any(type(r) is not tuple or len(r)!=2 or any(type(x) is not int or x.bit_length()>63 for x in r) for r in self.records)):
            raise ValueError('invalid checkpoint representation')
        body=json.dumps({'schema':1,'model_sha256':self.model_sha256,'kind':self.kind,
            'independent':self.independent,'best':self.best,'records':self.records},separators=(',',':'),sort_keys=True).encode()
        raw=sha256(body).hexdigest().encode()+b'\n'+body
        _guard(cap,len(raw));tmp=None
        try:
            with NamedTemporaryFile(dir=p.parent,prefix='.cbi-search-',delete=False) as f:
                tmp=f.name;f.write(raw);f.flush();os.fsync(f.fileno())
            os.replace(tmp,p);tmp=None
        finally:
            if tmp is not None:os.unlink(tmp)

    @classmethod
    def load(cls,path,*,max_bytes=32*1024**2,max_records=100_000):
        cap=_nat(max_bytes,1);mr=_nat(max_records,1)
        with Path(path).open('rb') as f:raw=f.read(cap+1)
        _guard(cap,len(raw));digest,body=raw.split(b'\n',1)
        if sha256(body).hexdigest().encode()!=digest:raise ValueError('checkpoint checksum mismatch')
        obj=json.loads(body)
        if set(obj)!={'schema','model_sha256','kind','independent','best','records'} or obj['schema']!=1:raise ValueError('checkpoint schema')
        records=obj['records']
        if type(records) is not list or len(records)>mr or any(type(r) is not list or len(r)!=2 or any(type(x) is not int or x.bit_length()>63 for x in r) for r in records):raise ValueError('invalid checkpoint ledger')
        return cls(obj['model_sha256'],obj['kind'],obj['independent'],obj['best'],tuple(map(tuple,records)))

@dataclass(frozen=True,slots=True)
class AdaptiveSearchResultDEV:
    status:str
    assignment:int|None
    vertices:tuple
    lower:int|None
    upper:int|None
    pending:int
    nodes:int
    epochs:int
    checkpoint:AdaptiveSearchCheckpointDEV|None  # coordinator only
    verification_certified:bool=False


def _children(model,kind,adj,state,token,bound):
    """Independent one-node proof replay. Split both branches, unit one, leaf zero."""
    if isinstance(token,bool):raise ValueError('invalid token')
    token=index(token);a,b=state;n=model.n
    if kind=='clique':
        if token==0:
            if a.bit_count()+_checked_color(b,adj)>bound:raise ValueError('invalid color exclusion')
            return ()
        if not 1<=token<=n or not b&(1<<(token-1)):raise ValueError('invalid clique split')
        v=1<<(token-1);q=b^v
        return ((a,q),(a|v,q&adj[token-1]))
    if 1<=token<=n:
        v=1<<(token-1)
        if (a|b)&v:raise ValueError('assigned split')
        return ((a,b|v),(a|v,b))
    j=-token-1 if token<0 else token-n-1
    if token==0 or not 0<=j<len(model.clauses):raise ValueError('invalid clause token')
    p,q=model.clauses[j]
    if p&q or p&a or q&b:raise ValueError('satisfied clause')
    free=(p|q)&~(a|b)
    if token<0:
        if not free or free&(free-1):raise ValueError('invalid unit')
        return ((a|free,b),) if p&free else ((a,b|free),)
    if free:raise ValueError('invalid conflict')
    return ()


def _rebuild(model,kind,independent,adj,checkpoint,mr):
    n=model.n;digest=_fingerprint(model,kind)
    if checkpoint is None:checkpoint=AdaptiveSearchCheckpointDEV(digest,kind,independent,0,())
    if not isinstance(checkpoint,AdaptiveSearchCheckpointDEV) or (checkpoint.model_sha256,checkpoint.kind,checkpoint.independent)!=(digest,kind,independent) or type(checkpoint.independent) is not bool:raise ValueError('checkpoint model mismatch')
    best=_nat(checkpoint.best,0,(1<<n)-1)
    if kind=='sat' and best!=0:raise ValueError('SAT checkpoint incumbent')
    if kind=='clique' and not verify_clique_witness_dev(model,_bits(best),independent=independent):raise ValueError('invalid checkpoint incumbent')
    if type(checkpoint.records) is not tuple or len(checkpoint.records)>mr:raise ValueError('checkpoint record limit')
    pending={0:(0,0 if kind=='sat' else (1<<n)-1)};next_id=1
    for record in checkpoint.records:
        if type(record) is not tuple or len(record)!=2:raise ValueError('invalid record')
        i=_nat(record[0],0,2*mr)
        if i not in pending:raise ValueError('duplicate, missing parent, or invalid node')
        children=_children(model,kind,adj,pending.pop(i),record[1],best.bit_count())
        for state in children:pending[next_id]=state;next_id+=1
    return pending,next_id,best,list(checkpoint.records)


def _model_check(model,kind,independent,cap,mr,size,batch):
    if kind not in ('sat','clique') or not isinstance(model,CNFDEV if kind=='sat' else GraphCSRDEV):raise ValueError('invalid search model')
    if type(independent) is not bool or (kind=='sat' and independent) or (kind=='clique' and model.directed):raise ValueError('invalid mode')
    n=_nat(model.n,0,4096);w=64+(n+7)//8;cap=min(cap,model.max_workspace_bytes)
    base=model.logical_bytes if kind=='sat' else model.storage_bytes
    # Worst case <= mr+1 live nodes; ledger, replay copies, messages, batches.
    need=base+8192+(n+1)*(384+8*w)+(mr+1)*(640+8*w)+size*batch*(640+8*w)
    _guard(cap,need)
    return n,cap,need


def verify_adaptive_search_checkpoint_dev(model,checkpoint,*,require_complete=False,max_records=100_000,max_workspace_bytes=_CAP):
    """Independent CPU proof replay; False for malformed or incomplete (if required).
    A complete SAT ledger proves UNSAT; a complete clique ledger proves optimality.
    """
    mr=_nat(max_records,1,10_000_000);cap=_nat(max_workspace_bytes,1)
    try:
        kind=checkpoint.kind;ind=checkpoint.independent
        _,cap,_=_model_check(model,kind,ind,cap,mr,1,1)
        adj=None if kind=='sat' else _adj(model,ind,cap)
        pending,_,_,_=_rebuild(model,kind,ind,adj,checkpoint,mr)
        return not pending if require_complete else True
    except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError):return False


@lru_cache(maxsize=8)
def _batch_kernel(device):
    import cupy as cp
    with cp.cuda.Device(device):
        return cp.RawKernel(resources.files('certified_intervals').joinpath('gpu','adaptive_search_dev.cu').read_text(),'cbi_search_color_batch',options=('--std=c++14',),backend='nvrtc')


class _BatchColor:
    def __init__(self,adj,device,batch):
        np,cp,device=_device(device);self.np=np;self.cp=cp;self.device=device;self.words=max(1,(len(adj)+63)//64);self.batch=batch
        a=np.empty((len(adj),self.words),dtype=np.uint64)
        for i,row in enumerate(adj):_pack(np,a,i,self.words,row)
        self.host=np.empty((batch,self.words),dtype=np.uint64)
        with cp.cuda.Device(device):
            self.rows=cp.asarray(a);self.p=cp.empty((batch,self.words),dtype=cp.uint64);self.out=cp.empty(batch,dtype=cp.int32);cp.cuda.get_current_stream().synchronize()
    def __call__(self,masks):
        np,cp=self.np,self.cp;k=len(masks)
        if not k:return []
        if k>self.batch:raise ValueError('batch limit')
        for i,p in enumerate(masks):_pack(np,self.host,i,self.words,p)
        with cp.cuda.Device(self.device):
            self.p[:k].set(self.host[:k]);_batch_kernel(self.device)((k,),(64,),(self.rows,self.p,np.int32(self.words),self.out));counts=list(map(int,cp.asnumpy(self.out[:k])))
        if any(not 0<=c<=p.bit_count() for c,p in zip(counts,masks)):raise ArithmeticError('invalid batch color count')
        return counts


class AdaptiveDistributedSearchDEV:
    """Coordinator-backed bounded frontier scheduling; each split yields migratable
    child tasks. MPI scatter/gather per epoch. Root keeps proof ledger and pending
    frontier; workers have identical immutable model, not full search trees.
    Resume only from independently replayed checkpoint (on rank zero).
    """
    certified=False
    def __init__(self,*,comm=None,backend='cpu',gpu_device=None,max_workspace_bytes=_CAP):
        self.comm=comm;self.rank=0 if comm is None else comm.Get_rank();self.size=1 if comm is None else comm.Get_size()
        def check():
            if backend not in ('cpu','gpu'):raise ValueError('invalid backend')
            cap=_nat(max_workspace_bytes,1);_guard(cap,4096+1024*self.size);return cap
        self.cap=_collective(comm,check);self.backend=backend;self.device=gpu_device
        _same(comm,(backend,self.cap))

    def sat(self,cnf,**kwargs):return self._run(cnf,'sat',False,**kwargs)
    def clique(self,graph,*,independent=False,**kwargs):return self._run(graph,'clique',independent,**kwargs)

    def _run(self,model,kind,independent,*,checkpoint=None,batch=32,max_records=100_000,max_nodes=100_000,max_clause_visits=10_000_000,max_epochs=10_000,seconds=None,on_checkpoint=None):
        comm=self.comm;root=self.rank==0;is_sat=kind=='sat'
        def prepare():
            b=_nat(batch,1,4096);mr=_nat(max_records,1,10_000_000);mn=_nat(max_nodes,1);mv=_nat(max_clause_visits,1);me=_nat(max_epochs,1)
            n,cap,need=_model_check(model,kind,independent,self.cap,mr,self.size,b)
            L=max(1,(n+63)//64)
            if self.backend=='gpu':_guard(cap,need+(32*len(model.clauses)*L if is_sat else 16*n*L)+32*b*L)
            if not root and (checkpoint is not None or on_checkpoint is not None):raise ValueError('checkpoint and sink are rank-zero only')
            if on_checkpoint is not None and not callable(on_checkpoint):raise TypeError('invalid checkpoint sink')
            _deadline(seconds)
            return n,cap,b,mr,mn,mv,me,_fingerprint(model,kind)
        n,cap,b,mr,mn,mv,me,digest=_collective(comm,prepare)
        _same(comm,(n,cap,b,mr,mn,mv,me,digest,kind,independent,seconds))
        def setup():
            adj=None if is_sat else _adj(model,independent,cap)
            worker=(_GPUScan(model,self.device,cap) if self.backend=='gpu' else lambda t,f:_cpu_scan(model,t,f)) if is_sat else (_BatchColor(adj,self.device,b) if self.backend=='gpu' else lambda ps:[_color(p,adj) for p in ps])
            state=_rebuild(model,kind,independent,adj,checkpoint,mr) if root else None
            return adj,worker,state
        adj,worker,state=_collective(comm,setup)
        if root:pending,next_id,best,records=state
        else:pending=records=None;next_id=best=0
        nodes=epochs=0;assignment=None;end=_deadline(seconds)
        def broadcast(x):return x if comm is None else comm.bcast(x,root=0)
        for _ in range(me):
            expired=monotonic()>=end;expired=expired if comm is None else any(comm.allgather(expired))
            def dispatch():
                if not root:return None
                remaining=min(mn-nodes,mr-len(records),self.size*b)
                if is_sat and len(model.clauses):remaining=min(remaining,mv//len(model.clauses)-nodes)
                if expired or remaining<=0 or not pending:return None
                items=[(i,pending[i]) for i in islice(reversed(pending),remaining)]
                return [items[r::self.size] for r in range(self.size)]
            jobs=_collective(comm,dispatch)
            control=broadcast(None if not root else (jobs is not None,best))
            if not control[0]:break
            best=control[1]
            local=jobs[0] if comm is None else comm.scatter(jobs,root=0)
            def work():
                reports=[];local_best=best
                if not is_sat:
                    for _,(s,p) in local:local_best=_best(local_best,s)
                    counts=worker([p for _,(s,p) in local])
                for j,(i,(a,p)) in enumerate(local):
                    if is_sat:
                        c,u,k=worker(a,p);m=len(model.clauses)
                        if c<m:token=n+1+c
                        elif u<m:token=-u-1
                        elif k<m:
                            x,y=model.clauses[k];free=(x|y)&~(a|p)
                            if not free:raise ArithmeticError('invalid split proposal')
                            token=(free&-free).bit_length()
                        else:reports.append((i,None,a));continue
                    else:
                        token=0 if a.bit_count()+counts[j]<=local_best.bit_count() else (p&-p).bit_length()
                        if not token and a.bit_count()+counts[j]>local_best.bit_count():raise ArithmeticError('invalid bound proposal')
                    reports.append((i,token,None))
                return reports,local_best
            report=_collective(comm,work);reports=[report] if comm is None else comm.gather(report,root=0)
            def accept():
                nonlocal next_id,best,assignment,nodes,epochs
                if not root:return None
                # Verify all feasible incumbents before pruning against the shared lower bound.
                if not is_sat:
                    for _,inc in reports:best=_best(best,_nat(inc,0,(1<<n)-1))
                    if not verify_clique_witness_dev(model,_bits(best),independent=independent):raise ArithmeticError('invalid incumbent')
                for expected,(items,_) in zip(jobs,reports):
                    if [i for i,_ in expected]!=[i for i,_,_ in items]:raise ArithmeticError('invalid task coverage')
                    for i,token,witness in items:
                        a,p=pending[i];nodes+=1
                        if token is None:
                            if not is_sat or witness is None:raise ArithmeticError('invalid terminal')
                            x=_nat(witness,0,(1<<n)-1)
                            if x&a!=a or x&p or not verify_sat_assignment_dev(model,x):raise ArithmeticError('invalid SAT witness')
                            assignment=x;continue # keep witness branch open in ledger
                        children=_children(model,kind,adj,(a,p),token,best.bit_count())
                        del pending[i];records.append((i,token))
                        for child in children:pending[next_id]=child;next_id+=1
                epochs+=1
                if on_checkpoint is not None:on_checkpoint(AdaptiveSearchCheckpointDEV(digest,kind,independent,best,tuple(records)))
                return assignment is not None or not pending
            stop=broadcast(_collective(comm,accept))
            if stop:break
        def finish():
            if not root:return None
            cp=AdaptiveSearchCheckpointDEV(digest,kind,independent,best,tuple(records))
            if is_sat:status='SAT_CANDIDATE' if assignment is not None else 'UNSAT_PROOF_CHECKED_DEV' if not pending else 'LIMIT';lo=hi=None;verts=()
            else:
                status='OPTIMAL_PROOF_CHECKED_DEV' if not pending else 'LIMIT';lo=best.bit_count();hi=max(lo,max((s.bit_count()+_checked_color(p,adj) for s,p in pending.values()),default=lo));verts=tuple(_bits(best))
            return (status,assignment,verts,lo,hi,len(pending),nodes,epochs),cp
        final=_collective(comm,finish);summary=broadcast(final[0] if root else None)
        return AdaptiveSearchResultDEV(*summary,final[1] if root else None)
