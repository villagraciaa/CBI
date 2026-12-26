"""Stage 71R-D2A: batched exact SAT scanning and adaptive search. DEV only.
Parent adaptive replay semantics retained; only the candidate scanner changes.
"""
from __future__ import annotations
from functools import lru_cache
from importlib import resources
from itertools import islice
from time import monotonic
from .advanced_quantum_dev import _collective, _same
from .combinatorial_dev import (CNFDEV, _nat, _guard, _deadline, _adj, _bits,
    _checked_color, _color, verify_sat_assignment_dev, verify_clique_witness_dev)
from .distributed_search_dev import _fingerprint, _best, _cpu_scan
from .gpu_graph_bitset_dev import GPUCNFDEV, _pack
from .adaptive_search_dev import (AdaptiveDistributedSearchDEV, AdaptiveSearchCheckpointDEV,
    AdaptiveSearchResultDEV, _BatchColor, _model_check, _rebuild, _children)

_CAP=256*1024**2

@lru_cache(maxsize=8)
def _sat_batch_kernel(device):
    import cupy as cp
    with cp.cuda.Device(device):
        return cp.RawKernel(resources.files('certified_intervals').joinpath('gpu','batched_sat_dev.cu').read_text(),
            'cbi_sat_scan_batch',options=('--std=c++14',),backend='nvrtc')

class BatchedSATScanDEV:
    """Exact conflict/unit/unresolved clause indices for bounded partial assignments.
    Sentinel m means absent. If conflict exists, normalize other two fields to m.
    GPU has one clause tile per block, cached CNF, one launch per batch.
    No logical conclusions without independent original-clause/witness verification.
    """
    certified=False
    def __init__(self,cnf,*,backend='cpu',gpu_device=None,batch=32,max_workspace_bytes=_CAP):
        if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
        if backend not in ('cpu','gpu'):raise ValueError('invalid backend')
        self.cnf=cnf;self.batch=_nat(batch,1,4096);self.m=len(cnf.clauses)
        self.words=max(1,(cnf.n+63)//64);self.backend=backend
        cap=min(_nat(max_workspace_bytes,1),cnf.max_workspace_bytes)
        w=64+(cnf.n+7)//8;L=self.words;b=self.batch
        need=cnf.logical_bytes+8192+b*(256+4*w+32*L+24)
        if backend=='gpu':need+=32*self.m*L
        _guard(cap,need)
        if backend=='gpu':
            self.g=GPUCNFDEV(cnf,gpu_device=gpu_device,max_workspace_bytes=cap)
            np,cp=self.g.np,self.g.cp
            self.host=np.empty((2*b,L),dtype=np.uint64)
            with cp.cuda.Device(self.g.device):
                self.tf=cp.empty((2*b,L),dtype=cp.uint64)
                self.out=cp.empty((b,3),dtype=cp.int32)
    def __call__(self,states):
        # Consume at most batch+1 states even for arbitrary iterators.
        states=list(islice(iter(states),self.batch+1))
        k=len(states);m=self.m;L=self.words
        if k>self.batch:raise ValueError('batch limit')
        checked=[];mask=(1<<self.cnf.n)-1
        for t,f in states:
            t=_nat(t,0,mask);f=_nat(f,0,mask)
            if t&f:raise ValueError('overlapping assignment masks')
            checked.append((t,f))
        if not k:return []
        if not m:return [(0,0,0)]*k
        if self.backend=='cpu':
            results=[_cpu_scan(self.cnf,t,f) for t,f in checked]
        else:
            g=self.g;np,cp=g.np,g.cp
            tiles=(m+255)//256;blocks=k*tiles
            if blocks>2**31-1:raise ValueError('CUDA launch grid limit')
            for i,(t,f) in enumerate(checked):
                _pack(np,self.host,2*i,L,t);_pack(np,self.host,2*i+1,L,f)
            with cp.cuda.Device(g.device):
                self.tf[:2*k].set(self.host[:2*k]);self.out[:k].fill(m)
                _sat_batch_kernel(g.device)((blocks,),(256,),(
                    g.masks,self.tf,np.uint32(m),np.uint32(L),np.uint32(tiles),self.out))
                results=cp.asnumpy(self.out[:k]).tolist()
        normalized=[]
        for c,u,b in results:
            if not all(0<=x<=m for x in (c,u,b)):raise ArithmeticError('invalid scan indices')
            normalized.append((c,m,m) if c<m else (c,u,b))
        return normalized

class BatchedAdaptiveSearchDEV(AdaptiveDistributedSearchDEV):
    """Adaptive epoch dispatcher with batched SAT and clique kernels.
    Inherited public methods call this version of _run; parent stays frozen.
    Root independently replays every proof token before closure. Host control,
    replicated model and root ledger, synchronous MPI, no async stealing.
    """
    def _run(self,model,kind,independent,*,checkpoint=None,batch=32,max_records=100_000,max_nodes=100_000,max_clause_visits=10_000_000,max_epochs=10_000,seconds=None,on_checkpoint=None):
        comm=self.comm;root=self.rank==0;is_sat=kind=='sat'
        def prepare():
            b=_nat(batch,1,4096);mr=_nat(max_records,1,10_000_000);mn=_nat(max_nodes,1);mv=_nat(max_clause_visits,1);me=_nat(max_epochs,1)
            n,cap,need=_model_check(model,kind,independent,self.cap,mr,self.size,b)
            L=max(1,(n+63)//64)
            if self.backend=='gpu':_guard(cap,need+(32*len(model.clauses)*L if is_sat else 16*n*L)+b*(32*L+24))
            if not root and (checkpoint is not None or on_checkpoint is not None):raise ValueError('checkpoint and sink are rank-zero only')
            if on_checkpoint is not None and not callable(on_checkpoint):raise TypeError('invalid checkpoint sink')
            _deadline(seconds)
            return n,cap,b,mr,mn,mv,me,_fingerprint(model,kind)
        n,cap,b,mr,mn,mv,me,digest=_collective(comm,prepare)
        _same(comm,(n,cap,b,mr,mn,mv,me,digest,kind,independent,seconds))
        def setup():
            adj=None if is_sat else _adj(model,independent,cap)
            worker=BatchedSATScanDEV(model,backend=self.backend,gpu_device=self.device,batch=b,max_workspace_bytes=cap) if is_sat else (_BatchColor(adj,self.device,b) if self.backend=='gpu' else lambda ps:[_color(p,adj) for p in ps])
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
                if is_sat:scans=worker(state for _,state in local)
                else:
                    for _,(s,p) in local:local_best=_best(local_best,s)
                    counts=worker([p for _,(s,p) in local])
                for j,(i,(a,p)) in enumerate(local):
                    if is_sat:
                        c,u,k=scans[j];m=len(model.clauses)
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
