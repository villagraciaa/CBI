"""Partition-local directed SCC, topological layers and signed minimum forest.
DEV58: candidate CPU/CUDA paths and independent exact host/MPI checks.
All calls collective on the same dedicated communicator; no global graph gather.
"""
from __future__ import annotations
from ._gpu_lexsort_dev import integer_lexsort
from dataclasses import dataclass
from operator import index
from .distributed_integer_graph_dev import DistributedIntegerGraphDEV, _INF
from .advanced_quantum_dev import _collective, _same
from .multigrid_dev import _host


@dataclass(frozen=True, slots=True)
class DistributedStructureResultDEV:
    local_labels: object
    local_selected: object | None
    total_weight: int | None
    start: int
    stop: int
    iterations: int
    converged: bool
    status: str
    verification_certified: bool = False


class DistributedStructureDEV(DistributedIntegerGraphDEV):
    """Incoming CSR, directed for SCC/topology; undirected arc projection for MSF.

    Opposite directed arcs are distinct parallel undirected candidates for MSF.
    Loops never enter MSF, but count as cycles for topological ordering.
    SCC labels are minimum global vertex IDs; topological layers are zero-based.
    -1 denotes unfinished/unremoved vertices. MSF mask aligns with local input
    arcs. Signed exact int64 weights and inherited admission bounds apply.
    """
    def __init__(self,n,indptr,indices,weights,*,comm=None,backend='cpu',gpu_device=None,max_workspace_bytes=256*1024**2):
        def prep():
            N=index(n); cap=index(max_workspace_bytes); p=1 if comm is None else comm.Get_size(); r=0 if comm is None else comm.Get_rank()
            if not p<=N<=2**53 or cap<=0: raise ValueError('invalid graph controls')
            q,rem=divmod(N,p); v=q+int(r<rem); m=len(indices)
            extra=192*(v+1)+192*m+8192
            if extra>=cap: raise MemoryError('structural graph preflight cap')
            return N,cap,extra
        N,cap,extra=_collective(comm,prep); _same(comm,('structure_init',N,cap,backend))
        reserve=max([extra] if comm is None else comm.allgather(extra))
        super().__init__(N,indptr,indices,weights,comm=comm,backend=backend,gpu_device=gpu_device,max_workspace_bytes=cap-reserve)
        np,xp=self.np,self.xp
        def setup():
            self.g._device()
            self.workspace_estimate+=extra
            if self.workspace_estimate>cap: raise MemoryError('structural graph cap')
            self.host_src=np.fromiter(map(index,indices),dtype=np.uint64,count=self.g.m)
            self.host_dst=np.repeat(np.arange(self.start,self.stop,dtype=np.uint64),np.diff(self.g.host_ptr))
            self.src=xp.asarray(self.host_src); self.dst=xp.asarray(self.host_dst)
        _collective(comm,setup)

    def _global_min(self,x):
        return x if self.comm is None else self.comm.allreduce(x,op=self.g.mpi.MIN)

    def _controls(self,kind,limit,bound):
        def prep():
            k=bound if limit is None else index(limit)
            if k<0: raise ValueError('negative work limit')
            self.g._device(); return min(k,bound)
        k=_collective(self.comm,prep); _same(self.comm,(kind,k)); return k

    def _finish_structure(self,labels,selected,weight,k,status,host=False):
        np=self.np; xp=np if host else self.xp
        def finish():
            raw=_host(labels,xp,np); a=np.where(raw==_INF,np.uint64(0),raw).astype(np.int64); a[raw==_INF]=-1
            b=None if selected is None else _host(selected,xp,np).astype(np.bool_,copy=True)
            return DistributedStructureResultDEV(a,b,weight,self.start,self.stop,k,status in ('CONVERGED','CYCLIC'),'DEV_'+status+'_PENDING')
        return _collective(self.comm,finish)

    def _reach(self,pivot,active,reverse,budget,host=False):
        """0=reachable, 1=unreached. Restricted directed reachability.
        Host replay scans original CSR independently of device scatter kernels.
        Returns (state, sweeps, fixed point)."""
        np=self.np; xp=np if host else self.xp; g=self.g
        def init():
            state=xp.ones(self.local_n,dtype=xp.uint64)
            if self.start<=pivot<self.stop: state[pivot-self.start]=0
            return state
        state=_collective(self.comm,init)
        for k in range(1,min(budget,self.n)+1):
            ext=None if reverse else self._halo(state,host)
            def advance():
                if not reverse:
                    out=state.copy()
                    if host:
                        for i in range(self.local_n):
                            if active[i]:
                                for j in range(int(g.host_ptr[i]),int(g.host_ptr[i+1])):
                                    if ext[g.host_cols[j]]==0: out[i]=0; break
                    else: self._scatter(out,self.rows,ext[self.cols])
                    return xp.where(active,out,xp.uint64(1)),None
                rev=xp.ones(self.local_n+g.ghost_n,dtype=xp.uint64)
                if host:
                    for i in range(self.local_n):
                        if state[i]==0:
                            for j in range(int(g.host_ptr[i]),int(g.host_ptr[i+1])): rev[g.host_cols[j]]=0
                else: self._scatter(rev,self.cols,state[self.rows])
                return None,rev
            out,rev=_collective(self.comm,advance)
            if reverse:
                incoming=self._reverse(rev,host)
                out=_collective(self.comm,lambda:xp.where(active,xp.minimum(state,incoming),xp.uint64(1)))
            changed=_collective(self.comm,lambda:bool(xp.any(out!=state).item())); state=out
            if not self._any(changed): return state,k,True
        return state,min(budget,self.n),False

    def _scc(self,cap,host=False):
        np=self.np; xp=np if host else self.xp
        ids=_collective(self.comm,lambda:np.arange(self.start,self.stop,dtype=np.uint64) if host else self.ids)
        labels=_collective(self.comm,lambda:xp.full(self.local_n,_INF,dtype=xp.uint64)); used=0
        while True:
            active,p=_collective(self.comm,lambda:(labels==_INF,int(xp.min(xp.where(labels==_INF,ids,xp.uint64(_INF))).item())))
            pivot=self._global_min(p)
            if pivot==_INF: return labels,used,True
            f,k,ok=self._reach(pivot,active,False,cap-used,host); used+=k
            if not ok: return labels,used,False
            b,k,ok=self._reach(pivot,active,True,cap-used,host); used+=k
            if not ok: return labels,used,False
            labels=_collective(self.comm,lambda:xp.where((f==0)&(b==0),xp.uint64(pivot),labels))

    def strongly_connected_components(self,*,max_rounds=None):
        """Exact SCC decomposition by forward/backward reachability of minimum
        unassigned pivot. At most 2*n*n sweeps; explicit cap returns LIMIT.
        No full transposed graph, dense reachability or global labels gather."""
        cap=self._controls('structural_scc',max_rounds,2*self.n*self.n)
        labels,k,ok=self._scc(cap)
        return self._finish_structure(labels,None,None,k,'CONVERGED' if ok else 'LIMIT')

    def _host_labels(self,labels,allow_unassigned=False):
        def prep():
            if len(labels)!=self.local_n: raise ValueError('local label count')
            a=tuple(map(index,labels)); lower=-1 if allow_unassigned else 0
            if any(not lower<=v<self.n for v in a): raise ValueError('label range')
            return self.np.asarray([_INF if v==-1 else v for v in a],dtype=self.np.uint64)
        return _collective(self.comm,prep)

    def verify_strong_components(self,labels,*,max_rounds=None):
        """Independent exact host CSR replay of canonical SCC partition.
        False on incomplete replay; no GPU-produced label assumed correct."""
        cap=self._controls('verify_structural_scc',max_rounds,2*self.n*self.n)
        a=self._host_labels(labels); b,_,ok=self._scc(cap,True)
        same=_collective(self.comm,lambda:bool(self.np.array_equal(a,b)))
        return ok and self.g._sum(int(same))==self.g.size

    def topological_order(self,*,max_rounds=None):
        """Parallel Kahn source elimination. Sort by (layer, global ID) to
        obtain an implicit total ordering; residual -1 vertices witness a cycle
        if every remaining vertex has a predecessor in that residual."""
        cap=self._controls('structural_topology',max_rounds,self.n+1); xp=self.xp
        labels=_collective(self.comm,lambda:xp.full(self.local_n,_INF,dtype=xp.uint64))
        for k in range(cap):
            active=_collective(self.comm,lambda:(labels==_INF).astype(xp.uint64))
            if not self._any(_collective(self.comm,lambda:bool(xp.any(active).item()))):
                return self._finish_structure(labels,None,None,k,'CONVERGED')
            ext=self._halo(active)
            def advance():
                # min of 1-active: 0 indicates at least one remaining predecessor
                free=xp.ones(self.local_n,dtype=xp.uint64); self._scatter(free,self.rows,1-ext[self.cols]); mask=(active!=0)&(free!=0)
                return xp.where(mask,xp.uint64(k),labels),bool(xp.any(mask).item())
            labels,changed=_collective(self.comm,advance)
            if not self._any(changed): return self._finish_structure(labels,None,None,k+1,'CYCLIC')
        done=not self._any(_collective(self.comm,lambda:bool(xp.any(labels==_INF).item())))
        return self._finish_structure(labels,None,None,cap,'CONVERGED' if done else 'LIMIT')

    def verify_topological_order(self,labels,*,cyclic=False):
        """Exact independent arc check. Acyclic: strict rank increase on every
        arc. Cyclic: nonempty residual with an incoming residual arc per vertex.
        No claim about eliminated layers needed for the cycle witness."""
        flag=_collective(self.comm,lambda:bool(cyclic)); _same(self.comm,('verify_structural_topology',flag))
        a=self._host_labels(labels,flag); e=self._halo(a,True); g=self.g
        def check():
            count=0
            for i in range(self.local_n):
                v=int(a[i]); lo=int(g.host_ptr[i]); hi=int(g.host_ptr[i+1])
                if flag:
                    if v==_INF:
                        count+=1
                        if not any(e[g.host_cols[j]]==_INF for j in range(lo,hi)): return False,count
                elif v==_INF or any(int(e[g.host_cols[j]])>=v for j in range(lo,hi)): return False,count
            return True,count
        ok,count=_collective(self.comm,check); valid=g._sum(int(ok))==g.size
        return valid and (not flag or g._sum(count)>0)

    def _forest(self,cap,host=False):
        """Deterministic Kruskal with distributed minimum crossing edge.
        GPU candidates sort locally and select first eligible arc on device;
        host replay independently scans the sorted original arc sequence.
        Labels are min IDs. Only one candidate tuple/rank is exchanged per merge.
        """
        np=self.np; xp=np if host else self.xp; g=self.g
        def init():
            if host:
                ids=np.arange(self.start,self.stop,dtype=np.uint64); order=np.lexsort((self.host_dst,self.host_src,self.hw)); w=self.hw
            else:
                ids=self.ids.copy(); order=integer_lexsort(xp,(self.dst,self.src,self.w)); w=self.w
            return ids,order,w,xp.zeros(g.m,dtype=xp.bool_)
        labels,order,w,selected=_collective(self.comm,init); total=0; used=0; head=0
        while True:
            ext=self._halo(labels,host)
            def proposal():
                nonlocal head
                if host:
                    while head<len(order):
                        j=int(order[head]); a=int(ext[g.host_cols[j]]); b=int(labels[int(self.host_dst[j])-self.start])
                        if a!=b: return (int(w[j]),int(self.host_src[j]),int(self.host_dst[j]),g.rank,j,a,b)
                        head+=1
                    return None
                if head==len(order): return None
                suffix=order[head:]; mask=ext[self.cols[suffix]]!=labels[self.rows[suffix]]
                if not bool(xp.any(mask).item()): head=len(order); return None
                head+=int(xp.argmax(mask).item()); j=int(order[head].item())
                return (int(w[j].item()),int(self.src[j].item()),int(self.dst[j].item()),g.rank,j,int(ext[self.cols[j]].item()),int(labels[self.rows[j]].item()))
            local=_collective(self.comm,proposal); candidates=[local] if self.comm is None else self.comm.allgather(local)
            winner=min((x for x in candidates if x is not None),default=None)
            if winner is None: return labels,selected,total,used,True
            if used>=cap: return labels,selected,total,used,False
            weight,_,_,owner,j,a,b=winner
            def merge():
                if g.rank==owner: selected[j]=True
                # All vertices of the two components share their label. Relabel
                # the larger component ID globally, not just the edge endpoints.
                return xp.where(labels==max(a,b),xp.uint64(min(a,b)),labels)
            labels=_collective(self.comm,merge); total+=weight; used+=1
            if used==self.n-1: return labels,selected,total,used,True

    def minimum_spanning_forest(self,*,max_merges=None):
        """Exact signed minimum spanning forest of undirected arc projection.
        Global tie key (weight,source,target), self-loops excluded automatically.
        Returns local selected-arc mask, canonical labels and exact Python total.
        LIMIT retains an acyclic feasible subforest but not an optimality claim."""
        cap=self._controls('structural_msf',max_merges,self.n-1)
        a,b,w,k,ok=self._forest(cap)
        return self._finish_structure(a,b,w,k,'CONVERGED' if ok else 'LIMIT')

    def verify_minimum_spanning_forest(self,labels,selected,total_weight,*,max_merges=None):
        """Independent exact host Kruskal replay of the deterministic tie rule.
        Rejects alternate equal-weight forests (this is a canonical witness).
        False on incomplete replay; checks mask, component labels and total."""
        cap=self._controls('verify_structural_msf',max_merges,self.n-1); a=self._host_labels(labels); np=self.np
        def prep():
            if len(selected)!=self.g.m: raise ValueError('local mask length')
            # np.bool_ is accepted explicitly; no truthy coercion of other data.
            v=tuple(int(x) if isinstance(x,(bool,np.bool_)) else index(x) for x in selected)
            if any(x not in (0,1) for x in v): raise ValueError('invalid selected mask')
            return np.asarray(v,dtype=np.bool_),index(total_weight)
        b,w=_collective(self.comm,prep); _same(self.comm,('verify_structural_msf_weight',w))
        aa,bb,ww,_,ok=self._forest(cap,True)
        same=_collective(self.comm,lambda:bool(ww==w and np.array_equal(a,aa) and np.array_equal(b,bb)))
        return ok and self.g._sum(int(same))==self.g.size
