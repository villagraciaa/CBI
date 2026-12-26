"""DEV62 exact distributed connectivity. Candidate NumPy/CuPy, typed MPI.
Sequential collective calls; no complete graph or vertex-state gather.
Cut tests are deliberately bounded reference-quality deletion algorithms.
"""
from __future__ import annotations
from ._gpu_lexsort_dev import integer_lexsort
from dataclasses import dataclass
from operator import index
from .advanced_quantum_dev import _collective, _same
from .distributed_frontier_dev import DistributedFrontierDEV
from .distributed_integer_graph_dev import _INF
from .multigrid_dev import _host


@dataclass(frozen=True, slots=True)
class DistributedCutResultDEV:
    start: int
    stop: int
    local_bridge_indptr: object
    local_bridge_neighbors: object
    local_bridges: object
    local_articulation: object
    rounds: int
    converged: bool
    verification_certified: bool = False


class DistributedConnectivityDEV(DistributedFrontierDEV):
    """Root hooking, directed push SCC and simple-undirected cut metrics.

    Inherits signed integer graph admission and dedicated communicator contract.
    GPU local expansion, sorting, minimum reductions and pointer gathers; MPI
    host-staged typed messages. All outputs are rank-local host arrays.
    """
    def _lookup_owned(self, keys, values, *, host=False, fixed=0):
        """Typed owner lookup, unique requests then reverse response schedule.
        All ranks call including empty requesters; no replication of values.
        keys: local NumPy/CuPy int64 or uint64; values: local uint64 vector.
        """
        np=self.np; xp=np if host else self.xp; comm=self.comm; g=self.g
        def pack():
            if self.workspace_estimate+fixed+128*(len(keys)+self.local_n+1)>self.frontier_cap:
                raise MemoryError('owner lookup scratch cap')
            unique, inv=xp.unique(keys,return_inverse=True)
            a=np.ascontiguousarray(_host(unique,xp,np),dtype=np.int64)
            if len(a) and (a[0]<0 or a[-1]>=self.n):raise ValueError('invalid lookup key')
            ends=np.searchsorted(a,self.owner_ends,side='left')
            counts=list(map(int,np.diff(np.concatenate((np.zeros(1,dtype=np.int64),ends)))))
            return a,inv,counts
        a,inv,sc=_collective(comm,pack)
        rc=sc if comm is None else comm.alltoall(sc)
        def admit():
            ns=sum(sc);nr=sum(rc)
            if max(ns,nr)>=2**31-1:raise ValueError('owner lookup MPI count cap')
            if self.workspace_estimate+fixed+128*(len(keys)+self.local_n+ns+nr+1)>self.frontier_cap:
                raise MemoryError('owner lookup message cap')
            def offsets(c):
                out=[];s=0
                for k in c:out.append(s);s+=k
                return out
            return np.empty(nr,dtype=np.int64),offsets(sc),offsets(rc)
        requests,sd,rd=_collective(comm,admit)
        if comm is None:requests[:]=a
        else:comm.Alltoallv([a,sc,sd,g.mpi.INT64_T],[requests,rc,rd,g.mpi.INT64_T])
        def respond():
            if len(requests) and (np.any(requests<self.start) or np.any(requests>=self.stop)):
                raise ValueError('owner lookup routing mismatch')
            out=xp.asarray(requests-self.start)
            return np.ascontiguousarray(_host(values[out],xp,np),dtype=np.uint64),np.empty(len(a),dtype=np.uint64)
        answers,received=_collective(comm,respond)
        if comm is None:received[:]=answers
        else:comm.Alltoallv([answers,rc,rd,g.mpi.UINT64_T],[received,sc,sd,g.mpi.UINT64_T])
        return _collective(comm,lambda:xp.asarray(received)[inv])

    def _hook_contract(self, selected, cap, initial=None):
        """Contract undirected edges via monotone root hooks and pointer doubling.
        selected is local arc index vector. Root hooks never form cycles.
        Returns min-ID labels on convergence; LIMIT is not a certificate.
        """
        xp=self.xp;np=self.np;comm=self.comm
        fixed=192*(self.local_n+len(selected)+1)
        def init():
            self._admit_connectivity(fixed)
            return self.ids.copy() if initial is None else initial.copy()
        p=_collective(comm,init);used=0
        while True:
            ext=self._halo(p)
            def proposals():
                a=ext[self.cols[selected]];b=p[self.rows[selected]]
                mask=a!=b;a=a[mask];b=b[mask]
                r=xp.maximum(a,b);s=xp.minimum(a,b)
                if not len(r):return np.empty((0,2),dtype=np.int64)
                order=integer_lexsort(xp,(s,r));r=r[order];s=s[order]
                keep=xp.ones(len(r),dtype=xp.bool_);keep[1:]=r[1:]!=r[:-1]
                return np.ascontiguousarray(_host(xp.stack((r[keep],s[keep]),axis=1),xp,np),dtype=np.int64)
            rec=_collective(comm,proposals)
            if not self._any(len(rec)>0):return p,used,True
            if used>=cap:return p,used,False
            received=self._exchange_records(rec,fixed=fixed);del rec
            def hook():
                q=p.copy();a=xp.asarray(received[:,0]-self.start,dtype=xp.int32);b=xp.asarray(received[:,1],dtype=xp.uint64)
                if bool(xp.any((a<0)|(a>=self.local_n)).item()) or bool(xp.any(p[a]!=self.ids[a]).item()):
                    raise ArithmeticError('nonroot hook or owner mismatch')
                self._scatter(q,a,b);return q
            p=_collective(comm,hook);del received;used+=1
            # Every parent is <= its vertex. Doubling reaches root in at most
            # ceil(log2(n)) jumps, followed by one fixed-point confirmation.
            for _ in range(self.n.bit_length()+1):
                if used>=cap:return p,used,False
                q=self._lookup_owned(p,p,fixed=fixed);used+=1
                changed=_collective(comm,lambda:bool(xp.any(q!=p).item()));p=q
                if not self._any(changed):break
            else:raise ArithmeticError('monotone pointer compression invariant')

    def _admit_connectivity(self,fixed):
        if self.workspace_estimate+fixed>self.frontier_cap:raise MemoryError('connectivity logical workspace cap')

    def contracted_components(self, *, max_rounds=None):
        """Exact weak connected component labels, accelerated root contraction.
        Counts hook and pointer-jump rounds; no global logarithmic bound on hooks.
        """
        cap=self._controls('contracted_components',max_rounds,self.n*(self.n.bit_length()+2))
        def prep():
            self._admit_connectivity(256*(self.local_n+self.g.m+1))
            return self.xp.arange(self.g.m,dtype=self.xp.int32)
        idx=_collective(self.comm,prep);p,k,ok=self._hook_contract(idx,cap)
        return self._finish_structure(p,None,None,k,'CONVERGED' if ok else 'LIMIT')

    def boruvka_hook_forest(self,*,max_phases=None,max_sweeps=None):
        """Signed MSF using simultaneous unique minimum outgoing edges.

        Each component owner chooses the minimum tuple among local proposals.
        Only selected edges are returned to edge owners. Components contract
        via monotone root hooks and pointer jumping along newly selected edges. Distinct total
        edge order makes all chosen edges safe and acyclic, including ties.
        LIMIT may have incomplete labels; never asserts optimality.
        Verify converged output using inherited independent canonical Kruskal.
        """
        from bisect import bisect_right
        xp=self.xp;g=self.g;comm=self.comm
        def ctrl():
            p=self.n.bit_length() if max_phases is None else index(max_phases)
            s=self.n*(self.n.bit_length()+2) if max_sweeps is None else index(max_sweeps)
            if p<0 or s<0:raise ValueError('negative work cap')
            g._device();self._admit_connectivity(256*(self.local_n+self.g.m+1));return p,s
        phases,sweeps=_collective(comm,ctrl);_same(comm,('boruvka_hook',phases,sweeps))
        labels,selected=_collective(comm,lambda:(self.ids.copy(),xp.zeros(g.m,dtype=xp.bool_)))
        total=0;rounds=0;used=0
        while True:
            ext=self._halo(labels)
            def crossing():
                return xp.nonzero(ext[self.cols]!=labels[self.rows])[0]
            edge=_collective(comm,crossing)
            if not self._any(len(edge)>0):return self._finish_structure(labels,selected,total,rounds,'CONVERGED')
            if rounds>=phases:return self._finish_structure(labels,selected,total,rounds,'LIMIT')
            def propose():
                # Select one minimum edge per locally incident component on
                # device by exact lexicographic sort, not a floating surrogate.
                a=ext[self.cols[edge]];b=labels[self.rows[edge]]
                roots=xp.concatenate((a,b));jj=xp.concatenate((edge,edge))
                order=integer_lexsort(xp,(self.dst[jj],self.src[jj],self.w[jj],roots));rr=roots[order]; jj=jj[order]
                first=xp.ones(len(rr),dtype=xp.bool_)
                if len(rr)>1:first[1:]=rr[1:]!=rr[:-1]
                rr=rr[first];jj=jj[first]
                if len(rr)>self.message_cap:raise MemoryError('local component proposal cap')
                root=_host(rr,xp,self.np); j=_host(jj,xp,self.np)
                ww=_host(self.w[jj],xp,self.np);uu=_host(self.src[jj],xp,self.np);vv=_host(self.dst[jj],xp,self.np)
                out=[[] for _ in range(g.size)]
                for r,i,w,u,v in zip(root,j,ww,uu,vv):
                    out[bisect_right(self.ends,int(r))].append((int(r),int(w),int(u),int(v),g.rank,int(i)))
                return out
            proposals=_collective(comm,propose);incoming=self._route(proposals);del proposals
            def choose():
                best={}
                for batch in incoming:
                    for r,*key in batch:
                        key=tuple(key)
                        if r not in best or key<best[r]:best[r]=key
                out=[[] for _ in range(g.size)]
                for w,u,v,owner,i in best.values():out[owner].append(i)
                return out
            choices=_collective(comm,choose);del incoming
            incoming=self._route(choices);del choices
            def accept():
                js=sorted({j for batch in incoming for j in batch});idx=xp.asarray(js,dtype=xp.int64)
                if bool(xp.any(selected[idx]).item()):raise ArithmeticError('duplicate forest edge across phases')
                selected[idx]=True
                return sum(int(self.hw[j]) for j in js),len(js),idx
            w,count,chosen=_collective(comm,accept);del incoming
            count=g._sum(count)
            if count==0:raise ArithmeticError('no outgoing choice for nonempty crossing set')
            total+=g._sum(w);rounds+=1
            # Start from previously compressed component roots; only newly
            # selected edges enter the hook operation. Old edges are internal.
            labels,k,ok=self._hook_contract(chosen,sweeps-used,initial=labels);used+=k
            if not ok:return self._finish_structure(labels,selected,total,rounds,'LIMIT')

    def verify_contracted_components(self, labels, *, max_rounds=None):
        """Independent exact host/MPI min-label relaxation on original arcs."""
        cap=self._controls('verify_contracted_components',max_rounds,self.n)
        claim=self._host_labels(labels);np=self.np;g=self.g
        def init():
            self._admit_connectivity(128*(self.local_n+1)+64*self.g.ghost_n)
            return np.arange(self.start,self.stop,dtype=np.uint64)
        a=_collective(self.comm,init)
        for _ in range(cap):
            ext=self._halo(a,True)
            def step():
                b=a.copy();rev=np.full(len(ext),_INF,dtype=np.uint64)
                for i in range(self.local_n):
                    for j in range(int(g.host_ptr[i]),int(g.host_ptr[i+1])):
                        u=int(g.host_cols[j]);b[i]=min(b[i],ext[u]);rev[u]=min(rev[u],a[i])
                return b,rev
            b,rev=_collective(self.comm,step);c=self._reverse(rev,True)
            new=_collective(self.comm,lambda:np.minimum(b,c))
            stable=not self._any(_collective(self.comm,lambda:bool(np.any(new!=a))))
            a=new
            if stable:return not self._any(_collective(self.comm,lambda:bool(np.any(a!=claim))))
        return False

    def _push_reach(self,source,active,ptr,cols,budget,*,host=False,removed=-1,cut=None,fixed=0,target=None):
        """Restricted push BFS. Optionally delete a vertex or undirected edge.
        If target supplied, stop once reached (positive reachability only).
        Host replay enumerates CSR slices in Python independently of GPU indexing.
        """
        np=self.np;xp=np if host else self.xp;comm=self.comm
        def init():
            self._admit_connectivity(fixed+128*(self.local_n+1))
            seen=xp.zeros(self.local_n,dtype=xp.bool_);f=xp.empty(0,dtype=xp.int64)
            if self.start<=source<self.stop and source!=removed and bool(active[source-self.start].item()):
                f=xp.asarray([source-self.start],dtype=xp.int64);seen[f]=True
            return seen,f
        seen,f=_collective(comm,init);used=0
        while self._any(len(f)>0):
            if target is not None:
                got=_collective(comm,lambda:bool(seen[target-self.start].item()) if self.start<=target<self.stop else False)
                if self._any(got):return seen,used,True
            if used>=budget:return seen,used,False
            def expand():
                lengths=ptr[f+1]-ptr[f];count=int(xp.sum(lengths,dtype=xp.int64).item())
                self._admit_connectivity(fixed+128*(self.local_n+count+1))
                if host:
                    result=set()
                    for i in f:
                        u=int(i)+self.start
                        for j in range(int(ptr[i]),int(ptr[i+1])):
                            v=int(cols[j])
                            if v!=removed and (cut is None or (u,v)!=cut and (v,u)!=cut):result.add(v)
                    return np.asarray(sorted(result),dtype=np.int64).reshape(-1,1)
                if not count:return np.empty((0,1),dtype=np.int64)
                prefix=xp.cumsum(lengths,dtype=xp.int64)-lengths
                off=xp.arange(count,dtype=xp.int64)+xp.repeat(ptr[f]-prefix,lengths)
                dst=cols[off];keep=dst!=removed
                if cut is not None:
                    u=xp.repeat(f+self.start,lengths);a,b=cut
                    keep&=~(((u==a)&(dst==b))|((u==b)&(dst==a)))
                dst=xp.unique(dst[keep])
                return np.ascontiguousarray(_host(dst,xp,np).reshape(-1,1),dtype=np.int64)
            rec=_collective(comm,expand);recv=self._exchange_records(rec,fixed=fixed+128*(self.local_n+1));del rec
            def discover():
                v=xp.unique(xp.asarray(recv[:,0]))-self.start
                if bool(xp.any((v<0)|(v>=self.local_n)).item()):raise ValueError('reachability owner mismatch')
                v=v[active[v]&(~seen[v])];seen[v]=True;return v
            f=_collective(comm,discover);del recv;used+=1
        return seen,used,True

    def frontier_strong_components(self, *, max_rounds=None):
        """Trim vertices with no active nonloop in/out edge, then push F/B SCC.
        Trimming removes only singleton SCCs. Pivot is least unassigned ID.
        Uses cached outgoing CSR and original incoming CSR for reverse traversal.
        """
        cap=self._controls('frontier_scc',max_rounds,3*self.n*self.n+self.n)
        xp=self.xp;np=self.np;comm=self.comm
        fixed=192*(self.local_n+self.g.m+1)
        def init():
            self._admit_connectivity(fixed)
            return xp.full(self.local_n,_INF,dtype=xp.uint64),xp.asarray(self.g.host_ptr,dtype=xp.int64),self.src.astype(xp.int64)
        labels,rptr,rcols=_collective(comm,init);used=0
        while True:
            active,p=_collective(comm,lambda:(labels==_INF,int(xp.min(xp.where(labels==_INF,self.ids,xp.uint64(_INF))).item())))
            pivot=self._global_min(p)
            if pivot==_INF:return self._finish_structure(labels,None,None,used,'CONVERGED')
            if used>=cap:return self._finish_structure(labels,None,None,used,'LIMIT')
            ext=self._halo(_collective(comm,lambda:xp.where(active,xp.uint64(0),xp.uint64(1))))
            def trim_prepare():
                inc=xp.ones(self.local_n,dtype=xp.uint64);rev=xp.ones(len(ext),dtype=xp.uint64)
                k=xp.nonzero(self.src!=self.dst)[0]
                self._scatter(inc,self.rows[k],ext[self.cols[k]])
                self._scatter(rev,self.cols[k],ext[self.rows[k]])
                return inc,rev
            inc,rev=_collective(comm,trim_prepare);out=self._reverse(rev);used+=1
            def trim():
                mask=active&((inc!=0)|(out!=0));return xp.where(mask,self.ids,labels),bool(xp.any(mask).item())
            labels,changed=_collective(comm,trim)
            if self._any(changed):continue
            f,k,ok=self._push_reach(pivot,active,self.out_ptr,self.out_cols,cap-used,fixed=fixed);used+=k
            if not ok:return self._finish_structure(labels,None,None,used,'LIMIT')
            b,k,ok=self._push_reach(pivot,active,rptr,rcols,cap-used,fixed=fixed);used+=k
            if not ok:return self._finish_structure(labels,None,None,used,'LIMIT')
            labels=_collective(comm,lambda:xp.where(f&b,xp.uint64(pivot),labels))

    def _cut_metrics(self, cap, host):
        """Exact deletion tests on simple undirected projection. Work capped by
        collective BFS rounds, not by a claim of near-linear lowlink complexity.
        Bridge iff endpoints disconnected after edge deletion. Articulation iff
        original neighbors not all mutually reachable after vertex deletion.
        """
        np=self.np;xp=np if host else self.xp;comm=self.comm;g=self.g
        ptr,cols,fp,fc=self._reference_projection() if host else (self.simple_ptr,self.simple_cols,self.forward_ptr,self.forward_cols)
        fixed=192*(self.local_n+1)+64*(len(cols)+len(fc)+1)
        def init():
            self._admit_connectivity(fixed)
            return np.ascontiguousarray(_host(ptr,xp,np)).copy(),np.ascontiguousarray(_host(fp,xp,np)).copy(),np.ascontiguousarray(_host(fc,xp,np)).copy(),xp.ones(self.local_n,dtype=xp.bool_),np.full(len(fc),-1,dtype=np.int8),np.full(self.local_n,-1,dtype=np.int8)
        hp,hfp,hfc,active,bridges,art=_collective(comm,init);used=0
        def result(ok):return DistributedCutResultDEV(self.start,self.stop,hfp,hfc,bridges,art,used,ok)
        # Vertex order implicit; only owner broadcasts scalar degree and target.
        from bisect import bisect_right
        todo=_collective(comm,lambda:np.flatnonzero(np.diff(hp)>0));head=0
        _collective(comm,lambda:art.__setitem__(np.diff(hp)<2,0))
        while True:
            local=int(todo[head])+self.start if head<len(todo) else _INF
            u=self._global_min(local)
            if u==_INF:break
            owner=bisect_right(self.ends,u);i=u-self.start
            if g.rank==owner:head+=1
            degree,forward,root=_collective(comm,lambda:(int(hp[i+1]-hp[i]),int(hfp[i+1]-hfp[i]),int(cols[int(hp[i])].item()) if hp[i+1]>hp[i] else -1) if g.rank==owner else (0,0,-1))
            if comm is not None:degree,forward,root=comm.bcast((degree,forward,root),root=owner)
            if degree<2:
                if g.rank==owner:art[i]=0
            else:
                seen,k,ok=self._push_reach(root,active,ptr,cols,cap-used,host=host,removed=u,fixed=fixed);used+=k
                if not ok:return result(False)
                keys=_collective(comm,lambda:cols[int(hp[i]):int(hp[i+1])] if g.rank==owner else xp.empty(0,dtype=xp.int64))
                reached=self._lookup_owned(keys,_collective(comm,lambda:seen.astype(xp.uint64)),host=host,fixed=fixed)
                bad=_collective(comm,lambda:bool(xp.any(reached==0).item()))
                if g.rank==owner:art[i]=int(bad)
            for j in range(forward):
                v=int(hfc[int(hfp[i])+j]) if g.rank==owner else -1
                if comm is not None:v=comm.bcast(v,root=owner)
                seen,k,ok=self._push_reach(u,active,ptr,cols,cap-used,host=host,cut=(u,v),fixed=fixed,target=v);used+=k
                if not ok:return result(False)
                got=_collective(comm,lambda:bool(seen[v-self.start].item()) if self.start<=v<self.stop else False)
                connected=self._any(got)
                if g.rank==owner:bridges[int(hfp[i])+j]=int(not connected)
        return result(True)

    def cut_metrics(self,*,max_rounds=1_000_000):
        """Local bridge mask on ID-forward simple CSR and articulation mask.
        0/1 labels, -1 means untested; converged=False on BFS-round limit.
        """
        cap=self._controls('cut_metrics',max_rounds,self.n*(self.n*self.n+self.n))
        return self._cut_metrics(cap,False)

    def verify_cut_metrics(self,result,*,max_rounds=1_000_000):
        """Independent CPU/MPI projection rebuild and Python CSR deletion replay.
        Refuses incomplete claims or replay. Shares transport implementation.
        """
        cap=self._controls('verify_cut_metrics',max_rounds,self.n*(self.n*self.n+self.n))
        valid=_collective(self.comm,lambda:bool(result.converged and result.start==self.start and result.stop==self.stop))
        if self._any(not valid):return False
        ref=self._cut_metrics(cap,True);np=self.np
        def compare():
            if not ref.converged:return False
            for k in ('local_bridge_indptr','local_bridge_neighbors','local_bridges','local_articulation'):
                claimed=np.asarray(getattr(result,k))
                if claimed.dtype.kind not in 'iu' or not np.array_equal(getattr(ref,k),claimed):return False
            return True
        valid=_collective(self.comm,compare)
        return not self._any(not valid)
