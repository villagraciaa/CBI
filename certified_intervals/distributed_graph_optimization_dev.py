"""DEV60 bounded delta-stepping and Boruvka on partition-local incoming CSR.
Collective sequential calls on a dedicated communicator. Exact integer candidates;
independent inherited host/MPI proof paths. No numerical certification yet.
"""
from __future__ import annotations
from ._gpu_lexsort_dev import integer_lexsort
from bisect import bisect_right
from operator import index
from .distributed_structure_dev import DistributedStructureDEV
from .distributed_integer_graph_dev import _INF, _BIAS
from .advanced_quantum_dev import _collective, _same
from .multigrid_dev import _host


class DistributedGraphOptimizationDEV(DistributedStructureDEV):
    """Nonnegative delta-stepping and signed Boruvka; CPU/GPU/MPI/MPI+GPU.

    Reuses immutable signed CSR and ghost schedule. Reciprocal arcs are separate
    undirected edges for Boruvka. Tie order is (weight, source, destination).
    No full graph or state replication; component proposals routed to owners.
    Object messages are bounded by a separate conservative logical byte cap.
    """
    def __init__(self,n,indptr,indices,weights,*,comm=None,backend='cpu',gpu_device=None,max_workspace_bytes=256*1024**2):
        def pre():
            N=index(n); cap=index(max_workspace_bytes); p=1 if comm is None else comm.Get_size(); r=0 if comm is None else comm.Get_rank()
            if not p<=N<=2**53 or cap<=0: raise ValueError('invalid graph controls')
            q,rem=divmod(N,p); v=q+int(r<rem); m=len(indices)
            extra=512*(v+1)+1024*m+256*p+8192
            if extra>=cap: raise MemoryError('optimization preflight cap')
            return N,cap,extra
        N,cap,extra=_collective(comm,pre); _same(comm,('graph_optimization',N,cap,backend))
        reserve=max([extra] if comm is None else comm.allgather(extra))
        super().__init__(N,indptr,indices,weights,comm=comm,backend=backend,gpu_device=gpu_device,max_workspace_bytes=cap-reserve)
        self.workspace_estimate+=extra
        self.optimization_cap=cap
        self.ends=tuple(b for a,b in self.g.parts)
        # Owner exchange can use spare capacity only; never allocate an unbounded
        # receive list on a heavily skewed root owner.
        self.message_cap=max(0,(cap-self.workspace_estimate)//1024)

    def _bucket_min(self,d,done,delta):
        xp=self.xp
        return self._global_min(_collective(self.comm,lambda:int(xp.min(xp.where((d!=_INF)&(~done),(d//xp.uint64(delta)),xp.uint64(_INF))).item())))

    def delta_stepping(self,source,*,delta=1,max_relaxations=None):
        """Nonnegative integer bucket SSSP with lexicographic (distance,hops).

        Light edges w<=delta close the current bucket, then heavy edges leave
        that bucket. Only active-source arcs are relaxed; incoming CSR masks
        still scan cached light/heavy edge lists. LIMIT is not a certificate.
        The default work cap n*(n+1) is conservative, not a speed guarantee.
        """
        xp=self.xp;g=self.g
        def controls():
            s=index(source); b=index(delta); k=self.n*(self.n+1) if max_relaxations is None else index(max_relaxations)
            if not 0<=s<self.n or not 1<=b<_BIAS or k<0:raise ValueError('delta controls')
            if any(int(w)<0 for w in self.hw):raise ValueError('delta stepping requires nonnegative weights')
            g._device();return s,b,k
        s,b,cap=_collective(self.comm,controls);_same(self.comm,('delta_stepping',s,b,cap))
        def init():
            d=xp.full(self.local_n,_INF,dtype=xp.uint64);h=d.copy();done=xp.zeros(self.local_n,dtype=xp.bool_)
            if self.start<=s<self.stop:d[s-self.start]=0;h[s-self.start]=0
            light=xp.nonzero(self.w<=b)[0];heavy=xp.nonzero(self.w>b)[0]
            return d,h,done,light,heavy
        d,h,done,light,heavy=_collective(self.comm,init);used=0
        def finish(status):
            enc=_collective(self.comm,lambda:xp.where(d==_INF,xp.uint64(_INF),d+xp.uint64(_BIAS)))
            return self._result(enc,h,used,status,signed=True)
        def relax(active,edges):
            # Two halo exchanges: encode inactive source by INF in distance.
            de=self._halo(_collective(self.comm,lambda:xp.where(active,d,xp.uint64(_INF))))
            he=self._halo(h)
            def local():
                sel=edges[de[self.cols[edges]]!=_INF];cols=self.cols[sel];rows=self.rows[sel]
                cand=de[cols]+self.w[sel].astype(xp.uint64);ch=he[cols]+xp.uint64(1)
                # A simple attaining path uses <n edges. Longer walks cannot
                # improve a nonnegative lexicographic shortest path.
                valid=(cand<_BIAS)&(ch<self.n);nd=d.copy()
                self._scatter(nd,rows,xp.where(valid,cand,xp.uint64(_INF)))
                nh=xp.where(nd==d,h,xp.uint64(_INF))
                self._scatter(nh,rows,xp.where(valid&(cand==nd[rows]),ch,xp.uint64(_INF)))
                changed=(nd!=d)|(nh!=h)
                if bool(xp.any(changed&done).item()):raise ArithmeticError('settled bucket modified')
                return nd,nh,changed
            return _collective(self.comm,local)
        while True:
            bucket=self._bucket_min(d,done,b)
            if bucket==_INF:return finish('CONVERGED')
            active=_collective(self.comm,lambda:(~done)&(d!=_INF)&(d//xp.uint64(b)==bucket))
            seen=_collective(self.comm,lambda:xp.zeros(self.local_n,dtype=xp.bool_))
            while self._any(_collective(self.comm,lambda:bool(xp.any(active).item()))):
                if used>=cap:return finish('LIMIT')
                seen=_collective(self.comm,lambda:seen|active)
                d,h,changed=relax(active,light);used+=1
                active=_collective(self.comm,lambda:changed&(~done)&(d!=_INF)&(d//xp.uint64(b)==bucket))
            if used>=cap:return finish('LIMIT')
            d,h,_=relax(seen,heavy);used+=1
            done=_collective(self.comm,lambda:done|seen)

    def _route(self,records):
        """Collective bounded object routing. Counts exchanged before payloads."""
        comm=self.comm;g=self.g
        counts=_collective(comm,lambda:[len(a) for a in records])
        recv=counts if comm is None else comm.alltoall(counts)
        def admit():
            if sum(counts)+sum(recv)>self.message_cap:raise MemoryError('component proposal exchange cap; increase workspace or repartition')
        _collective(comm,admit)
        result=records if comm is None else comm.alltoall(records)
        return result

    def boruvka_forest(self,*,max_phases=None,max_sweeps=None):
        """Signed MSF using simultaneous unique minimum outgoing edges.

        Each component owner chooses the minimum tuple among local proposals.
        Only selected edges are returned to edge owners. Components contract
        via min-label propagation along the accumulated forest. Distinct total
        edge order makes all chosen edges safe and acyclic, including ties.
        LIMIT may have incomplete labels; never asserts optimality.
        Verify converged output using inherited independent canonical Kruskal.
        """
        xp=self.xp;g=self.g;comm=self.comm
        def ctrl():
            p=self.n.bit_length() if max_phases is None else index(max_phases)
            s=self.n*(self.n.bit_length()+1) if max_sweeps is None else index(max_sweeps)
            if p<0 or s<0:raise ValueError('negative work cap')
            g._device();return p,s
        phases,sweeps=_collective(comm,ctrl);_same(comm,('boruvka',phases,sweeps))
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
                return sum(int(self.hw[j]) for j in js),len(js)
            w,count=_collective(comm,accept);del incoming
            count=g._sum(count)
            if count==0:raise ArithmeticError('no outgoing choice for nonempty crossing set')
            total+=g._sum(w);rounds+=1
            # Propagate root minima along selected edges only. Work can still
            # depend on forest diameter; no false logarithmic-time claim.
            chosen=_collective(comm,lambda:xp.nonzero(selected)[0])
            while True:
                if used>=sweeps:return self._finish_structure(labels,selected,total,rounds,'LIMIT')
                ext=self._halo(labels)
                def forward():
                    out=labels.copy();rev=xp.full(len(ext),_INF,dtype=xp.uint64)
                    self._scatter(out,self.rows[chosen],ext[self.cols[chosen]])
                    self._scatter(rev,self.cols[chosen],labels[self.rows[chosen]])
                    return out,rev
                out,rev=_collective(comm,forward);back=self._reverse(rev)
                new,changed=_collective(comm,lambda:(xp.minimum(out,back),bool(xp.any(xp.minimum(out,back)!=labels).item())))
                labels=new;used+=1
                if not self._any(changed):break

    def _modularity(self,communities,host):
        """Directed weighted modularity with exact integer group totals.
        Candidate uses cached strengths (exact integers under inherited bound),
        verifier independently scans original arcs. Returns exact Fraction.
        Labels may be any integers in [0,n); zero total weight is rejected.
        """
        from fractions import Fraction
        np=self.np;xp=np if host else self.xp;g=self.g;comm=self.comm
        def prep():
            if any(int(w)<0 for w in self.hw):raise ValueError('modularity requires nonnegative weights')
            g._device()
        _collective(comm,prep);_same(comm,('modularity',host))
        a=self._host_labels(communities)
        a=_collective(comm,lambda:xp.asarray(a));ext=self._halo(a,host)
        def contributions():
            groups={};internal=0;total=0
            if host:
                for i in range(self.local_n):
                    dst=int(a[i])
                    for j in range(int(g.host_ptr[i]),int(g.host_ptr[i+1])):
                        src=int(ext[g.host_cols[j]]);w=int(self.hw[j]);total+=w
                        if src==dst:internal+=w
                        groups.setdefault(dst,[0,0])[0]+=w
                        groups.setdefault(src,[0,0])[1]+=w
            else:
                # Every strength and total is an exact integer <=2^53.
                # Reduce group strengths in integer buffers, not FP64.
                roots,inv=xp.unique(a,return_inverse=True)
                ins=xp.zeros(len(roots),dtype=xp.uint64);outs=ins.copy()
                xp.add.at(ins,inv,g.in_strength.astype(xp.uint64));xp.add.at(outs,inv,g.out_strength.astype(xp.uint64))
                internal=int(xp.sum(xp.where(ext[self.cols]==a[self.rows],self.w,0),dtype=xp.int64).item())
                total=int(xp.sum(self.w,dtype=xp.int64).item())
                for r,i,o in zip(_host(roots,xp,np),_host(ins,xp,np),_host(outs,xp,np)):groups[int(r)]=(int(i),int(o))
            if len(groups)>self.message_cap:raise MemoryError('modularity group proposal cap')
            out=[[] for _ in range(g.size)]
            for r,(i,o) in groups.items():out[bisect_right(self.ends,r)].append((r,i,o))
            return out,internal,total
        out,inside,total=_collective(comm,contributions)
        total=g._sum(total);inside=g._sum(inside)
        if total<=0:raise ValueError('undefined modularity at zero total weight')
        incoming=self._route(out);del out
        def reduce():
            groups={}
            for batch in incoming:
                for r,i,o in batch:
                    pair=groups.setdefault(r,[0,0]);pair[0]+=i;pair[1]+=o
            return sum(i*o for i,o in groups.values())
        product=g._sum(_collective(comm,reduce))
        return Fraction(inside*total-product,total*total)

    def directed_modularity(self,communities):
        """Exact rational candidate for nonnegative directed weighted graph."""
        return self._modularity(communities,False)

    def verify_directed_modularity(self,communities,value):
        """Independent CPU/MPI exact arc replay, no candidate strengths reused."""
        from fractions import Fraction
        q=_collective(self.comm,lambda:Fraction(value));_same(self.comm,('verify_modularity_value',q))
        return self._modularity(communities,True)==q
