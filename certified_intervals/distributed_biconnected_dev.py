"""DEV64 spanning-forest biconnectivity, exact integer CPU/GPU/MPI candidates.
Simple undirected projection. Independent deletion verifier inherited. No
runtime certification. Collective calls on dedicated communicator only.
"""
from .advanced_quantum_dev import _collective, _same
from .distributed_sparse_frontier_dev import DistributedSparseFrontierDEV
from .distributed_connectivity_dev import DistributedCutResultDEV
from .distributed_integer_graph_dev import _INF
from .multigrid_dev import _host


class DistributedBiconnectedDEV(DistributedSparseFrontierDEV):
    """Spanning-forest fundamental-cycle blocks; no per-edge deletion candidate.

    The input graph and the auxiliary tree-edge graph stay partition local.
    GPU uses device integer operations, MPI uses typed host-staged routing.
    Depth rounds and auxiliary hooking can be diameter dependent. No optimal
    PRAM or near-linear worst-case wall-time claim is made.
    """
    def forest_cut_metrics(self, *, max_rounds=1_000_000):
        """All simple-graph bridges and articulation vertices, or unresolved.

        One BFS forest, subtree preorder intervals and min/max non-tree edge
        endpoints; connect tree edges on each fundamental cycle. The result
        format is compatible with the independent verify_cut_metrics method.
        """
        xp,np,comm=self.xp,self.np,self.comm
        cap=self._controls('forest_cut_metrics',max_rounds,10*self.n*(self.n.bit_length()+3)+10)
        n=self.local_n;ptr=self.simple_ptr;cols=self.simple_cols
        # Includes resident candidate tree, child CSR, traversal schedules,
        # low/high values, auxiliary arcs, output and transient device arrays.
        fixed=768*(n+len(cols)+1)+4096
        def init():
            self._admit_connectivity(fixed)
            return (np.ascontiguousarray(_host(self.forward_ptr,xp,np)).copy(),
                    np.ascontiguousarray(_host(self.forward_cols,xp,np)).copy(),
                    xp.full(n,_INF,dtype=xp.uint64))
        hfp,hfc,depth=_collective(comm,init)
        used=0
        def incomplete():
            return _collective(comm,lambda:DistributedCutResultDEV(self.start,self.stop,hfp,hfc,np.full(len(hfc),-1,dtype=np.int8),np.full(n,-1,dtype=np.int8),used,False))
        def emit(a,b,c=None):
            # All fields fit signed int64; cast each before stacking.
            fields=[a.astype(xp.int64),b.astype(xp.int64)]
            if c is not None:fields.append(c.astype(xp.int64))
            order=xp.argsort(fields[0]);return np.ascontiguousarray(_host(xp.stack(tuple(x[order] for x in fields),axis=1),xp,np),dtype=np.int64)
        def route(a,b,c=None):
            msg=_collective(comm,lambda:emit(a,b,c))
            recv=self._exchange_records(msg,fixed=fixed) if c is None else self._exchange_triples(msg,fixed=fixed)
            def unpack():
                x=xp.asarray(recv,dtype=xp.int64)
                if bool(xp.any((x[:,0]<self.start)|(x[:,0]>=self.stop)).item()):raise ArithmeticError('cut owner mismatch')
                return x
            return _collective(comm,unpack)
        def expand(f,p,c):
            lengths=p[f+1]-p[f];count=int(xp.sum(lengths,dtype=xp.int64).item())
            self._admit_connectivity(fixed+128*(count+1))
            before=xp.cumsum(lengths,dtype=xp.int64)-lengths
            off=xp.arange(count,dtype=xp.int64)+xp.repeat(p[f]-before,lengths)
            return xp.repeat(f,lengths),c[off],off
        def local_min(out,idx,val):
            self._scatter(out,idx.astype(xp.int32),val.astype(xp.uint64))
        # Encode upper bounds as N-hi, so both subtree reductions use
        # the same exact scatter-min kernel without copying full arrays.
        # Root labels: original arcs define exactly the weak connectivity of
        # the simple projection. Count inherited hooks and pointer jumps.
        if not self._any(len(cols)>0):
            return _collective(comm,lambda:DistributedCutResultDEV(self.start,self.stop,hfp,hfc,np.zeros(len(hfc),dtype=np.int8),np.zeros(n,dtype=np.int8),0,True))
        # Include outer live scratch when calling inherited contraction. Its
        # fixed cap is additional, so temporarily lower cap collectively.
        old_cap=self.frontier_cap
        def root_indices():
            self._admit_connectivity(fixed+256*(n+self.g.m+1))
            return xp.arange(self.g.m,dtype=xp.int32)
        idx=_collective(comm,root_indices)
        self.frontier_cap=old_cap-fixed
        try:root,k,ok=self._hook_contract(idx,cap)
        finally:self.frontier_cap=old_cap
        used+=k;del idx
        if not ok:return incomplete()
        def start():
            roots=root==self.ids;depth[roots]=0
            parent=xp.where(roots,self.ids,xp.uint64(_INF))
            return parent,xp.nonzero(roots)[0]
        parent,f=_collective(comm,start);level=0
        # Multi-source BFS forest, selecting min-ID predecessor at next level.
        while self._any(len(f)>0):
            if used>=cap:return incomplete()
            def proposals():
                a,b,_=expand(f,ptr,cols);return b,self.ids[a]
            a,b=_collective(comm,proposals);r=route(a,b);del a,b
            def discover():
                v=r[:,0]-self.start;valid=depth[v]==_INF;v=v[valid];p=r[:,1][valid]
                local_min(parent,v,p);new=xp.unique(v);depth[new]=level+1;return new
            f=_collective(comm,discover);del r;level+=1;used+=1
        if self._any(_collective(comm,lambda:bool(xp.any(depth==_INF).item()))):raise ArithmeticError('incomplete BFS forest')
        height=level-1
        # Cache depth-order permutation and source-owned child CSR. No scan of
        # all vertices or edges at each tree level; local depth lookup is binary.
        def schedule():
            order=xp.argsort(depth);hd=np.ascontiguousarray(_host(depth[order],xp,np))
            nonroot=xp.nonzero(parent!=self.ids)[0]
            return order,hd,nonroot,parent[nonroot],self.ids[nonroot]
        order,hd,nonroot,a,b=_collective(comm,schedule);r=route(a,b);del a,b
        def children():
            h=np.ascontiguousarray(_host(r,xp,np));h=h[np.lexsort((h[:,1],h[:,0]))]
            cp,cc=self._csr(h,np);return xp.asarray(cp),xp.asarray(cc)
        cp,cc=_collective(comm,children);del r
        def at(d):
            a=int(np.searchsorted(hd,d,'left'));b=int(np.searchsorted(hd,d,'right'))
            return order[a:b]
        size=_collective(comm,lambda:xp.ones(n,dtype=xp.uint64))
        for d in range(height,0,-1):
            if used>=cap:return incomplete()
            a,b=_collective(comm,lambda:(parent[at(d)],size[at(d)]));r=route(a,b);del a,b
            # Children disjoint; sum of subtree sizes <= N, no overflow.
            def sum_sizes():
                if not len(r):return
                keys=r[:,0]-self.start;perm=xp.argsort(keys);keys=keys[perm]
                totals=xp.cumsum(r[perm,1].astype(xp.uint64),dtype=xp.uint64)
                end=xp.ones(len(keys),dtype=xp.bool_);end[:-1]=keys[:-1]!=keys[1:]
                v=keys[end];t=totals[end]
                size[v]+=t-xp.concatenate((xp.zeros(1,dtype=xp.uint64),t[:-1]))
            _collective(comm,sum_sizes)
            del r;used+=1
        childsize=self._lookup_owned(cc,size,fixed=fixed)
        pre=_collective(comm,lambda:xp.zeros(n,dtype=xp.uint64))
        # Preorder starts at zero independently in each component; children
        # ordered by vertex ID. At each level all child subtrees are disjoint,
        # hence cumulative sum over this level fits <= N (not N^2).
        for d in range(height):
            if used>=cap:return incomplete()
            def prefixes():
                a,b,off=expand(at(d),cp,cc);weights=childsize[off]
                counts=cp[at(d)+1]-cp[at(d)];starts=xp.cumsum(counts,dtype=xp.int64)-counts
                prefix=xp.cumsum(weights,dtype=xp.uint64)-weights
                if not len(off):return b,xp.empty(0,dtype=xp.uint64)
                bases=xp.repeat(prefix[xp.minimum(starts,len(off)-1)],counts)
                return b,pre[a]+xp.uint64(1)+prefix-bases
            a,b=_collective(comm,prefixes);r=route(a,b);del a,b
            _collective(comm,lambda:pre.__setitem__(r[:,0]-self.start,r[:,1].astype(xp.uint64)))
            del r;used+=1
        del childsize,cp,cc
        # Each simple arc is classified once. Exclude both directions of
        # tree edges; only genuine non-tree edges determine low/high values.
        nbrparent=self._lookup_owned(cols,parent,fixed=fixed)
        nbrpre=self._lookup_owned(cols,pre,fixed=fixed)
        nbrsize=self._lookup_owned(cols,size,fixed=fixed)
        def bounds():
            row=xp.repeat(xp.arange(n,dtype=xp.int64),xp.diff(ptr))
            mask=(cols!=parent[row])&(nbrparent!=self.ids[row])
            row=row[mask];dst=cols[mask];p=nbrpre[mask];s=nbrsize[mask]
            lo=pre.copy();hi=xp.uint64(self.n)-pre;local_min(lo,row,p);local_min(hi,row,xp.uint64(self.n)-p)
            # Cross-branch non-tree edge: connect tree edges at its endpoints.
            # Ancestor/descendant edges need only the vertical links below.
            keep=(self.ids[row]<dst)&(~((pre[row]<=p)&(p<pre[row]+size[row])))&(~((p<=pre[row])&(pre[row]<p+s)))
            return lo,hi,self.ids[row[keep]].astype(xp.int64),dst[keep].astype(xp.int64)
        lo,hi,ea,eb=_collective(comm,bounds);del nbrparent,nbrpre,nbrsize
        for d in range(height,0,-1):
            if used>=cap:return incomplete()
            a,b,c=_collective(comm,lambda:(parent[at(d)],lo[at(d)],hi[at(d)]));r=route(a,b,c);del a,b,c
            def reduce_bounds():
                local_min(lo,r[:,0]-self.start,r[:,1]);local_min(hi,r[:,0]-self.start,r[:,2])
            _collective(comm,reduce_bounds);del r;used+=1
        pp=self._lookup_owned(parent,pre,fixed=fixed)
        ps=self._lookup_owned(parent,size,fixed=fixed)
        gp=self._lookup_owned(parent,parent,fixed=fixed)
        def vertical():
            # Edge x-parent(x) is a bridge iff no non-tree edge crosses the
            # subtree of x. Link to parent's tree edge iff a non-tree edge
            # crosses the parent's subtree from within x's subtree.
            upper=xp.uint64(self.n)-hi
            bridge=(parent!=self.ids)&(lo>=pre)&(upper<pre+size)
            keep=(parent!=self.ids)&(gp!=parent)&((lo<pp)|(upper>=pp+ps))
            a=xp.concatenate((ea,self.ids[keep].astype(xp.int64)))
            b=xp.concatenate((eb,parent[keep].astype(xp.int64)))
            return bridge.astype(xp.uint64),a,b
        bridge,ea,eb=_collective(comm,vertical);del pp,ps,gp,lo,hi,pre,size,root,depth
        # Auxiliary connectivity on tree-edge IDs. Each link belongs to a
        # fundamental cycle. Monotone hooks and pointer compression reuse the
        # inherited typed owner lookup; no replicated auxiliary graph.
        label=_collective(comm,lambda:self.ids.copy())
        while True:
            other=self._lookup_owned(eb,label,fixed=fixed)
            def hooks():
                a=label[ea-self.start];b=other;keep=a!=b;a=a[keep];b=b[keep]
                return xp.maximum(a,b),xp.minimum(a,b)
            a,b=_collective(comm,hooks);del other
            if not self._any(len(a)>0):break
            if used>=cap:return incomplete()
            r=route(a,b);del a,b
            def hook():
                v=r[:,0]-self.start
                if bool(xp.any(label[v]!=self.ids[v]).item()):raise ArithmeticError('auxiliary nonroot hook')
                local_min(label,v,r[:,1])
            _collective(comm,hook);del r;used+=1
            for _ in range(self.n.bit_length()+1):
                if used>=cap:return incomplete()
                new=self._lookup_owned(label,label,fixed=fixed);used+=1
                changed=_collective(comm,lambda:bool(xp.any(new!=label).item()));label=new
                if not self._any(changed):break
            else:raise ArithmeticError('auxiliary compression invariant')
        del ea,eb
        # A vertex is a cut vertex iff its incident tree edges belong to at
        # least two distinct blocks. All incident non-tree edges lie in one
        # of these blocks. Roots have no own incoming tree edge.
        a,b=_collective(comm,lambda:(parent[nonroot],label[nonroot]));r=route(a,b);del a,b
        def articulation():
            lo=xp.where(parent!=self.ids,label,xp.uint64(_INF));hi=xp.where(parent!=self.ids,xp.uint64(self.n)-label,xp.uint64(self.n))
            local_min(lo,r[:,0]-self.start,r[:,1]);local_min(hi,r[:,0]-self.start,xp.uint64(self.n)-r[:,1].astype(xp.uint64));return (lo!=_INF)&(lo!=xp.uint64(self.n)-hi)
        art=_collective(comm,articulation);del r
        # Output bridge bits on inherited ID-forward CSR. Non-tree edges
        # cannot be bridges, and tree edges are selected by parent relation.
        otherp=self._lookup_owned(self.forward_cols,parent,fixed=fixed)
        otherb=self._lookup_owned(self.forward_cols,bridge,fixed=fixed)
        def finish():
            row=xp.repeat(xp.arange(n,dtype=xp.int64),xp.diff(self.forward_ptr))
            b=xp.where(parent[row]==self.forward_cols,bridge[row],xp.where(otherp==self.ids[row],otherb,xp.uint64(0)))
            return DistributedCutResultDEV(self.start,self.stop,hfp,hfc,_host(b.astype(xp.int8),xp,np),_host(art.astype(xp.int8),xp,np),used,True)
        return _collective(comm,finish)
