"""DEV61 partition-local push BFS and exact simple-projection triangles.
Sequential collective calls on dedicated communicator. Host-staged typed MPI;
GPU vectorized integer candidate work; independent host/MPI verification.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from operator import index
from .advanced_quantum_dev import _collective, _same
from .distributed_graph_optimization_dev import DistributedGraphOptimizationDEV
from .distributed_graph_dev import DistributedGraphResultDEV
from .multigrid_dev import _host


@dataclass(frozen=True, slots=True)
class DistributedTriangleResultDEV:
    triangles: int
    wedges: int
    transitivity: Fraction | None
    verification_certified: bool = False


class DistributedFrontierDEV(DistributedGraphOptimizationDEV):
    """Cached source-owned outgoing CSR; simple undirected triangle metrics.

    Incoming input remains immutable. Push BFS counts every directed arc,
    including zero-weight arcs. Triangle projection ignores weights and loops,
    and deduplicates reciprocal arcs. No complete graph/vector gather.
    Inherited integer/weight bounds and nonempty balanced shards apply.
    """
    def __init__(self,n,indptr,indices,weights,*,comm=None,backend='cpu',gpu_device=None,max_workspace_bytes=256*1024**2):
        def pre():
            N=index(n);cap=index(max_workspace_bytes);p=1 if comm is None else comm.Get_size();r=0 if comm is None else comm.Get_rank()
            if not p<=N<=2**53 or cap<=0:raise ValueError('frontier controls')
            q,m=divmod(N,p);v=q+int(r<m);e=len(indices)
            reserve=512*(v+1)+512*e+256*p+8192
            if reserve>=cap:raise MemoryError('frontier preflight')
            return N,cap,reserve
        N,cap,reserve=_collective(comm,pre);_same(comm,('frontier_init',N,cap,backend))
        reserve=max([reserve] if comm is None else comm.allgather(reserve))
        super().__init__(N,indptr,indices,weights,comm=comm,backend=backend,gpu_device=gpu_device,max_workspace_bytes=cap-reserve)
        self.frontier_cap=cap;self._base_workspace=self.workspace_estimate;np=self.np;xp=self.xp
        def prep():
            self.g._device();self.owner_ends=np.asarray(self.ends,dtype=np.int64)
            order=np.lexsort((self.host_dst,self.host_src))
            return np.column_stack((self.host_src[order],self.host_dst[order])).astype(np.int64)
        records=_collective(comm,prep)
        # First route source-owned outgoing arcs once; no per-level transpose.
        received=self._exchange_records(records,fixed=256*(self.local_n+1)+128*self.g.m+4096)
        del records
        def setup():
            o=len(received);v=self.local_n;m=self.g.m
            if o>=2**31-1 or m+o>=2**31-1:raise ValueError('outgoing/projection index limit')
            extra=256*(v+1)+128*(m+o)+256*self.g.size+8192
            if self._base_workspace+extra>cap:raise MemoryError('outgoing ownership skew exceeds cap')
            # Conservative admission includes host/device CSR, sorting,
            # construction temporaries and row prefix counts.
            if len(received) and (np.any(received[:,0]<self.start) or np.any(received[:,0]>=self.stop)):raise ValueError('outgoing owner mismatch')
            order=np.lexsort((received[:,1],received[:,0]));out=received[order]
            self.out_ptr,self.out_cols=self._csr(out,np)
            a=np.column_stack((self.host_dst,self.host_src)).astype(np.int64)
            pairs=np.concatenate((out,a));pairs=pairs[pairs[:,0]!=pairs[:,1]]
            order=np.lexsort((pairs[:,1],pairs[:,0]));pairs=pairs[order]
            keep=np.ones(len(pairs),dtype=np.bool_)
            if len(pairs)>1:keep[1:]=np.any(pairs[1:]!=pairs[:-1],axis=1)
            pairs=pairs[keep]
            self.simple_ptr,self.simple_cols=self._csr(pairs,np)
            self.forward_ptr,self.forward_cols=self._csr(pairs[pairs[:,0]<pairs[:,1]],np)
            self.out_ptr=xp.asarray(self.out_ptr);self.out_cols=xp.asarray(self.out_cols)
            self.simple_ptr=xp.asarray(self.simple_ptr);self.simple_cols=xp.asarray(self.simple_cols)
            self.forward_ptr=xp.asarray(self.forward_ptr);self.forward_cols=xp.asarray(self.forward_cols)
            self.workspace_estimate=self._base_workspace+extra;self.out_m=o
        _collective(comm,setup)
        # Keep parent object-routing budget consistent with enlarged resident state.
        self.message_cap=max(0,(cap-self.workspace_estimate)//1024)

    def _csr(self,pairs,np):
        # Pairs already sorted by global row then global column.
        if len(pairs): counts=np.bincount(pairs[:,0]-self.start,minlength=self.local_n)
        else: counts=np.zeros(self.local_n,dtype=np.int64)
        ptr=np.empty(self.local_n+1,dtype=np.int64);ptr[0]=0;np.cumsum(counts,out=ptr[1:])
        return ptr,pairs[:,1].copy()

    def _exchange_records(self,records,*,fixed):
        """Typed int64 Alltoallv of sorted records, first field is vertex owner key.
        Exchange record counts before allocating payload; no Python per-edge messages.
        'fixed' is additional caller scratch not covered by resident estimate.
        """
        np=self.np;g=self.g;comm=self.comm
        def plan():
            if records.ndim!=2 or records.dtype!=np.int64 or not records.flags.c_contiguous:raise ValueError('typed contiguous records required')
            width=records.shape[1]
            if width not in (1,2):raise ValueError('record width')
            if len(records) and (records[0,0]<0 or records[-1,0]>=self.n or np.any(records[1:,0]<records[:-1,0])):raise ValueError('unsorted or invalid owner keys')
            ends=np.searchsorted(records[:,0],self.owner_ends,side='left')
            counts=np.diff(np.concatenate((np.zeros(1,dtype=np.int64),ends)))
            return width,list(map(int,counts))
        width,counts=_collective(comm,plan)
        recv=counts if comm is None else comm.alltoall(counts)
        def admit():
            ns=sum(counts);nr=sum(recv)
            if max(ns,nr)*width>=2**31-1:raise ValueError('MPI record count/displacement limit')
            if self.workspace_estimate+fixed+64*width*(ns+nr)>self.frontier_cap:raise MemoryError('frontier message admission; reduce batch or repartition')
            def layout(c):
                a=[];k=0
                for t in c:a.append(k);k+=t*width
                return [t*width for t in c],a
            return np.empty((nr,width),dtype=np.int64),layout(counts),layout(recv)
        result,(sc,sd),(rc,rd)=_collective(comm,admit)
        if comm is None:result[:]=records
        else:comm.Alltoallv([records.ravel(),sc,sd,g.mpi.INT64_T],[result.ravel(),rc,rd,g.mpi.INT64_T])
        return result

    def frontier_bfs(self,source,*,max_steps=None):
        """Push BFS visits outgoing arcs of newly discovered local vertices only.
        Each destination is deduplicated locally before typed owner exchange.
        Uses original incoming-CSR verify_bfs for independent CPU/MPI proof.
        """
        xp=self.xp;np=self.np;comm=self.comm
        def ctrl():
            s=index(source);k=self.n if max_steps is None else index(max_steps)
            if not 0<=s<self.n or k<0:raise ValueError('BFS controls')
            self.g._device();return s,min(k,self.n)
        s,cap=_collective(comm,ctrl);_same(comm,('frontier_bfs',s,cap))
        def init():
            d=xp.full(self.local_n,-1,dtype=xp.int64)
            f=xp.empty(0,dtype=xp.int64)
            if self.start<=s<self.stop:d[s-self.start]=0;f=xp.asarray([s-self.start],dtype=xp.int64)
            return d,f
        d,f=_collective(comm,init);k=0
        def finish(ok):
            return _collective(comm,lambda:DistributedGraphResultDEV(_host(d,xp,np),self.start,self.stop,k,ok))
        while self._any(len(f)>0):
            if k>=cap:return finish(False)
            def expand():
                lengths=self.out_ptr[f+1]-self.out_ptr[f];count=int(xp.sum(lengths,dtype=xp.int64).item())
                if self.workspace_estimate+128*(self.local_n+count+1)>self.frontier_cap:raise MemoryError('frontier expansion cap')
                if not count:return np.empty((0,1),dtype=np.int64)
                prefix=xp.cumsum(lengths,dtype=xp.int64)-lengths
                offsets=xp.arange(count,dtype=xp.int64)+xp.repeat(self.out_ptr[f]-prefix,lengths)
                dst=xp.unique(self.out_cols[offsets])
                return np.ascontiguousarray(_host(dst,xp,np).reshape(-1,1))
            records=_collective(comm,expand)
            received=self._exchange_records(records,fixed=128*(self.local_n+1));del records
            def discover():
                v=xp.unique(xp.asarray(received[:,0]))-self.start
                if bool(xp.any((v<0)|(v>=self.local_n)).item()):raise ValueError('frontier owner mismatch')
                v=v[d[v]<0];d[v]=k+1
                return v
            f=_collective(comm,discover);del received;k+=1
        return finish(True)

    def verify_frontier_bfs(self,source,distances):
        return self.g.verify_bfs(source,distances)

    def _reference_projection(self):
        """Independent rebuild from original input arcs, no cached outgoing CSR."""
        np=self.np;comm=self.comm
        def prep():
            if self.workspace_estimate+128*(self.g.m+self.local_n+1)>self.frontier_cap:raise MemoryError('reference transpose preflight cap')
            a=np.column_stack((self.host_src,self.host_dst)).astype(np.int64)
            return np.ascontiguousarray(a[np.argsort(a[:,0],kind='stable')])
        a=_collective(comm,prep)
        b=self._exchange_records(a,fixed=128*(self.g.m+self.local_n+1));del a
        def build():
            m=self.g.m+len(b)
            if self.workspace_estimate+256*(m+self.local_n+1)>self.frontier_cap:raise MemoryError('reference projection cap')
            a=np.column_stack((self.host_dst,self.host_src)).astype(np.int64)
            c=np.concatenate((a,b));c=c[c[:,0]!=c[:,1]];c=np.unique(c,axis=0)
            return (*self._csr(c,np),*self._csr(c[c[:,0]<c[:,1]],np))
        return _collective(comm,build)

    def _triangles(self,*,batch_wedges,max_wedges,host):
        np=self.np;xp=np if host else self.xp;comm=self.comm
        def controls():
            b=index(batch_wedges);m=index(max_wedges)
            if not 1<=b<=2**20 or m<0:raise ValueError('triangle controls')
            self.g._device();return b,m
        b,limit=_collective(comm,controls);_same(comm,('triangle',host,b,limit))
        ptr,cols,fp,fc=self._reference_projection() if host else (self.simple_ptr,self.simple_cols,self.forward_ptr,self.forward_cols)
        # Reserve extra space for reference CSR and wedge prefix; all queries
        # generated in bounded batches, not a quadratic neighbor-pair table.
        fixed=128*(self.local_n+1)+(32*(len(cols)+len(fc)+self.local_n+1) if host else 0)+256*b
        def setup():
            if self.workspace_estimate+fixed>self.frontier_cap:raise MemoryError('triangle batch admission')
            degree=ptr[1:]-ptr[:-1];d=fp[1:]-fp[:-1]
            # local adjacency count <2^31, so each choose2 and local total
            # <2^61; global sums below use Python integers.
            wedges=int(xp.sum(degree*(degree-1)//2,dtype=xp.int64).item())
            counts=d*(d-1)//2;prefix=xp.empty(self.local_n+1,dtype=xp.int64);prefix[0]=0
            prefix[1:]=xp.cumsum(counts,dtype=xp.int64)
            return wedges,int(prefix[-1].item()),prefix,int(xp.max(d).item()).bit_length()
        wedges,nw,prefix,bits=_collective(comm,setup)
        if self.g._sum(nw)>limit:raise ValueError('global oriented wedge work limit exceeded')
        rounds=(nw+b-1)//b
        rounds=rounds if comm is None else comm.allreduce(rounds,op=self.g.mpi.MAX)
        # Independent CPU enumerator: ordinary nested pairs, not candidate
        # triangular-index unranking. No materialized all-wedge list.
        def ref_pairs():
            for i in range(self.local_n):
                for a in range(int(fp[i]),int(fp[i+1])):
                    for j in range(a+1,int(fp[i+1])):yield int(fc[a]),int(fc[j])
        it=iter(ref_pairs()) if host else None
        total=0
        for k in range(rounds):
            def generate():
                lo=k*b;hi=min(nw,lo+b)
                if lo>=hi:return np.empty((0,2),dtype=np.int64)
                if host:
                    from itertools import islice
                    a=np.asarray(list(islice(it,hi-lo)),dtype=np.int64).reshape(-1,2)
                    if len(a)!=hi-lo:raise ArithmeticError('reference wedge count mismatch')
                    return np.ascontiguousarray(a[np.argsort(a[:,0],kind='stable')])
                t=xp.arange(lo,hi,dtype=xp.int64);row=xp.searchsorted(prefix,t,side='right')-1
                t=t-prefix[row];d=fp[row+1]-fp[row]
                # Exact inversion of a*(2*d-a-1)/2 <= t, using integer
                # bisection. No floating sqrt rounding at large degree.
                left=xp.zeros_like(t);right=d-1
                for _ in range(bits):
                    mid=(left+right)//2;before=mid*(2*d-mid-1)//2
                    active=right-left>1;take=active&(before<=t)
                    left=xp.where(take,mid,left);right=xp.where(active&(~take),mid,right)
                a=left;j=a+1+t-a*(2*d-a-1)//2
                u=fc[fp[row]+a];v=fc[fp[row]+j];order=xp.argsort(u)
                return np.ascontiguousarray(_host(xp.stack((u[order],v[order]),axis=1),xp,np))
            queries=_collective(comm,generate);recv=self._exchange_records(queries,fixed=fixed);del queries
            def count_closed():
                if not len(recv):return 0
                if host:
                    from bisect import bisect_left
                    result=0
                    for u,v in recv:
                        row=int(u)-self.start
                        if not 0<=row<self.local_n:raise ValueError('triangle query owner mismatch')
                        a,z=int(ptr[row]),int(ptr[row+1]);j=bisect_left(cols,int(v),a,z)
                        result+=int(j<z and cols[j]==v)
                    return result
                q=xp.asarray(recv);row=q[:,0]-self.start;target=q[:,1]
                if bool(xp.any((row<0)|(row>=self.local_n)).item()):raise ValueError('triangle query owner mismatch')
                left=ptr[row].copy();end=ptr[row+1];right=end.copy()
                # Clamp only reads so empty rows and end sentinels are safe.
                # Avoid copying the adjacency; no
                # reads at all when the simple projection has no arcs.
                if not len(cols):return 0
                nbits=int(xp.max(right-left).item()).bit_length()
                for _ in range(nbits):
                    mid=(left+right)//2;active=left<right
                    val=cols[xp.minimum(mid,len(cols)-1)]
                    take=active&(val<target)
                    left=xp.where(take,mid+1,left);right=xp.where(active&(~take),mid,right)
                return int(xp.count_nonzero((left<end)&(cols[xp.minimum(left,len(cols)-1)]==target)).item())
            total+=_collective(comm,count_closed);del recv
        triangles=self.g._sum(total);wedges=self.g._sum(wedges)
        if 3*triangles>wedges:raise ArithmeticError('invalid triangle/wedge invariant')
        return DistributedTriangleResultDEV(triangles,wedges,Fraction(3*triangles,wedges) if wedges else None)

    def triangle_count(self,*,batch_wedges=8192,max_wedges=10_000_000):
        """Exact simple-undirected triangle count and global transitivity.
        Every triangle has exactly one wedge rooted at its smallest ID.
        Work is bounded by global max_wedges before enumeration starts.
        """
        return self._triangles(batch_wedges=batch_wedges,max_wedges=max_wedges,host=False)

    def verify_triangle_count(self,result,*,batch_wedges=8192,max_wedges=10_000_000):
        """Independent CPU/MPI rebuild and nested-wedge binary-search replay."""
        def prep():
            return index(result.triangles),index(result.wedges),None if result.transitivity is None else Fraction(result.transitivity)
        claim=_collective(self.comm,prep);_same(self.comm,('verify_triangle_claim',claim))
        r=self._triangles(batch_wedges=batch_wedges,max_wedges=max_wedges,host=True)
        return claim==(r.triangles,r.wedges,r.transitivity)
