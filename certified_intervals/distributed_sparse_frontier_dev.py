"""DEV63 outgoing weighted frontier and degree-oriented triangle algorithms.
Host-staged typed MPI, exact bounded integers, independent inherited proofs.
"""
from ._gpu_lexsort_dev import integer_lexsort
from operator import index
from .advanced_quantum_dev import _collective, _same
from .distributed_connectivity_dev import DistributedConnectivityDEV
from .distributed_frontier_dev import DistributedTriangleResultDEV
from .distributed_integer_graph_dev import _INF, _BIAS
from .multigrid_dev import _host
from fractions import Fraction


class DistributedSparseFrontierDEV(DistributedConnectivityDEV):
    """Partition-local nonnegative SSSP and simple projection triangles."""
    def _exchange_triples(self, records, *, fixed):
        np=self.np;comm=self.comm
        def plan():
            if records.dtype!=np.int64 or records.ndim!=2 or records.shape[1]!=3 or not records.flags.c_contiguous:raise ValueError('triple records')
            if len(records) and (records[0,0]<0 or records[-1,0]>=self.n or np.any(records[1:,0]<records[:-1,0])):raise ValueError('invalid owner keys')
            ends=np.searchsorted(records[:,0],self.owner_ends,side='left')
            return list(map(int,np.diff(np.r_[np.int64(0),ends])))
        sc=_collective(comm,plan);rc=sc if comm is None else comm.alltoall(sc)
        def admit():
            ns,nr=sum(sc),sum(rc)
            if 3*max(ns,nr)>=2**31-1:raise ValueError('MPI triple count limit')
            self._admit_connectivity(fixed+192*(ns+nr))
            def layout(c):
                counts=[3*k for k in c];offs=[];p=0
                for k in counts:offs.append(p);p+=k
                return counts,offs
            return np.empty((nr,3),dtype=np.int64),layout(sc),layout(rc)
        recv,(a,b),(c,d)=_collective(comm,admit)
        if comm is None:recv[:]=records
        else:comm.Alltoallv([records.ravel(),a,b,self.g.mpi.INT64_T],[recv.ravel(),c,d,self.g.mpi.INT64_T])
        return recv

    def frontier_delta_stepping(self, source, *, delta=1,max_relaxations=None):
        """Push light-edge closure and heavy-edge relaxation; no full edge scan per round.
        Outgoing weighted CSR built once per solve. Exact distance/hop pairs.
        Resource limit returns unresolved; original incoming-CSR proof independent.
        """
        xp,np,comm=self.xp,self.np,self.comm
        def controls():
            s=index(source);b=index(delta);cap=self.n*(self.n+1) if max_relaxations is None else index(max_relaxations)
            if not 0<=s<self.n or not 1<=b<_BIAS or cap<0 or np.any(self.hw<0):raise ValueError('nonnegative delta stepping controls')
            self.g._device();return s,b,cap
        s,b,cap=_collective(comm,controls);_same(comm,('frontier_delta',s,b,cap))
        fixed=256*(self.local_n+self.out_m+1)
        def pack():
            self._admit_connectivity(fixed+128*(self.g.m+1))
            order=np.lexsort((self.host_dst,self.host_src))
            return np.ascontiguousarray(np.column_stack((self.host_src[order].astype(np.int64),self.host_dst[order].astype(np.int64),self.hw[order])),dtype=np.int64)
        records=_collective(comm,pack);recv=self._exchange_triples(records,fixed=fixed);del records
        def setup():
            if len(recv)!=self.out_m:raise ArithmeticError('outgoing count mismatch')
            order=np.lexsort((recv[:,1],recv[:,0]));a=recv[order]
            if not np.array_equal(a[:,1],_host(self.out_cols,xp,np)):raise ArithmeticError('outgoing CSR mismatch')
            weights=xp.asarray(a[:,2],dtype=xp.uint64)
            # Split light and heavy once, so each relaxation touches only its class.
            ptrs=[];cols=[];ws=[]
            for mask in (weights<=b,weights>b):
                rows=xp.repeat(xp.arange(self.local_n,dtype=xp.int64),xp.diff(self.out_ptr))
                counts=xp.zeros(self.local_n,dtype=xp.int64);xp.add.at(counts,rows[mask],1)
                ptrs.append(xp.concatenate((xp.zeros(1,dtype=xp.int64),xp.cumsum(counts,dtype=xp.int64))))
                cols.append(self.out_cols[mask]);ws.append(weights[mask])
            d=xp.full(self.local_n,_INF,dtype=xp.uint64);h=d.copy();done=xp.zeros(self.local_n,dtype=xp.bool_)
            if self.start<=s<self.stop:d[s-self.start]=0;h[s-self.start]=0
            return ptrs,cols,ws,d,h,done
        ptrs,cols,ws,d,h,done=_collective(comm,setup);del recv
        used=0
        def finish(status):
            enc=_collective(comm,lambda:xp.where(d==_INF,xp.uint64(_INF),d+xp.uint64(_BIAS)))
            return self._result(enc,h,used,status,signed=True)
        def relax(active,kind):
            def expand():
                f=xp.nonzero(active)[0];ptr=ptrs[kind];lengths=ptr[f+1]-ptr[f];count=int(xp.sum(lengths,dtype=xp.int64).item())
                self._admit_connectivity(fixed+256*(count+1))
                if not count:return np.empty((0,3),dtype=np.int64)
                offsets=xp.arange(count,dtype=xp.int64)+xp.repeat(ptr[f]-(xp.cumsum(lengths)-lengths),lengths)
                src=xp.repeat(f,lengths);dst=cols[kind][offsets];dist=d[src]+ws[kind][offsets];hop=h[src]+xp.uint64(1)
                valid=(dist<_BIAS)&(hop<self.n);dst=dst[valid];dist=dist[valid];hop=hop[valid]
                order=integer_lexsort(xp,(hop,dist,dst));dst=dst[order];dist=dist[order];hop=hop[order]
                keep=xp.ones(len(dst),dtype=xp.bool_)
                if len(dst)>1:keep[1:]=dst[1:]!=dst[:-1]
                return np.ascontiguousarray(_host(xp.stack((dst[keep].astype(xp.int64),dist[keep].astype(xp.int64),hop[keep].astype(xp.int64)),axis=1),xp,np),dtype=np.int64)
            msg=_collective(comm,expand);r=self._exchange_triples(msg,fixed=fixed);del msg
            def update():
                a=xp.asarray(r);v=a[:,0]-self.start
                if bool(xp.any((v<0)|(v>=self.local_n)).item()):raise ValueError('relaxation owner mismatch')
                v=v.astype(xp.int32);dist=a[:,1].astype(xp.uint64);hop=a[:,2].astype(xp.uint64)
                nd=d.copy();self._scatter(nd,v,dist);nh=xp.where(nd==d,h,xp.uint64(_INF))
                self._scatter(nh,v,xp.where(dist==nd[v],hop,xp.uint64(_INF)))
                changed=(nd!=d)|(nh!=h)
                if bool(xp.any(changed&done).item()):raise ArithmeticError('settled bucket modified')
                return nd,nh,changed
            return _collective(comm,update)
        while True:
            bucket=self._bucket_min(d,done,b)
            if bucket==_INF:return finish('CONVERGED')
            active=_collective(comm,lambda:(~done)&(d!=_INF)&(d//xp.uint64(b)==bucket))
            seen=_collective(comm,lambda:xp.zeros(self.local_n,dtype=xp.bool_))
            while self._any(_collective(comm,lambda:bool(xp.any(active).item()))):
                if used>=cap:return finish('LIMIT')
                seen=_collective(comm,lambda:seen|active)
                d,h,changed=relax(active,0);used+=1
                active=_collective(comm,lambda:changed&(~done)&(d!=_INF)&(d//xp.uint64(b)==bucket))
            if used>=cap:return finish('LIMIT')
            d,h,_=relax(seen,1);used+=1
            done=_collective(comm,lambda:done|seen)

    def degree_triangle_count(self,*,batch_wedges=8192,max_wedges=10_000_000):
        """Orient by (degree,vertex ID); count bounded forward wedges exactly."""
        np=self.np;xp=self.xp;comm=self.comm
        def controls():
            b=index(batch_wedges);m=index(max_wedges)
            if not 1<=b<=2**20 or m<0:raise ValueError('triangle controls')
            self.g._device();return b,m
        b,limit=_collective(comm,controls);_same(comm,('degree_triangle',b,limit))
        ptr,cols=self.simple_ptr,self.simple_cols
        orient_fixed=192*(self.local_n+len(cols)+1)
        def orient_prep():
            self._admit_connectivity(orient_fixed)
            degree=xp.diff(ptr).astype(xp.uint64)
            return degree,xp.repeat(xp.arange(self.local_n,dtype=xp.int64),xp.diff(ptr))
        degree,rows=_collective(comm,orient_prep)
        other=self._lookup_owned(cols,degree,fixed=orient_fixed)
        def orient():
            keep=(degree[rows]<other)|((degree[rows]==other)&(self.start+rows<cols))
            counts=xp.zeros(self.local_n,dtype=xp.int64);xp.add.at(counts,rows[keep],1)
            return xp.concatenate((xp.zeros(1,dtype=xp.int64),xp.cumsum(counts,dtype=xp.int64))),cols[keep]
        fp,fc=_collective(comm,orient);del degree,rows,other
        # Reserve extra space for reference CSR and wedge prefix; all queries
        # generated in bounded batches, not a quadratic neighbor-pair table.
        fixed=orient_fixed+128*(self.local_n+1)+256*b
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
        total=0
        for k in range(rounds):
            def generate():
                lo=k*b;hi=min(nw,lo+b)
                if lo>=hi:return np.empty((0,2),dtype=np.int64)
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

