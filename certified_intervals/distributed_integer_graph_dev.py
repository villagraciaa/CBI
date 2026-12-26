"""Exact partition-local signed shortest paths and weak components (DEV57).

All operations collective on a dedicated communicator. No replicated graph or
full state gather. Host-staged typed uint64 halo; device-resident integer
scatter-min on CUDA. Runtime certification is deliberately pending.
"""
from __future__ import annotations
from dataclasses import dataclass
from operator import index
from .distributed_graph_dev import DistributedGraphDEV
from .advanced_quantum_dev import _collective, _same
from .multigrid_dev import _host

_BIAS=1<<62
_INF=(1<<64)-1
_UNREACHABLE=(1<<63)-1
_CAP=256*1024**2

_SCATTER=r'''
extern "C" __global__ void scatter_min_u64(
 const int* indices, const unsigned long long* values,
 unsigned long long* out, const int m) {
 const unsigned long long first=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
 const unsigned long long stride=(unsigned long long)gridDim.x*blockDim.x;
 for(unsigned long long k=first;k<(unsigned long long)m;k+=stride)
   atomicMin(out+indices[k],values[k]);
}
'''

@dataclass(frozen=True, slots=True)
class DistributedIntegerGraphResultDEV:
    local_values: object
    local_hops: object
    start: int
    stop: int
    iterations: int
    converged: bool
    status: str
    verification_certified: bool=False

class DistributedIntegerGraphDEV:
    """Incoming CSR signed integer graph, with exact bounded arithmetic.

    Source weights are signed; the internal Stage71RC graph is constructed with
    magnitudes solely to reuse ownership/halo setup. Its FP64 operators are not
    used by these algorithms. No implicit fallback. Signed path magnitudes are
    bounded by n*max(abs(w)) < 2**62; inherited sum(abs(w)) <= 2**53.
    Result unreachable distance = INT64_MAX and unreachable hops = n.
    """
    unreachable_distance=_UNREACHABLE
    verification_certified=False
    def __init__(self,n,indptr,indices,weights,*,comm=None,backend='cpu',gpu_device=None,max_workspace_bytes=_CAP):
        def prep():
            N=index(n);cap=index(max_workspace_bytes);p=1 if comm is None else comm.Get_size();r=0 if comm is None else comm.Get_rank()
            if not p<=N<=2**53 or cap<=0:raise ValueError('nonempty shards and positive cap required')
            q,rem=divmod(N,p);v=q+int(r<rem);m=len(indices)
            if len(weights)!=m or len(indptr)!=v+1:raise ValueError('local CSR shape')
            if max(v,m)>=2**31-1:raise ValueError('local int32 CSR limit')
            # Extra admission for signed host input, integer buffers and temporaries.
            extra=256*(v+1)+256*m+4096
            if extra+1024*(v+1)+512*m+256*p+8192>cap:raise MemoryError('integer graph preflight cap')
            ws=tuple(map(index,weights));a=max(map(abs,ws),default=0)
            if a*N>=_BIAS:raise ValueError('signed path magnitude bound')
            return N,cap,extra,ws
        N,cap,extra,ws=_collective(comm,prep);_same(comm,('integer_graph',N,cap,backend))
        # Parent cap must be common across ranks; reserve the largest extra.
        reserve=max([extra] if comm is None else comm.allgather(extra))
        mags=_collective(comm,lambda:tuple(map(abs,ws)))
        self.g=DistributedGraphDEV(N,indptr,indices,mags,comm=comm,backend=backend,gpu_device=gpu_device,max_workspace_bytes=cap-reserve)
        g=self.g;self.comm=comm;self.n=N;self.start=g.start;self.stop=g.stop;self.local_n=g.local_n;self.np=g.np;self.xp=g.xp
        np,xp=self.np,self.xp
        def setup():
            # Parent budget covers ownership and halo buffers; reserve further
            # per-request space for typed integer exchange and gather/scatter.
            self.workspace_estimate=g.workspace_estimate+extra+64*(sum(g.send)+sum(g.recv))
            if self.workspace_estimate>cap:raise MemoryError('integer halo admission cap')
            g._device();self.hw=np.asarray(ws,dtype=np.int64)
            self.w=xp.asarray(self.hw);self.cols=xp.asarray(g.host_cols,dtype=xp.int32)
            self.rows=xp.repeat(xp.arange(g.local_n,dtype=xp.int32),xp.asarray(np.diff(g.host_ptr),dtype=xp.int32))
            self.ids=xp.arange(g.start,g.stop,dtype=xp.uint64)
            self.sendbuf=np.empty(sum(g.send),dtype=np.uint64);self.recvbuf=np.empty(sum(g.recv),dtype=np.uint64)
            self.kernel=None if xp is np else xp.RawKernel(_SCATTER,'scatter_min_u64',options=('--std=c++11',))
        _collective(comm,setup)

    def _halo(self,x,host=False):
        g=self.g;np=self.np;xp=np if host else self.xp
        def pack():
            if not host:g._device()
            if self.comm is not None:
                self.sendbuf[:]=x[g.requests] if host else _host(x[g.request_idx],xp,np)
        _collective(self.comm,pack)
        if self.comm is not None:
            self.comm.Alltoallv([self.sendbuf,g.send,g.sd,g.mpi.UINT64_T],[self.recvbuf,g.recv,g.rd,g.mpi.UINT64_T])
        return _collective(self.comm,lambda:xp.concatenate((x,xp.asarray(self.recvbuf))))

    def _scatter(self,out,idx,values):
        if not len(idx):return
        if self.xp is self.np:self.np.minimum.at(out,idx,values)
        else:self.kernel((min(65535,(len(idx)+255)//256),),(256,),(idx,values,out,self.np.int32(len(idx))))

    def _reverse(self,ext,host=False):
        """Reduce ghost partial minima back to owners; each request gets one word."""
        g=self.g;np=self.np;xp=np if host else self.xp
        def pack():
            if self.comm is not None:self.recvbuf[:]=ext[self.local_n:] if host else _host(ext[self.local_n:],xp,np)
        _collective(self.comm,pack)
        if self.comm is not None:
            self.comm.Alltoallv([self.recvbuf,g.recv,g.rd,g.mpi.UINT64_T],[self.sendbuf,g.send,g.sd,g.mpi.UINT64_T])
        def finish():
            local=ext[:self.local_n].copy()
            if self.comm is not None:
                if host:np.minimum.at(local,g.requests,self.sendbuf)
                else:self._scatter(local,g.request_idx.astype(xp.int32),xp.asarray(self.sendbuf))
            return local
        return _collective(self.comm,finish)

    def _weak_min(self,x):
        ext=self._halo(x);xp=self.xp
        def scatter():
            inc=x.copy();self._scatter(inc,self.rows,ext[self.cols])
            rev=xp.full(len(ext),_INF,dtype=xp.uint64);self._scatter(rev,self.cols,x[self.rows]);return inc,rev
        inc,rev=_collective(self.comm,scatter);out=self._reverse(rev)
        return _collective(self.comm,lambda:xp.minimum(inc,out))

    def _any(self,x):
        return bool(self.g._sum(int(x)))

    def _result(self,x,h,k,status,*,signed=False):
        def finish():
            a=_host(x,self.xp,self.np);b=_host(h,self.xp,self.np)
            if signed:
                a=self.np.where(a==_INF,self.np.uint64(_BIAS),a).astype(self.np.int64)-_BIAS
                a[self.np.asarray(b)==_INF]=_UNREACHABLE
            b=self.np.where(b==_INF,self.np.uint64(self.n),b).astype(self.np.int64)
            return DistributedIntegerGraphResultDEV(a,b,self.start,self.stop,k,status=='CONVERGED','DEV_'+status+'_PENDING')
        return _collective(self.comm,finish)

    def shortest_paths(self,source,*,max_steps=None):
        """Signed synchronous Bellman--Ford, lexicographic (distance,hops).
        Nth strict distance decrease detects reachable negative cycle. No
        finite-distance optimality claim on LIMIT or NEGATIVE_CYCLE.
        """
        xp=self.xp;g=self.g
        def controls():
            s=index(source);k=self.n if max_steps is None else index(max_steps)
            if not 0<=s<self.n or k<0:raise ValueError('shortest path controls')
            return s,min(k,self.n)
        s,cap=_collective(self.comm,controls);_same(self.comm,('integer_sssp',s,cap))
        def init():
            g._device();d=xp.full(self.local_n,_INF,dtype=xp.uint64);h=d.copy()
            if self.start<=s<self.stop:d[s-self.start]=_BIAS;h[s-self.start]=0
            return d,h
        d,h=_collective(self.comm,init)
        for k in range(1,cap+1):
            de=self._halo(d);he=self._halo(h)
            def relax():
                base=de[self.cols];reachable=base!=_INF
                # Never cast INF to signed; admitted bias plus signed edge
                # fits int64 through n rounds, including negative cycles.
                cand=(xp.where(reachable,base,xp.uint64(_BIAS)).astype(xp.int64)+self.w).astype(xp.uint64)
                cand=xp.where(reachable,cand,xp.uint64(_INF));nd=d.copy();self._scatter(nd,self.rows,cand)
                nh=xp.where(nd==d,h,xp.uint64(_INF));ch=he[self.cols]
                valid=reachable&(cand==nd[self.rows]);ch=xp.where(valid,ch,xp.uint64(0))+xp.uint64(1)
                self._scatter(nh,self.rows,xp.where(valid,ch,xp.uint64(_INF)))
                return nd,nh,bool(xp.any(nd<d).item()),bool(xp.any((nd!=d)|(nh!=h)).item())
            nd,nh,dc,change=_collective(self.comm,relax)
            if k==self.n and self._any(dc):return self._result(nd,nh,k,'NEGATIVE_CYCLE',signed=True)
            # All ranks enter the same collective; dc only reduced on nth round.
            d,h=nd,nh
            if not self._any(change):return self._result(d,h,k,'CONVERGED',signed=True)
            if k==self.n:return self._result(d,h,k,'LIMIT',signed=True)
        return self._result(d,h,cap,'LIMIT',signed=True)

    def verify_shortest_paths(self,source,distances,hops):
        """Independent exact CPU arc inequalities and decreasing-hop witnesses."""
        np=self.np;g=self.g
        def prep():
            s=index(source)
            if not 0<=s<self.n or len(distances)!=self.local_n or len(hops)!=self.local_n:raise ValueError('witness shape/source')
            d=tuple(map(index,distances));h=tuple(map(index,hops))
            if any((a==_UNREACHABLE and b!=self.n) or (a!=_UNREACHABLE and (not -_BIAS<a<_BIAS or not 0<=b<self.n)) for a,b in zip(d,h)):raise ValueError('witness range')
            return s,np.asarray([_INF if a==_UNREACHABLE else a+_BIAS for a in d],dtype=np.uint64),np.asarray(h,dtype=np.uint64)
        s,d,h=_collective(self.comm,prep);_same(self.comm,('verify_integer_sssp',s))
        de=self._halo(d,True);he=self._halo(h,True)
        def check():
            for i in range(self.local_n):
                v=self.start+i;di=int(d[i]);hi=int(h[i]);prev=False
                if v==s and (di!=_BIAS or hi!=0):return False
                if v!=s and hi==0:return False
                for k in range(int(g.host_ptr[i]),int(g.host_ptr[i+1])):
                    j=int(g.host_cols[k]);dj=int(de[j]);hj=int(he[j])
                    if dj==_INF:continue
                    z=dj+int(self.hw[k])
                    if di==_INF or di>z:return False
                    if di==z and hi==hj+1:prev=True
                if di!=_INF and v!=s and not prev:return False
            return True
        return g._sum(int(_collective(self.comm,check)))==g.size

    def verify_negative_cycle(self,source,*,max_steps=None):
        """Independent exact CPU synchronous replay. True only if an nth-round
        strict distance decrease proves a reachable negative cycle. False on
        a smaller cap or early fixed point; no explicit cycle path returned.
        """
        np=self.np;g=self.g
        def controls():
            s=index(source);k=self.n if max_steps is None else index(max_steps)
            if not 0<=s<self.n or k<0:raise ValueError('negative-cycle replay controls')
            return s,min(k,self.n)
        s,cap=_collective(self.comm,controls);_same(self.comm,('verify_negative_cycle',s,cap))
        def init():
            d=np.full(self.local_n,_INF,dtype=np.uint64)
            if self.start<=s<self.stop:d[s-self.start]=_BIAS
            return d
        d=_collective(self.comm,init)
        for k in range(1,cap+1):
            ext=self._halo(d,True)
            def replay():
                nd=d.copy()
                for i in range(self.local_n):
                    best=int(d[i])
                    for j in range(int(g.host_ptr[i]),int(g.host_ptr[i+1])):
                        x=int(ext[g.host_cols[j]])
                        if x!=_INF:best=min(best,x+int(self.hw[j]))
                    nd[i]=best
                return nd,bool(np.any(nd<d))
            d,changed=_collective(self.comm,replay)
            if not self._any(changed):return False
            if k==self.n:return True
        return False

    def weak_components(self,*,max_steps=None):
        """Exact min-label propagation across both arc directions, then rooted
        hop propagation. Two independent convergence phases, each cap <=n.
        Includes zero-weight edges, self-loops and isolated vertices.
        """
        xp=self.xp;g=self.g
        def controls():
            k=self.n if max_steps is None else index(max_steps)
            if k<0:raise ValueError('component step limit')
            return min(k,self.n)
        cap=_collective(self.comm,controls);_same(self.comm,('weak_components',cap))
        def init():g._device();return self.ids.copy(),xp.full(self.local_n,_INF,dtype=xp.uint64)
        labels,h=_collective(self.comm,init);k=0
        for k in range(1,cap+1):
            nxt=self._weak_min(labels);changed=_collective(self.comm,lambda:bool(xp.any(nxt!=labels).item()));labels=nxt
            if not self._any(changed):break
        else:return self._result(labels,h,k,'LIMIT')
        h=_collective(self.comm,lambda:xp.where(labels==self.ids,xp.uint64(0),xp.uint64(self.n)))
        j=0
        for j in range(1,cap+1):
            q=self._weak_min(h);nxt=_collective(self.comm,lambda:xp.minimum(h,q+xp.uint64(1)))
            changed=_collective(self.comm,lambda:bool(xp.any(nxt!=h).item()));h=nxt
            if not self._any(changed):return self._result(labels,h,k+j,'CONVERGED')
        return self._result(labels,h,k+j,'LIMIT')

    def verify_weak_components(self,labels,hops):
        """Independent exact CPU witness. Edges agree on labels, each nonroot
        reaches the unique minimum-ID root along strictly descending hops.
        Reverse halo transports only per-ghost witness minima.
        """
        np=self.np;g=self.g
        def prep():
            if len(labels)!=self.local_n or len(hops)!=self.local_n:raise ValueError('component witness shape')
            l=tuple(map(index,labels));h=tuple(map(index,hops))
            if any(not 0<=a<self.n or not 0<=b<self.n for a,b in zip(l,h)):raise ValueError('component witness range')
            return np.asarray(l,dtype=np.uint64),np.asarray(h,dtype=np.uint64)
        l,h=_collective(self.comm,prep);_same(self.comm,('verify_weak_components',))
        le=self._halo(l,True);he=self._halo(h,True)
        def check():
            ok=True;prev=np.ones(self.local_n,dtype=np.uint64);rev=np.ones(len(le),dtype=np.uint64)
            for i in range(self.local_n):
                v=self.start+i;li=int(l[i]);hi=int(h[i])
                if li>v or ((hi==0)!=(li==v)):ok=False
                for k in range(int(g.host_ptr[i]),int(g.host_ptr[i+1])):
                    j=int(g.host_cols[k]);lj=int(le[j]);hj=int(he[j])
                    if li!=lj:ok=False
                    if hi==hj+1:prev[i]=0
                    if hj==hi+1:rev[j]=0
            return ok,prev,rev
        ok,prev,rev=_collective(self.comm,check);out=self._reverse(rev,True)
        valid=_collective(self.comm,lambda:bool(ok and np.all((h==0)|(np.minimum(prev,out)==0))))
        return g._sum(int(valid))==g.size
