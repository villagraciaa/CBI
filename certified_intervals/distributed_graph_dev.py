"""Stage71RC: partition-local incoming CSR and host-staged MPI halo exchange.
Development only. All ranks must call the same operations on a dedicated comm.
"""
from __future__ import annotations
from dataclasses import dataclass
from bisect import bisect_right
from operator import index
from math import isfinite
from .multigrid_dev import _backend, _host
from .periodic_fft_dev import _parts
from .advanced_quantum_dev import _collective, _same

_CAP=256*1024**2

@dataclass(frozen=True, slots=True)
class DistributedGraphResultDEV:
    local_values: object
    start: int
    stop: int
    iterations: int
    converged: bool
    residual_l1: float | None = None
    status: str = 'DEV_DISTRIBUTED_GRAPH_PENDING'
    verification_certified: bool = False

class DistributedGraphDEV:
    """Incoming rows A[i,j] = weight of arc j -> i; sorted unique global columns.
    Balanced contiguous nonempty row shards. No full graph or vector gather.
    Zero weights are structural edges for BFS; other operators use weights.
    Inputs are sized host sequences of exact integers. Global total weight <=2**53.
    Non-reentrant object; sequential collective calls, stable communicator/device.
    """
    status='DEV_DISTRIBUTED_GRAPH_PENDING'
    verification_certified=False
    def __init__(self, n, indptr, indices, weights, *, comm=None, backend='cpu', gpu_device=None, max_workspace_bytes=_CAP):
        self.comm=comm; self.rank=0 if comm is None else comm.Get_rank(); self.size=1 if comm is None else comm.Get_size()
        def preflight():
            self.n=index(n); self.cap=index(max_workspace_bytes)
            if not self.size<=self.n<=2**53 or self.cap<=0: raise ValueError('nonempty shards and positive cap required')
            if 256*self.size+4096>self.cap: raise MemoryError('rank metadata cap')
            self.parts=_parts(self.n,self.size); self.start,self.stop=self.parts[self.rank]; self.local_n=self.stop-self.start
            self.m=len(indices)
            if len(indptr)!=self.local_n+1 or len(weights)!=self.m: raise ValueError('local CSR shape')
            if max(self.local_n,self.m)>=2**31-1: raise ValueError('local int32 CSR limit')
            self.workspace_estimate=1024*(self.local_n+1)+512*self.m+256*self.size+8192
            if self.workspace_estimate>self.cap: raise MemoryError('graph preflight cap')
            self.np,self.xp=_backend(backend,gpu_device)
            self.device=None if backend=='cpu' else self.xp.cuda.Device().id
            self.backend=backend
            return self.n,backend,self.cap
        _same(comm,_collective(comm,preflight))
        np,xp=self.np,self.xp
        def prepare():
            # Do not coerce floats or wrapped integers into admissible weights.
            ptr=tuple(map(index,indptr)); cols=tuple(map(index,indices)); ws=tuple(map(index,weights))
            if ptr[0]!=0 or ptr[-1]!=self.m or any(a>b for a,b in zip(ptr,ptr[1:])): raise ValueError('invalid CSR offsets')
            if any(not 0<=j<self.n for j in cols) or any(w<0 or w>2**53 for w in ws): raise ValueError('invalid column or weight')
            for a,b in zip(ptr,ptr[1:]):
                if any(cols[k]>=cols[k+1] for k in range(a,b-1)): raise ValueError('sorted unique columns required')
            ghosts=sorted(set(j for j in cols if not self.start<=j<self.stop))
            if self.local_n+len(ghosts)>=2**31-1: raise ValueError('local plus ghost int32 index limit')
            ends=[b for a,b in self.parts]; recv=[0]*self.size
            for j in ghosts: recv[bisect_right(ends,j)]+=1
            gm={j:self.local_n+k for k,j in enumerate(ghosts)}
            mapped=np.fromiter((j-self.start if self.start<=j<self.stop else gm[j] for j in cols),dtype=np.int32,count=self.m)
            return np.asarray(ptr,dtype=np.int32),mapped,np.asarray(ws,dtype=np.float64),np.asarray(ghosts,dtype=np.int64),recv,sum(ws)
        ptr,mapped,ws,ghosts,recv,total=_collective(comm,prepare)
        totals=[total] if comm is None else comm.allgather(total)
        if sum(totals)>2**53: raise ValueError('global weight sum exceeds exact FP64 integer range')
        send=recv if comm is None else comm.alltoall(recv)
        def buffers():
            if any(c<0 for c in send) or sum(send)>=2**31-1 or sum(recv)>=2**31-1: raise ValueError('MPI count limit')
            self.workspace_estimate+=128*(sum(send)+sum(recv))
            if self.workspace_estimate>self.cap: raise MemoryError('halo schedule admission cap')
            self.send=tuple(send); self.recv=tuple(recv)
            def offsets(counts):
                a=[]; k=0
                for c in counts:a.append(k);k+=c
                return tuple(a)
            self.sd=offsets(send);self.rd=offsets(recv)
            self.incoming_requests=np.empty(sum(send),dtype=np.int64)
            self.sendbuf=np.empty(sum(send),dtype=np.float64);self.recvbuf=np.empty(sum(recv),dtype=np.float64)
            self.ghost_n=len(ghosts)
        _collective(comm,buffers)
        if comm is not None:
            from mpi4py import MPI
            self.mpi=MPI
            comm.Alltoallv([ghosts,self.recv,self.rd,MPI.INT64_T],[self.incoming_requests,self.send,self.sd,MPI.INT64_T])
        def strength_setup():
            if np.any(self.incoming_requests<self.start) or np.any(self.incoming_requests>=self.stop): raise ValueError('invalid halo ownership')
            self.requests=self.incoming_requests-self.start
            self.host_ptr=ptr;self.host_cols=mapped
            strengths=np.zeros(self.local_n+self.ghost_n,dtype=np.float64)
            np.add.at(strengths,mapped,ws)
            return strengths
        strengths=_collective(comm,strength_setup)
        # Reverse halo: each destination shard sends sums of its incoming arcs
        # to the corresponding source owners. Exact FP64 integer accumulation.
        if comm is not None:
            comm.Alltoallv([strengths[self.local_n:],self.recv,self.rd,self.mpi.DOUBLE],[self.sendbuf,self.send,self.sd,self.mpi.DOUBLE])
        def operators():
            if comm is not None: np.add.at(strengths,self.requests,self.sendbuf)
            self._device()
            if backend=='cpu': from scipy.sparse import csr_matrix
            else: from cupyx.scipy.sparse import csr_matrix
            shape=(self.local_n,self.local_n+self.ghost_n)
            p=xp.asarray(ptr); j=xp.asarray(mapped); w=xp.asarray(ws)
            self.A=csr_matrix((w,j,p),shape=shape)
            self.structure=csr_matrix((xp.ones(self.m,dtype=xp.float64),j,p),shape=shape)
            self.in_strength=self.A@xp.ones(shape[1],dtype=xp.float64)
            self.out_strength=xp.asarray(strengths[:self.local_n].copy())
            self.request_idx=xp.asarray(self.requests)
            self.ext=xp.empty(shape[1],dtype=xp.float64)
            return float(xp.max(self.in_strength).item())
        dmax=_collective(comm,operators)
        self.dmax=max([dmax] if comm is None else comm.allgather(dmax))

    def _device(self):
        if self.device is not None:self.xp.cuda.Device(self.device).use()

    def _vector(self,x):
        self._device(); xp=self.xp
        if getattr(x,'shape',None) not in (None,(self.local_n,)): raise ValueError('local vector shape')
        if len(x)!=self.local_n: raise ValueError('local vector length')
        a=xp.asarray(x)
        if a.dtype.kind not in 'biuf' or a.shape!=(self.local_n,): raise ValueError('real local vector required')
        a=a.astype(xp.float64,copy=True)
        if not bool(xp.all(xp.isfinite(a)).item()): raise ValueError('nonfinite vector')
        return a

    def _pull(self,x,structural=False):
        xp=self.xp
        def pack():
            self.ext[:self.local_n]=x
            if self.comm is not None:self.sendbuf[:]=_host(x[self.request_idx],xp,self.np)
        _collective(self.comm,pack)
        if self.comm is not None:
            self.comm.Alltoallv([self.sendbuf,self.send,self.sd,self.mpi.DOUBLE],[self.recvbuf,self.recv,self.rd,self.mpi.DOUBLE])
        def compute():
            self.ext[self.local_n:]=xp.asarray(self.recvbuf)
            y=(self.structure if structural else self.A)@self.ext
            if not bool(xp.all(xp.isfinite(y)).item()): raise ArithmeticError('nonfinite sparse result')
            return y
        return _collective(self.comm,compute)

    def _sum(self,x):
        return x if self.comm is None else self.comm.allreduce(x,op=self.mpi.SUM)

    def _finish(self,x,k,converged,residual=None):
        return DistributedGraphResultDEV(_collective(self.comm,lambda: _host(x,self.xp,self.np)),self.start,self.stop,k,converged,residual)

    def matvec(self,x):
        """Local host output of weighted incoming adjacency application."""
        v=_collective(self.comm,lambda:self._vector(x))
        _same(self.comm,('matvec',))
        y=self._pull(v)
        return self._finish(y,1,True)

    def bfs(self,source,*,max_steps=None):
        """Exact structural level labels via FP64 counts of binary frontiers.
        Full sparse scan per level; no predecessor tree. LIMIT is incomplete."""
        xp=self.xp
        def controls():
            s=index(source); k=self.n if max_steps is None else index(max_steps)
            if not 0<=s<self.n or k<0:raise ValueError('BFS controls')
            return s,min(k,self.n)
        s,cap=_collective(self.comm,controls);_same(self.comm,('bfs',s,cap))
        def initial():
            self._device();d=xp.full(self.local_n,-1,dtype=xp.int64)
            if self.start<=s<self.stop:d[s-self.start]=0
            return d,(d==0).astype(xp.float64)
        d,f=_collective(self.comm,initial)
        for k in range(1,cap+1):
            y=self._pull(f,True)
            def advance():
                mask=(d<0)&(y>0);d[mask]=k
                return mask.astype(xp.float64),int(xp.count_nonzero(mask).item())
            f,count=_collective(self.comm,advance)
            if self._sum(count)==0:return self._finish(d,k,True)
        return self._finish(d,cap,False)

    def verify_bfs(self,source,distances):
        """Independent host witness check using original integer row structure.
        A true result is a mathematical label witness, not runtime certification.
        Input distances are exact integers, -1 for unreachable. No global gather.
        """
        np=self.np
        def prepare():
            s=index(source)
            if not 0<=s<self.n or len(distances)!=self.local_n:raise ValueError('BFS witness shape/source')
            ds=tuple(map(index,distances))
            if any(d < -1 or d>=self.n for d in ds):raise ValueError('invalid BFS witness label')
            return s,np.asarray(ds,dtype=np.int64)
        s,d=_collective(self.comm,prepare);_same(self.comm,('verify_bfs',s))
        def pack():self.sendbuf[:]=d[self.requests]
        _collective(self.comm,pack)
        if self.comm is not None:
            self.comm.Alltoallv([self.sendbuf,self.send,self.sd,self.mpi.DOUBLE],[self.recvbuf,self.recv,self.rd,self.mpi.DOUBLE])
        def check():
            ext=np.concatenate((d,self.recvbuf.astype(np.int64)))
            for i in range(self.local_n):
                v=self.start+i;di=int(d[i]);prev=False
                if (di==0)!=(v==s):return False
                for k in range(int(self.host_ptr[i]),int(self.host_ptr[i+1])):
                    dj=int(ext[self.host_cols[k]])
                    if dj>=0:
                        if di<0 or di>dj+1:return False
                        if di==dj+1:prev=True
                if di>0 and not prev:return False
            return True
        ok=_collective(self.comm,check)
        return bool(self._sum(int(ok))==self.size)

    def pagerank(self,*,alpha=.85,tol=1e-10,max_steps=1000):
        """Uniform teleportation; dangling mass redistributed globally. FP64 candidate."""
        xp=self.xp
        def controls():
            a=float(alpha);t=float(tol);k=index(max_steps)
            if not 0<=a<1 or not isfinite(t) or t<=0 or k<1:raise ValueError('PageRank controls')
            return a,t,k
        a,t,cap=_collective(self.comm,controls);_same(self.comm,('pagerank',a,t,cap))
        def init():
            self._device();return xp.full(self.local_n,1/self.n,dtype=xp.float64),self.out_strength==0,xp.where(self.out_strength>0,self.out_strength,1.)
        x,dang,den=_collective(self.comm,init)
        for k in range(1,cap+1):
            q,local=_collective(self.comm,lambda:(x/den,float(xp.sum(x[dang]).item())))
            mass=self._sum(local); y=self._pull(q)
            def update():
                z=a*y+(1-a+a*mass)/self.n
                err=float(xp.sum(xp.abs(z-x)).item())
                if not isfinite(err):raise ArithmeticError('nonfinite PageRank update')
                return z,err
            x,err=_collective(self.comm,update); err=self._sum(err)
            if err<=t:return self._finish(x,k,True,err)
        return self._finish(x,cap,False,err)

    def diffuse(self,x,*,step,steps,conductivity=1.):
        """Weighted row-Laplacian explicit Euler, directed or symmetric.
        Positivity of exact update under h*k*dmax<=1. No continuum proof."""
        from fractions import Fraction
        xp=self.xp
        def controls():
            h=float(step);c=float(conductivity);k=index(steps)
            if not isfinite(h) or not isfinite(c) or h<0 or c<0 or k<0:raise ValueError('diffusion controls')
            if Fraction(h)*Fraction(c)*int(self.dmax)>1:raise ValueError('diffusion CFL')
            if not isfinite(h*c):raise ValueError('nonfinite step coefficient')
            return h,c,k
        h,c,k=_collective(self.comm,controls);_same(self.comm,('diffuse',h,c,k))
        x=_collective(self.comm,lambda:self._vector(x))
        for _ in range(k):
            y=self._pull(x)
            def update():
                z=x+h*c*(y-self.in_strength*x)
                if not bool(xp.all(xp.isfinite(z)).item()):raise ArithmeticError('nonfinite diffusion update')
                return z
            x=_collective(self.comm,update)
        return self._finish(x,k,True)

    def kuramoto(self,theta,omega,*,step,steps,coupling=1.):
        """Unnormalized incoming weighted Kuramoto, classical RK4, local states."""
        xp=self.xp
        def controls():
            h=float(step);c=float(coupling);k=index(steps)
            if not isfinite(h) or h<=0 or not isfinite(c) or k<0:raise ValueError('Kuramoto controls')
            return h,c,k
        h,c,k=_collective(self.comm,controls);_same(self.comm,('kuramoto',h,c,k))
        x,w=_collective(self.comm,lambda:(self._vector(theta),self._vector(omega)))
        def rhs(z):
            s,b=_collective(self.comm,lambda:(xp.sin(z),xp.cos(z)))
            As=self._pull(s);Ab=self._pull(b)
            def evaluate():
                y=w+c*(b*As-s*Ab)
                if not bool(xp.all(xp.isfinite(y)).item()):raise ArithmeticError('nonfinite Kuramoto RHS')
                return y
            return _collective(self.comm,evaluate)
        for _ in range(k):
            a=rhs(x);b=rhs(_collective(self.comm,lambda:x+h/2*a));d=rhs(_collective(self.comm,lambda:x+h/2*b));e=rhs(_collective(self.comm,lambda:x+h*d))
            def update():
                z=x+h/6*(a+2*b+2*d+e)
                if not bool(xp.all(xp.isfinite(z)).item()):raise ArithmeticError('nonfinite Kuramoto step')
                return z
            x=_collective(self.comm,update)
        return self._finish(x,k,True)
