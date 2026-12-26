"""DEV59: symmetric arc-projection spectra and bipartite certificates.
All methods are collective on a dedicated communicator. Numerical candidates
are development-only; independent interval residuals do not identify indices.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt, isfinite
from operator import index
from .core import Interval
from .advanced_quantum_dev import _collective, _same
from .multigrid_dev import _host
from .distributed_integer_graph_dev import DistributedIntegerGraphDEV
from .hermitian_krylov_dev import solve_hermitian_krylov_dev

_CAP = 256*1024**2

@dataclass(frozen=True, slots=True)
class DistributedGraphEigenProofDEV:
    enclosure: Interval
    residual_radius: Fraction
    spectral_range: Interval
    normalized: bool
    status: str = 'DEV_GRAPH_SPECTRAL_PROOF_PENDING'
    verification_certified: bool = False
    eigenvalue_index_certified: bool = False

@dataclass(frozen=True, slots=True)
class DistributedBipartiteDEVResult:
    local_colors: object
    local_labels: object
    local_hops: object
    start: int
    stop: int
    bipartite: bool | None
    iterations: int
    status: str
    verification_certified: bool = False

@dataclass(frozen=True, slots=True)
class DistributedCoreDEVResult:
    local_core: object
    local_layers: object
    start: int
    stop: int
    iterations: int
    converged: bool
    status: str = 'DEV_GRAPH_CORE_PENDING'
    verification_certified: bool = False

class DistributedSpectralGraphDEV(DistributedIntegerGraphDEV):
    """Incoming CSR A[i,j]=arc j->i. Spectral graph is W=A+A.T, not A.
    Reciprocal arcs contribute twice relative to a single arc; loops contribute
    twice to degree and cancel in L. Nonnegative integer weights only. Zero
    arcs count structurally for bipartiteness, not in weighted spectra.
    Normalized L = D^(-1/2)(D-W)D^(-1/2), with zero inverse on isolates.
    All vector/blocks are rank-local real binary64 values. No global gather.
    """
    def __init__(self,n,indptr,indices,weights,*,comm=None,backend='cpu',gpu_device=None,max_workspace_bytes=_CAP):
        def prep():
            N=index(n); cap=index(max_workspace_bytes); p=1 if comm is None else comm.Get_size(); r=0 if comm is None else comm.Get_rank()
            if not p<=N<=2**53 or cap<=0: raise ValueError('graph controls')
            q,rem=divmod(N,p); v=q+int(r<rem); m=len(indices)
            extra=128*(v+1)+128*m+8192
            if extra>=cap or len(weights)!=m: raise ValueError('spectral graph admission')
            if any(index(w)<0 for w in weights): raise ValueError('spectra require nonnegative weights')
            return N,cap,extra
        N,cap,extra=_collective(comm,prep);_same(comm,('spectral_init',N,cap,backend))
        reserve=max([extra] if comm is None else comm.allgather(extra))
        super().__init__(N,indptr,indices,weights,comm=comm,backend=backend,gpu_device=gpu_device,max_workspace_bytes=cap-reserve)
        self.cap=cap;g=self.g;xp=self.xp
        def setup():
            self.workspace_estimate+=extra+64*(g.ghost_n+sum(g.send))
            if self.workspace_estimate>cap:raise MemoryError('spectral graph cap')
            g._device();self.transpose=g.A.transpose().tocsr()
            self.degree=g.in_strength+g.out_strength
            self.invroot=xp.where(self.degree>0,1/xp.sqrt(xp.where(self.degree>0,self.degree,1)),0)
        _collective(comm,setup)

    def _admit(self,k,*,krylov=False):
        g=self.g
        # Extra simultaneous block/communication storage. Excludes external
        # library/allocator/driver internals, as in the inherited admission.
        if k<1 or k*max(sum(g.send),sum(g.recv))>=2**31-1:raise MemoryError('MPI block count cap')
        extra=128*k*(self.local_n+g.ghost_n+sum(g.send)+1)+4096
        if krylov:extra+=512*self.local_n*k+256*k*k
        if self.workspace_estimate+extra>self.cap:raise MemoryError('spectral block cap')

    def _block(self,x,normalized):
        """Device-resident sparse block action, two typed halo exchanges."""
        g=self.g;np=self.np;xp=self.xp
        def prepare():
            g._device(); k=x.shape[1]; self._admit(k)
            y=self.invroot[:,None]*x if normalized else x
            ext=xp.empty((self.local_n+g.ghost_n,k),dtype=xp.float64);ext[:self.local_n]=y
            send=np.ascontiguousarray(_host(y[g.request_idx],xp,np));recv=np.empty((g.ghost_n,k),dtype=np.float64)
            sc=[c*k for c in g.send];sd=[c*k for c in g.sd];rc=[c*k for c in g.recv];rd=[c*k for c in g.rd]
            return y,ext,send,recv,sc,sd,rc,rd
        y,ext,send,recv,sc,sd,rc,rd=_collective(self.comm,prepare)
        if self.comm is not None:self.comm.Alltoallv([send.ravel(),sc,sd,g.mpi.DOUBLE],[recv.ravel(),rc,rd,g.mpi.DOUBLE])
        def multiply():
            ext[self.local_n:]=xp.asarray(recv);rev=self.transpose@y
            recv[:]=_host(rev[self.local_n:],xp,np)
            out=self.degree[:,None]*y-g.A@ext-rev[:self.local_n]
            return out
        out=_collective(self.comm,multiply)
        if self.comm is not None:self.comm.Alltoallv([recv.ravel(),rc,rd,g.mpi.DOUBLE],[send.ravel(),sc,sd,g.mpi.DOUBLE])
        def finish():
            if self.comm is not None:xp.add.at(out,g.request_idx,-xp.asarray(send))
            if normalized:out[...] *= self.invroot[:,None]
            if not bool(xp.all(xp.isfinite(out)).item()):raise ArithmeticError('nonfinite Laplacian result')
            return out
        return _collective(self.comm,finish)

    def _input(self,x,normalized,max_basis=None):
        xp=self.xp;g=self.g
        def prep():
            g._device(); shape=getattr(x,'shape',None)
            if shape is None:raise ValueError('sized ndarray required')
            shape=tuple(shape);one=len(shape)==1
            if len(shape) not in (1,2) or shape[0]!=self.local_n:raise ValueError('local block shape')
            k=1 if one else shape[1];self._admit(k)
            if max_basis is not None:self._admit(index(max_basis),krylov=True)
            a=xp.asarray(x)
            if a.dtype.kind not in 'biuf':raise ValueError('real values required')
            a=a.astype(xp.float64,copy=False).reshape(self.local_n,k)
            if not bool(xp.all(xp.isfinite(a)).item()):raise ValueError('nonfinite block')
            return a,one,k,bool(normalized)
        a,one,k,norm=_collective(self.comm,prep);_same(self.comm,('spectral_input',one,k,norm,max_basis));return a,one,norm

    def laplacian_matvec(self,x,*,normalized=False):
        _same(self.comm,('laplacian_matvec',));a,one,norm=self._input(x,normalized)
        b=self._block(a,norm)
        return _collective(self.comm,lambda:_host(b[:,0] if one else b,self.xp,self.np))

    def spectrum(self,x0,*,normalized=False,k=1,method='lanczos',which='smallest',max_basis=32,maxiter=100,rtol=1e-10,atol=1e-12,rank_tol=1e-12):
        """Reuse block Krylov/LOBPCG. Eigenvalue index is not certified."""
        _same(self.comm,('graph_spectrum',))
        def controls():
            kk,b,m=map(index,(k,max_basis,maxiter));r,a,t=map(float,(rtol,atol,rank_tol))
            if not 1<=kk<=self.n or b<kk+1 or m<1 or method not in ('lanczos','lobpcg') or which not in ('smallest','largest') or (method=='lobpcg' and b<3*kk) or not all(isfinite(v) and v>=0 for v in (r,a)) or not 0<t<1:raise ValueError('spectral controls')
            return kk,b,m,r,a,t
        kk,b,m,r,a,t=_collective(self.comm,controls);_same(self.comm,(kk,b,m,r,a,t,method,which))
        z,_,norm=self._input(x0,normalized,b)
        if not kk<=z.shape[1]<=b:raise ValueError('initial block column count')
        return solve_hermitian_krylov_dev(lambda v:self._block(v,norm),z,k=kk,method=method,which=which,backend=self.g.backend,comm=self.comm,gpu_device=self.g.device,max_basis=b,maxiter=m,rtol=r,atol=a,rank_tol=t)

    def _object_halo(self,local,*,reverse=False):
        """Exact proof payloads are bounded-size Python ints/endpoint pairs.
        Forward pulls one value/request; reverse returns one contribution/request.
        No full-state allgather. Caller admits object serialization workspace.
        """
        g=self.g
        def pack():
            if reverse:return [local[self.local_n+d:self.local_n+d+c] for d,c in zip(g.rd,g.recv)]
            return [[local[int(i)] for i in g.requests[d:d+c]] for d,c in zip(g.sd,g.send)]
        send=_collective(self.comm,pack);recv=send if self.comm is None else self.comm.alltoall(send)
        def finish():
            counts=g.send if reverse else g.recv
            if any(len(v)!=c for v,c in zip(recv,counts)):raise ValueError('proof halo size mismatch')
            return [v for part in recv for v in part]
        return _collective(self.comm,finish)

    def verify_eigenvalue(self,candidate,eigenvalue,*,normalized=False,bits=128,max_local_vertices=65536):
        """Independent CPU/MPI interval residual of original weighted arcs.
        Real binary64 candidate and eigenvalue interpreted as exact dyadics.
        Proves distance to some eigenvalue, never its index or multiplicity.
        """
        g=self.g;np=self.np
        def prep():
            b=index(bits);lim=index(max_local_vertices);mu=float(eigenvalue)
            if not 32<=b<=1024 or not 1<=lim<=65536 or self.local_n>lim or not isfinite(mu):raise ValueError('proof admission controls')
            extra=8192*(self.local_n+g.ghost_n+sum(g.send)+1)+512*g.size+8192
            if self.workspace_estimate+extra>self.cap:raise MemoryError('interval proof workspace cap')
            if len(candidate)!=self.local_n:raise ValueError('local candidate size')
            a=np.asarray(candidate)
            if a.shape!=(self.local_n,) or a.dtype.kind not in 'biuf':raise ValueError('real host candidate required')
            a=a.astype(np.float64,copy=False)
            if not np.all(np.isfinite(a)):raise ValueError('nonfinite candidate')
            return b,lim,mu,tuple(map(float,a)),bool(normalized)
        b,lim,mu,x,norm=_collective(self.comm,prep);_same(self.comm,('graph_eigen_proof',b,lim,mu,norm))
        # Independently rebuild degree from original int64 weights, not FP64 A.
        def degree():
            d=[0]*(self.local_n+g.ghost_n)
            for i in range(self.local_n):
                for e in range(int(g.host_ptr[i]),int(g.host_ptr[i+1])):
                    w=int(self.hw[e]);j=int(g.host_cols[e]);d[i]+=w;d[j]+=w
            return d
        d=_collective(self.comm,degree);remote=self._object_halo(d,reverse=True)
        def scale():
            for j,v in zip(g.requests,remote):d[int(j)]+=v
            dloc=d[:self.local_n];xi=[Interval.point(v,b) for v in x]
            inv=[Interval.point(0,b) if v==0 else Interval.point(v,b).sqrt().reciprocal() for v in dloc] if norm else None
            y=[u*v for u,v in zip(xi,inv)] if norm else xi
            return dloc,xi,inv,[(v.lo,v.hi) for v in y]
        dloc,xi,inv,y=_collective(self.comm,scale);ghost=self._object_halo(y)
        # L y: each original arc contributes w(y_i-y_j) at i and its negative at j.
        # Interval endpoints are exact integers; self loops cancel exactly.
        def residual_parts():
            ext=y+ghost;lo=[0]*len(ext);hi=lo.copy()
            for i in range(self.local_n):
                a,c=ext[i]
                for e in range(int(g.host_ptr[i]),int(g.host_ptr[i+1])):
                    j=int(g.host_cols[e]);w=int(self.hw[e])
                    if i==j or w==0:continue
                    u,v=ext[j];l=w*(a-v);h=w*(c-u)
                    lo[i]+=l;hi[i]+=h;lo[j]-=h;hi[j]-=l
            return list(zip(lo,hi))
        parts=_collective(self.comm,residual_parts);remote=self._object_halo(parts,reverse=True)
        def totals():
            for j,(l,h) in zip(g.requests,remote):
                j=int(j);a,c=parts[j];parts[j]=(a+l,c+h)
            m=Interval.point(mu,b);R=0
            for i,(a,c) in enumerate(parts[:self.local_n]):
                t=Interval(a,c,b)
                if norm:t=t*inv[i]
                r=t-m*xi[i];R+=max(abs(r.lo),abs(r.hi))**2
            q=sum((Fraction(v)**2 for v in x),Fraction(0));return R,q,max(dloc,default=0)
        R,q,dmax=_collective(self.comm,totals)
        if self.comm is not None:
            R=self.comm.allreduce(R,op=g.mpi.SUM);q=self.comm.allreduce(q,op=g.mpi.SUM);dmax=self.comm.allreduce(dmax,op=g.mpi.MAX)
        def result():
            if q<=0:raise ValueError('zero eigenvector')
            u=R*q.denominator;v=q.numerator;rad=isqrt(u//v)
            if rad*rad*v<u:rad+=1
            radius=Fraction(rad,1<<b);center=Fraction(mu);upper=2 if norm else 2*dmax
            lo=max(Fraction(0),center-radius);hi=min(Fraction(upper),center+radius)
            if lo>hi:raise ArithmeticError('inconsistent residual/spectral range')
            return DistributedGraphEigenProofDEV(Interval.bounds(lo,hi,b),radius,Interval.bounds(0,upper,b),norm)
        return _collective(self.comm,result)

    def bipartite(self,*,max_steps=None):
        """Exact weak projection two-coloring or odd closed-walk witness.
        Rooted shortest-hop parity from weak_components; includes zero arcs.
        """
        _same(self.comm,('spectral_bipartite',));r=self.weak_components(max_steps=max_steps);xp=self.xp
        if not r.converged:
            return DistributedBipartiteDEVResult(self.np.full(self.local_n,-1,dtype=self.np.int64),r.local_values,r.local_hops,self.start,self.stop,None,r.iterations,'DEV_LIMIT_PENDING')
        colors=_collective(self.comm,lambda:xp.asarray(r.local_hops%2,dtype=xp.uint64));ext=self._halo(colors)
        bad=_collective(self.comm,lambda:bool(xp.any(colors[self.rows]==ext[self.cols]).item()));yes=not self._any(bad)
        return DistributedBipartiteDEVResult(r.local_hops%2,r.local_values,r.local_hops,self.start,self.stop,yes,r.iterations,'DEV_BIPARTITE_PENDING' if yes else 'DEV_NONBIPARTITE_PENDING')

    def verify_bipartite(self,colors,*,bipartite,labels=None,hops=None):
        np=self.np;g=self.g
        def prep():
            if len(colors)!=self.local_n:raise ValueError('local colors shape')
            c=tuple(map(index,colors))
            if any(v not in (0,1) for v in c):raise ValueError('invalid color')
            return np.asarray(c,dtype=np.uint64),bool(bipartite)
        c,yes=_collective(self.comm,prep);_same(self.comm,('verify_bipartite',yes))
        if not yes:
            # Any rooted paths with same root, same parity, and a crossing
            # same-color edge form an odd closed walk, implying an odd cycle.
            if not self.verify_weak_components(labels,hops):return False
            parity=_collective(self.comm,lambda:all(int(a)==index(h)%2 for a,h in zip(c,hops)))
            if g._sum(int(parity))!=g.size:return False
        ext=self._halo(c,True)
        def check():
            return any(c[i]==ext[int(g.host_cols[e])] for i in range(self.local_n) for e in range(int(g.host_ptr[i]),int(g.host_ptr[i+1])))
        bad=self._any(_collective(self.comm,check));return (not bad) if yes else bad

    def _reverse_counts(self,ext,host=False):
        """Exact uint64 reverse sum. Per-vertex counts <=2*(n-1)."""
        g=self.g;np=self.np;xp=np if host else self.xp
        def pack():
            if self.comm is not None:self.recvbuf[:]=_host(ext[self.local_n:],xp,np)
        _collective(self.comm,pack)
        if self.comm is not None:
            self.comm.Alltoallv([self.recvbuf,g.recv,g.rd,g.mpi.UINT64_T],[self.sendbuf,g.send,g.sd,g.mpi.UINT64_T])
        def finish():
            out=ext[:self.local_n].copy()
            if self.comm is not None:xp.add.at(out,g.requests if host else g.request_idx,xp.asarray(self.sendbuf))
            return out
        return _collective(self.comm,finish)

    def core_numbers(self,*,max_rounds=None):
        """Weak undirected multigraph projection; each nonloop arc is one edge.
        Parallel reciprocal arcs count separately. Zero-weight arcs count.
        Batched minimum-degree peeling; O(n) rounds, full local scans.
        """
        xp=self.xp;g=self.g;sentinel=(1<<64)-1
        def controls():
            k=self.n if max_rounds is None else index(max_rounds)
            if k<0:raise ValueError('negative core limit')
            g._device();self._admit(1);return min(k,self.n)
        cap=_collective(self.comm,controls);_same(self.comm,('graph_core',cap))
        def init():
            c=xp.full(self.local_n,sentinel,dtype=xp.uint64)
            return c,c.copy(),self.rows!=self.cols
        core,layer,nonloop=_collective(self.comm,init);k=0;rounds=0;remaining=self.n
        for rounds in range(1,cap+1):
            active=_collective(self.comm,lambda:(core==sentinel).astype(xp.uint64));ext=self._halo(active)
            def contributions():
                a=xp.zeros(len(ext),dtype=xp.uint64)
                xp.add.at(a,self.rows,ext[self.cols]*nonloop)
                xp.add.at(a,self.cols,active[self.rows]*nonloop)
                return a
            deg=self._reverse_counts(_collective(self.comm,contributions))
            local=_collective(self.comm,lambda:int(xp.min(xp.where(active!=0,deg,xp.uint64(sentinel))).item()))
            d=local if self.comm is None else self.comm.allreduce(local,op=g.mpi.MIN)
            if d==sentinel:break
            k=max(k,d)
            def remove():
                mask=(active!=0)&(deg<=k);core[mask]=k;layer[mask]=rounds-1
                return int(xp.count_nonzero(mask).item())
            count=g._sum(_collective(self.comm,remove))
            if count<=0:raise ArithmeticError('no core peeling progress')
            remaining-=count
            if remaining==0:break
        def finish():
            def cv(a):
                a=_host(a,xp,self.np);v=self.np.where(a==sentinel,0,a).astype(self.np.int64);v[a==sentinel]=-1;return v
            return DistributedCoreDEVResult(cv(core),cv(layer),self.start,self.stop,rounds,remaining==0,'DEV_GRAPH_CORE_PENDING' if remaining==0 else 'DEV_LIMIT_PENDING')
        return _collective(self.comm,finish)

    def verify_core_numbers(self,core,layers):
        """Independent exact CPU/MPI lower-core and upper-peeling witnesses.
        For every v: degree in {u:c_u>=c_v} >= c_v; degree in
        {u:c_u>c_v or (c_u=c_v and layer_u>=layer_v)} <= c_v.
        These conditions imply exact core numbers for the multigraph model.
        """
        np=self.np;g=self.g
        def prep():
            self._admit(1)
            if len(core)!=self.local_n or len(layers)!=self.local_n:raise ValueError('core witness shape')
            c=tuple(map(index,core));l=tuple(map(index,layers))
            if any(not 0<=a<=2*(self.n-1) or not 0<=b<self.n for a,b in zip(c,l)):raise ValueError('core witness range')
            return np.asarray(c,dtype=np.uint64),np.asarray(l,dtype=np.uint64)
        c,l=_collective(self.comm,prep);_same(self.comm,('verify_graph_core',))
        ce=self._halo(c,True);le=self._halo(l,True)
        def count():
            low=np.zeros(len(ce),dtype=np.uint64);up=low.copy()
            for i in range(self.local_n):
                ci=int(c[i]);li=int(l[i])
                for e in range(int(g.host_ptr[i]),int(g.host_ptr[i+1])):
                    j=int(g.host_cols[e])
                    if i==j:continue
                    cj=int(ce[j]);lj=int(le[j])
                    if cj>=ci:low[i]+=np.uint64(1)
                    if ci>=cj:low[j]+=np.uint64(1)
                    if (cj,lj)>=(ci,li):up[i]+=np.uint64(1)
                    if (ci,li)>=(cj,lj):up[j]+=np.uint64(1)
            return low,up
        low,up=_collective(self.comm,count);low=self._reverse_counts(low,True);up=self._reverse_counts(up,True)
        ok=_collective(self.comm,lambda:bool(np.all((low>=c)&(up<=c))))
        return g._sum(int(ok))==g.size
