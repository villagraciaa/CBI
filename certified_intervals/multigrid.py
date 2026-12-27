"""Opt-in real FP64 multigrid candidates; no result is certified.

Geometric: scaled negative Laplacian, homogeneous Dirichlet, uniform grid.
MPI owns slabs, including coarse grids; only faces are host-staged.
Algebraic: reusable pair-aggregation Galerkin hierarchy, local CPU or GPU.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, cos, pi
from operator import index
from .core import Interval


@dataclass(frozen=True, slots=True)
class MultigridDEVResult:
    candidate: object  # host NumPy array, local slab for distributed geometric
    converged: bool
    cycles: int
    residual_inf: float
    status: str = 'DEV_MULTIGRID_CANDIDATE_PENDING'
    verification_certified: bool = False


@dataclass(frozen=True, slots=True)
class PoissonBarrierDEVResult:
    center_raw: object  # host array of Python integers, local slab
    radius_raw: int
    residual_upper: Fraction
    bits: int
    status: str = 'DEV_CPU_MPI_POISSON_PROOF_PENDING'
    verification_certified: bool = False

    def enclosure(self):
        """Materialize local intervals only on explicit request."""
        return tuple(Interval(int(x)-self.radius_raw, int(x)+self.radius_raw,
                              self.bits) for x in self.center_raw.flat)


def _backend(name, device):
    import numpy as np
    if name == 'cpu':
        return np, np
    if name != 'gpu':
        raise ValueError('backend must be cpu or gpu')
    import cupy as cp
    if device is None:
        if cp.cuda.runtime.getDeviceCount() != 1:
            raise ValueError('assign one visible GPU per rank or specify gpu_device')
        device = 0
    cp.cuda.Device(index(device)).use()
    return np, cp


def _host(x, xp, np):
    return x if xp is np else xp.asnumpy(x)


def _positive_int(x, name):
    y = index(x)
    if y < 1:
        raise ValueError(name + ' must be positive')
    return y


class GeometricMultigridDEV:
    """Reusable V-cycle for A=2d I - nearest neighbors on 2^k-1 grids.

    MPI: all ranks use same global shape and controls, each supplies local slab.
    Slab r owns global axis-0 points r*B+1,...,(r+1)*B, except final boundary.
    B=(shape[0]+1)/P; P must divide the power of two and B>=2.
    No all-gather of fields. Candidate only, exact proof is a separate method.
    """
    def __init__(self, shape, *, comm=None, backend='cpu', gpu_device=None,
                 smooth=2, coarse_sweeps=32, max_levels=32, smoother='jacobi',
                 omega=2/3):
        self.comm = comm
        self.rank = 0 if comm is None else comm.Get_rank()
        self.size = 1 if comm is None else comm.Get_size()
        self.mpi = None
        if comm is not None:
            from mpi4py import MPI
            self.mpi = MPI
        error = None
        try:
            self.shape = tuple(_positive_int(n, 'shape') for n in shape)
            if not 1 <= len(self.shape) <= 3 or any((n+1)&n for n in self.shape):
                raise ValueError('require 1D/2D/3D dimensions 2^k-1')
            if (self.shape[0]+1)%self.size or (self.shape[0]+1)//self.size < 2:
                raise ValueError('MPI size must divide first grid extent + 1; slab >=2 intervals')
            self.smooth = _positive_int(smooth, 'smooth')
            self.coarse_sweeps = _positive_int(coarse_sweeps, 'coarse_sweeps')
            self.max_levels = _positive_int(max_levels, 'max_levels')
            self.omega = float(omega)
            self.smoother = smoother
            if smoother not in ('jacobi','chebyshev') or not 0 < self.omega < 1:
                raise ValueError('invalid smoother or omega')
            self.np, self.xp = _backend(backend, gpu_device)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        self._errors(error)
        if comm is not None:
            key = (self.shape,self.smooth,self.coarse_sweeps,self.max_levels,self.smoother,self.omega)
            if any(k != key for k in comm.allgather(key)):
                raise ValueError('inconsistent geometric MPI controls')
        self.levels = [self.shape]
        while len(self.levels)<self.max_levels:
            s=self.levels[-1]
            if min(s)<3 or (s[0]+1)//self.size<4:
                break
            self.levels.append(tuple((n-1)//2 for n in s))
        self.local_shape=self._local_shape(self.shape)

    def _errors(self, error):
        errors = [error] if self.comm is None else self.comm.allgather(error)
        if any(e is not None for e in errors):
            raise ValueError('collective input/backend error: '+str(errors))

    def _local_shape(self, shape):
        return ((shape[0]+1)//self.size-(self.rank==self.size-1),)+shape[1:]

    def _faces(self, a, xp):
        """Ghosts from immediate rank neighbors, zero at physical boundary."""
        lo=xp.zeros(a.shape[1:],dtype=a.dtype); hi=xp.zeros_like(lo)
        if self.size>1:
            left=self.rank-1 if self.rank else self.mpi.PROC_NULL
            right=self.rank+1 if self.rank+1<self.size else self.mpi.PROC_NULL
            got=self.comm.sendrecv(_host(a[-1],xp,self.np),dest=right,sendtag=31,
                                   source=left,recvtag=31)
            if left != self.mpi.PROC_NULL: lo=xp.asarray(got,dtype=a.dtype)
            got=self.comm.sendrecv(_host(a[0],xp,self.np),dest=left,sendtag=32,
                                   source=right,recvtag=32)
            if right != self.mpi.PROC_NULL: hi=xp.asarray(got,dtype=a.dtype)
        return lo,hi

    def _operator(self, a, xp):
        out=(2*a.ndim)*a
        for axis in range(a.ndim):
            v=xp.moveaxis(a,axis,0); y=xp.moveaxis(out,axis,0)
            y[1:] -= v[:-1]; y[:-1] -= v[1:]
            if axis==0:
                lo,hi=self._faces(a,xp)
                if a.ndim==1 and a.dtype==object:
                    lo,hi=lo.item(),hi.item()
                y[0]-=lo; y[-1]-=hi
        return out

    def _restrict(self, a):
        xp=self.xp
        for axis in range(a.ndim):
            v=xp.moveaxis(a,axis,0)
            if axis==0: lo,hi=self._faces(v,xp)
            else: lo=hi=xp.zeros(v.shape[1:],dtype=v.dtype)
            pad=xp.concatenate((lo[None,...],v,hi[None,...]),axis=0)
            c=(pad[1:-2:2]+2*pad[2:-1:2]+pad[3::2])*0.25
            a=xp.moveaxis(c,0,axis)
        return a

    def _prolong(self, a, target):
        xp=self.xp
        # Reverse tensor restriction order; axis 0 last for fine slab face exchange.
        for axis in reversed(range(a.ndim)):
            v=xp.moveaxis(a,axis,0)
            if axis==0: lo,hi=self._faces(v,xp)
            else: lo=hi=xp.zeros(v.shape[1:],dtype=v.dtype)
            p=xp.empty((target[axis],)+v.shape[1:],dtype=v.dtype)
            p[1::2]=v
            pad=xp.concatenate((lo[None,...],v,hi[None,...]),axis=0)
            p[::2]=(pad[:-1]+pad[1:])[:p[::2].shape[0]]*0.5
            a=xp.moveaxis(p,0,axis)
        return a

    def _smooth(self, x,b,count,reverse=False,coarse=False):
        # Eigenvalues of D^-1 A in (0,2); high-frequency target [1/d,2].
        if self.smoother=='chebyshev' and not coarse:
            low=1/x.ndim
            weights=[1/((2+low)/2+(2-low)/2*cos(pi*(2*j+1)/(2*count))) for j in range(count)]
            if reverse: weights.reverse()
        else: weights=[self.omega]*count
        for w in weights:
            x += (w/(2*x.ndim))*(b-self._operator(x,self.xp))
        return x

    def _cycle(self,x,b,level):
        if level==len(self.levels)-1:
            return self._smooth(x,b,self.coarse_sweeps,coarse=True)
        self._smooth(x,b,self.smooth)
        # A_h is dimensionless h^2 L_h; H=2h implies coarse RHS 4 R r_h.
        c=4*self._restrict(b-self._operator(x,self.xp))
        e=self._cycle(self.xp.zeros_like(c),c,level+1)
        x+=self._prolong(e,x.shape)
        return self._smooth(x,b,self.smooth,reverse=True)

    def _input(self,b):
        error=None; v=None
        try:
            if self.xp.iscomplexobj(b): raise ValueError('real RHS required')
            v=self.xp.asarray(b,dtype=self.xp.float64)
            if v.shape!=self.local_shape or not bool(self.xp.isfinite(v).all()):
                raise ValueError('local RHS shape or finiteness')
        except Exception as exc: error=str(exc)
        self._errors(error)
        return v

    def apply(self,b):
        """Fixed one V-cycle from zero; collective for MPI. Device output."""
        b=self._input(b)
        return self._cycle(self.xp.zeros_like(b),b,0)

    def _max(self,value):
        return value if self.comm is None else self.comm.allreduce(value,op=self.mpi.MAX)

    def solve(self,b,*,rtol=1e-10,atol=1e-12,max_cycles=100):
        b=self._input(b)
        error=None
        try:
            rtol,atol=float(rtol),float(atol); max_cycles=_positive_int(max_cycles,'max_cycles')
            if not all(isfinite(t) and t>=0 for t in (rtol,atol)): raise ValueError('tolerances')
        except Exception as exc: error=str(exc)
        self._errors(error)
        if self.comm is not None and any(k!=(rtol,atol,max_cycles) for k in self.comm.allgather((rtol,atol,max_cycles))):
            raise ValueError('inconsistent solve controls')
        x=self.xp.zeros_like(b)
        initial=self._max(float(self.xp.max(self.xp.abs(b))))
        target=max(atol,rtol*initial); res=initial; k=0
        while res>target and k<max_cycles:
            self._cycle(x,b,0); k+=1
            local=float(self.xp.max(self.xp.abs(b-self._operator(x,self.xp))))
            res=self._max(local if isfinite(local) else float('inf'))
            if not isfinite(res): break
        return MultigridDEVResult(_host(x,self.xp,self.np),isfinite(res) and res<=target,k,res)

    def verify(self,b,candidate,*,bits=128):
        """Independent exact integer residual on scaled Poisson stencil.

        b may be real scalars or CBI Intervals on the chosen grid. Candidate
        is converted to a dyadic point; returned centers, NOT FP64 input,
        define the enclosure. MPI uses Python arbitrary precision integer faces.
        """
        error=None
        try:
            bits=_positive_int(bits,'bits'); np=self.np
            b=np.asarray(b,dtype=object); x=np.asarray(candidate,dtype=object)
            if b.shape!=self.local_shape or x.shape!=self.local_shape: raise ValueError('local proof shape')
            center=np.empty(x.shape,dtype=object); lo=np.empty(x.shape,dtype=object); hi=np.empty(x.shape,dtype=object)
            for i in np.ndindex(x.shape):
                v=x[i].item() if isinstance(x[i],np.generic) else x[i]
                w=b[i].item() if isinstance(b[i],np.generic) else b[i]
                c=Interval.point(v,bits); center[i]=(c.lo+c.hi)//2
                q=w if isinstance(w,Interval) else Interval.point(w,bits)
                if q.bits!=bits: raise ValueError('mixed proof precision')
                lo[i],hi[i]=q.lo,q.hi
        except Exception as exc: error=str(exc)
        self._errors(error)
        if self.comm is not None and any(p!=bits for p in self.comm.allgather(bits)):
            raise ValueError('inconsistent proof bits')
        ax=self._operator(center,np)
        rmax=self._max(max(int(max(abs(a-z),abs(b-z))) for a,b,z in zip(lo.flat,hi.flat,ax.flat)))
        # A v >= 1, v=i(N+1-i)/2 in one coordinate. Min across axes.
        barrier=min(((n+1)**2)//4 for n in self.shape)
        radius=(rmax*barrier+1)//2
        return PoissonBarrierDEVResult(center,radius,Fraction(rmax,1<<bits),bits)


class AggregationMultigridDEV:
    """Reusable unsmoothed pair-aggregation Galerkin V-cycle (real SPD assumed).

    CPU setup, CPU/GPU apply. Each fine row has exactly one unit prolongation
    entry; coarse nnz cannot exceed fine nnz. No dense coarse solve.
    """
    def __init__(self,A,*,backend='cpu',gpu_device=None,max_levels=20,
                 max_hierarchy_nnz=10_000_000,coarse_size=32,smooth=2,coarse_sweeps=40):
        import scipy.sparse as sp
        np,xp=_backend(backend,gpu_device); self.np,self.xp=np,xp
        self.smooth=_positive_int(smooth,'smooth');self.coarse_sweeps=_positive_int(coarse_sweeps,'coarse_sweeps')
        cap=_positive_int(max_hierarchy_nnz,'max_hierarchy_nnz'); levels=_positive_int(max_levels,'max_levels'); coarse_size=_positive_int(coarse_size,'coarse_size')
        if not sp.issparse(A) or np.iscomplexobj(A.data): raise ValueError('real sparse matrix required')
        if A.nnz>cap: raise MemoryError('input nnz exceeds hierarchy cap')
        a=sp.csr_matrix(A,dtype=np.float64,copy=True);a.sum_duplicates();a.eliminate_zeros();a.sort_indices()
        if a.shape[0]!=a.shape[1] or a.shape[0]==0 or not np.isfinite(a.data).all() or (a-a.T).nnz:
            raise ValueError('finite exactly symmetric square CSR required')
        self.levels=[]; self.hierarchy_nnz=0; self.n=a.shape[0]
        sparse=sp
        if xp is not np:
            import cupyx.scipy.sparse as sparse
        for level in range(levels):
            n=a.shape[0]; d=a.diagonal()
            if (d<=0).any() or not np.isfinite(d).all(): raise ValueError('positive diagonal required')
            self.hierarchy_nnz+=a.nnz
            if self.hierarchy_nnz>cap: raise MemoryError('hierarchy nnz cap')
            inv=1/d; row=np.asarray(abs(a).sum(axis=1)).ravel()*inv
            if not np.isfinite(row).all() or not np.isfinite(inv).all(): raise ValueError('nonfinite scaling')
            omega=min(2/3,1/float(row.max()))
            entry=[sparse.csr_matrix(a),xp.asarray(inv),omega,None,None];self.levels.append(entry)
            if n<=coarse_size or level+1==levels or self.hierarchy_nnz+a.nnz>cap: break
            ids=np.full(n,-1,dtype=np.int64); k=0
            for i in range(n):
                if ids[i]>=0: continue
                ids[i]=k
                start,stop=a.indptr[i:i+2]; js=a.indices[start:stop]; vals=a.data[start:stop]
                free=(ids[js]<0)&(vals!=0)
                if free.any():
                    cand=js[free];ids[cand[np.argmax(np.abs(vals[free]))]]=k
                k+=1
            if k>=n: break
            # Each nonzero maps to exactly one coarse coordinate, no SpGEMM fill.
            coo=a.tocoo(copy=False); c=sp.coo_matrix((coo.data,(ids[coo.row],ids[coo.col])),shape=(k,k)).tocsr()
            c.sum_duplicates();c.eliminate_zeros();c.sort_indices()
            # FP64 summation order can differ for opposite offdiagonal entries.
            # Symmetrize to protect symmetric candidate preconditioner; union
            # pattern is already symmetric because input structure is symmetric.
            c=(c*0.5+c.T*0.5).tocsr();c.eliminate_zeros()
            if c.nnz>cap-self.hierarchy_nnz: break
            p=sp.csr_matrix((np.ones(n),(np.arange(n),ids)),shape=(n,k))
            entry[3]=sparse.csr_matrix(p);entry[4]=entry[3].T.tocsr();a=c

    def _cycle(self,b,level):
        xp=self.xp;a,inv,w,p,pt=self.levels[level];x=xp.zeros_like(b)
        for _ in range(self.coarse_sweeps if p is None else self.smooth): x+=w*inv*(b-a@x)
        if p is not None:
            x+=p@self._cycle(pt@(b-a@x),level+1)
            for _ in range(self.smooth): x+=w*inv*(b-a@x)
        return x

    def _input(self,b):
        if self.xp.iscomplexobj(b): raise ValueError('real RHS required')
        b=self.xp.asarray(b,dtype=self.xp.float64)
        if b.shape!=(self.n,) or not bool(self.xp.isfinite(b).all()): raise ValueError('RHS shape or finiteness')
        return b

    def apply(self,b):
        """One fixed linear V-cycle; reusable candidate preconditioner."""
        return self._cycle(self._input(b),0)

    def solve(self,b,*,rtol=1e-10,atol=1e-12,max_cycles=100):
        b=self._input(b);xp=self.xp;a=self.levels[0][0];x=xp.zeros_like(b);r=b.copy();k=0
        rtol,atol=float(rtol),float(atol);max_cycles=_positive_int(max_cycles,'max_cycles')
        if not all(isfinite(t) and t>=0 for t in (rtol,atol)): raise ValueError('tolerances')
        res=float(xp.max(xp.abs(r))); target=max(atol,rtol*res)
        while res>target and k<max_cycles:
            x+=self._cycle(r,0);r=b-a@x;k+=1;res=float(xp.max(xp.abs(r)))
            if not isfinite(res):break
        return MultigridDEVResult(_host(x,xp,self.np),isfinite(res) and res<=target,k,res)
