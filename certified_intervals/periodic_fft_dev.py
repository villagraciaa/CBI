"""DEV periodic discrete PDE solver. Floating candidates, independent exact CPU proof.

Real fields on 1--3D uniform periodic grids, constant positive axis weights.
MPI slab input / spectral column transpose (host-staged); 1D MPI unsupported.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, isqrt, prod
from operator import index
from .core import Interval
from .multigrid_dev import _backend, _host


@dataclass(frozen=True, slots=True)
class PeriodicFFTDEVResult:
    candidate: object
    residual_inf: float
    converged: bool
    iterations: int
    status: str = 'DEV_PERIODIC_FFT_CANDIDATE_PENDING'
    verification_certified: bool = False


@dataclass(frozen=True, slots=True)
class PeriodicFFTProofDEVResult:
    center_raw: object
    radius_raw: int
    bits: int
    mean_raw: Fraction
    spectral_gap_lower: Fraction
    residual_l2_upper: Fraction
    status: str = 'DEV_PERIODIC_CPU_MPI_PROOF_PENDING'
    verification_certified: bool = False

    def enclosure(self):
        # Exact center is (center_raw - mean_raw)/2**bits. Round outward.
        lo = self.mean_raw.numerator // self.mean_raw.denominator
        hi = -((-self.mean_raw.numerator) // self.mean_raw.denominator)
        return tuple(Interval(int(v)-hi-self.radius_raw, int(v)-lo+self.radius_raw,
                              self.bits) for v in self.center_raw.flat)


def _parts(n, p):
    q, r = divmod(n, p)
    return tuple((i*q+min(i,r), (i+1)*q+min(i+1,r)) for i in range(p))


def _dyadic(v):
    # Use explicit binary rational coefficients, exact Fraction accepted.
    if hasattr(v, 'item'): v = v.item()
    q = Fraction(v)
    if q.denominator & (q.denominator-1):
        raise ValueError('coefficient must be dyadic (integer, float, or dyadic Fraction)')
    return q


def _ceil_sqrt(q):
    if q < 0: raise ValueError('negative squared bound')
    k = isqrt(q.numerator // q.denominator)
    return k + (k*k*q.denominator < q.numerator)


class PeriodicFFTDEV:
    """Reusable inverse of shift*I + sum a_j(2I-S_j-S_j^-1).

    shift>=0, a_j>0 exact dyadics. For shift=0, apply projects onto zero mean;
    solve requires compatible forcing (FP64 tolerance only, proof checks exact).
    All MPI participants supply local real slabs and identical controls.
    """
    def __init__(self, shape, *, weights=None, shift=0, backend='cpu',
                 comm=None, gpu_device=None):
        self.comm=comm; self.rank=0 if comm is None else comm.Get_rank()
        self.size=1 if comm is None else comm.Get_size()
        if comm is not None:
            from mpi4py import MPI
            self.mpi=MPI
        error=None
        try:
            self.shape=tuple(index(n) for n in shape)
            if not 1<=len(self.shape)<=3 or min(self.shape)<2:
                raise ValueError('require 1D--3D periodic grid, each dimension >=2')
            self.n=prod(self.shape); self.cols=prod(self.shape[1:])
            if self.size>min(self.shape[0],self.cols):
                raise ValueError('MPI ranks exceed slab or spectral column count (1D serial only)')
            self.weights=tuple(_dyadic(a) for a in ([1]*len(self.shape) if weights is None else weights))
            self.shift=_dyadic(shift)
            if len(self.weights)!=len(self.shape) or min(self.weights)<=0 or self.shift<0:
                raise ValueError('positive axis weights and nonnegative shift required')
            if not all(isfinite(float(a)) and float(a)>0 for a in self.weights):
                raise ValueError('weights outside FP64 range')
            if not isfinite(float(self.shift)) or (self.shift>0 and float(self.shift)==0):
                raise ValueError('shift outside FP64 range')
            self.np,self.xp=_backend(backend,gpu_device)
            self.rows=_parts(self.shape[0],self.size); self.columns=_parts(self.cols,self.size)
            l,h=self.rows[self.rank]; self.local_shape=(h-l,)+self.shape[1:]
        except Exception as exc: error=f'{type(exc).__name__}: {exc}'
        self._errors(error)
        self._same((self.shape,self.weights,self.shift,backend))
        error=None
        try:
            xp=self.xp; lo,hi=self.columns[self.rank]
            # Spectral coordinates for local columns only, no full mesh.
            c=xp.arange(lo,hi,dtype=xp.int64); trans=xp.full(hi-lo,float(self.shift),dtype=xp.float64)
            stride=self.cols
            for n,a in zip(self.shape[1:],self.weights[1:]):
                stride//=n; k=(c//stride)%n
                trans+=4*float(a)*xp.sin(xp.pi*k/n)**2
            k=xp.arange(self.shape[0],dtype=xp.float64)
            symbol=(4*float(self.weights[0])*xp.sin(xp.pi*k/self.shape[0])**2)[:,None]+trans[None,:]
            if self.shift==0 and lo==0: symbol[0,0]=1.0
            if not bool(xp.all(xp.isfinite(symbol)&(symbol>0))): raise ValueError('invalid FP64 symbol')
            self.inverse_symbol=1/symbol
            if not bool(xp.all(xp.isfinite(self.inverse_symbol))): raise ValueError('inverse symbol overflow')
            if self.shift==0 and lo==0: self.inverse_symbol[0,0]=0.0
        except Exception as exc: error=f'{type(exc).__name__}: {exc}'
        self._errors(error)

    def _errors(self,error):
        errors=[error] if self.comm is None else self.comm.allgather(error)
        if any(e is not None for e in errors):
            raise ValueError('periodic FFT collective validation: '+str(errors))

    def _same(self,value):
        if self.comm is not None and any(v!=value for v in self.comm.allgather(value)):
            raise ValueError('inconsistent periodic FFT rank controls')

    def _sum(self,value):
        # mpi4py object sum is arbitrary precision for Python ints/Fractions.
        return value if self.comm is None else self.comm.allreduce(value,op=self.mpi.SUM)

    def _max(self,value):
        return value if self.comm is None else self.comm.allreduce(value,op=self.mpi.MAX)

    def _input(self,b):
        error=None
        try:
            xp=self.xp; raw=xp.asarray(b)
            if xp.iscomplexobj(raw): raise ValueError('real field required')
            x=xp.asarray(raw,dtype=xp.float64)
            if x.shape!=self.local_shape or not bool(xp.all(xp.isfinite(x))):
                raise ValueError('invalid local field shape or nonfinite data')
        except Exception as exc: error=str(exc)
        self._errors(error); return x

    def _transpose(self,x,forward):
        if self.comm is None: return x
        xp,np=self.xp,self.np
        if forward:
            send=[np.ascontiguousarray(_host(x[:,l:h],xp,np)) for l,h in self.columns]
            recv=self.comm.alltoall(send)
            return xp.asarray(np.concatenate(recv,axis=0))
        send=[np.ascontiguousarray(_host(x[l:h,:],xp,np)) for l,h in self.rows]
        recv=self.comm.alltoall(send)
        return xp.asarray(np.concatenate(recv,axis=1))

    def _apply(self,b):
        xp=self.xp; axes=tuple(range(1,len(self.shape)))
        f=xp.fft.fftn(b,axes=axes) if axes else b.astype(xp.complex128)
        f=self._transpose(f.reshape(self.local_shape[0],self.cols),True)
        f=xp.fft.fft(f,axis=0); f*=self.inverse_symbol
        f=xp.fft.ifft(f,axis=0); f=self._transpose(f,False).reshape(self.local_shape)
        return (xp.fft.ifftn(f,axes=axes) if axes else f).real.copy()

    def apply(self,b):
        """One inverse/preconditioner application; device-local real output."""
        return self._apply(self._input(b))

    def _neighbors(self,x,axis,xp):
        if axis!=0 or self.size==1: return xp.roll(x,1,axis),xp.roll(x,-1,axis)
        np=self.np; prev=(self.rank-1)%self.size; nxt=(self.rank+1)%self.size
        left=self.comm.sendrecv(_host(x[-1],xp,np),dest=nxt,sendtag=470,source=prev,recvtag=470)
        right=self.comm.sendrecv(_host(x[0],xp,np),dest=prev,sendtag=471,source=nxt,recvtag=471)
        l=xp.empty_like(x); r=xp.empty_like(x)
        l[1:]=x[:-1]; l[0]=xp.asarray(left); r[:-1]=x[1:]; r[-1]=xp.asarray(right)
        return l,r

    def _stencil(self,x,xp,weights,shift):
        y=x*shift
        for j,a in enumerate(weights):
            l,r=self._neighbors(x,j,xp); y+=a*(2*x-l-r)
        return y

    def _norm(self,x):
        v=float(self.xp.max(self.xp.abs(x)))
        return self._max(v if isfinite(v) else float('inf'))

    def _controls(self,rtol,atol,maxiter):
        error=None
        try:
            rtol,atol,maxiter=float(rtol),float(atol),index(maxiter)
            if maxiter<1 or not all(isfinite(v) and v>=0 for v in (rtol,atol)):
                raise ValueError('invalid convergence controls')
        except Exception as exc: error=str(exc)
        self._errors(error); self._same((rtol,atol,maxiter)); return rtol,atol,maxiter

    def solve(self,b,*,rtol=1e-10,atol=1e-12):
        b=self._input(b); rtol,atol,_=self._controls(rtol,atol,1)
        target=max(atol,rtol*self._norm(b))
        if self.shift==0:
            mean=self._sum(float(self.xp.sum(b)))/self.n
            if not isfinite(mean) or abs(mean)>target: raise ValueError('periodic Poisson incompatible mean')
        x=self._apply(b)
        res=self._norm(b-self._stencil(x,self.xp,tuple(map(float,self.weights)),float(self.shift)))
        return PeriodicFFTDEVResult(_host(x,self.xp,self.np),res,isfinite(res) and res<=target,1)

    def solve_reaction(self,b,reaction,*,rtol=1e-10,atol=1e-12,maxiter=1000):
        """PCG for positive variable reaction plus constant periodic diffusion.

        Requires shift>0 for SPD FFT preconditioner. Reaction is total local
        diagonal coefficient, not an increment to shift. Candidate only.
        """
        b=self._input(b); v=self._input(reaction)
        rtol,atol,maxiter=self._controls(rtol,atol,maxiter)
        self._errors(None if self.shift>0 and bool(self.xp.all(v>0)) else 'strictly positive reaction and preconditioner shift required')
        xp=self.xp; w=tuple(map(float,self.weights))
        dot=lambda a,c:self._sum(float(xp.sum(a*c)))
        target=max(atol,rtol*self._norm(b)); x=xp.zeros_like(b); r=b.copy(); k=0
        res=self._norm(r); z=self._apply(r); p=z.copy(); rz=dot(r,z)
        while res>target and k<maxiter and isfinite(rz) and rz>0:
            ap=self._stencil(p,xp,w,v); d=dot(p,ap)
            if not isfinite(d) or d<=0: break
            alpha=rz/d
            if not isfinite(alpha): break
            x+=alpha*p; r-=alpha*ap; k+=1; res=self._norm(r)
            if res<=target: break
            z=self._apply(r); new=dot(r,z)
            if not isfinite(new) or new<=0: break
            p*=new/rz; p+=z; rz=new
        # Always recompute true residual, never certify recursive FP64 residual.
        res=self._norm(b-self._stencil(x,xp,w,v))
        return PeriodicFFTDEVResult(_host(x,xp,self.np),res,isfinite(res) and res<=target,k)

    def verify(self,b,candidate,*,bits=128):
        """Exact dyadic residual proof for constant coefficients, CPU/MPI.

        For Poisson, forcing must be exact on the chosen grid and sum to zero.
        Screened case permits interval RHS. Quantized candidate is the center;
        mean-zero projection uses an exact rational offset. No FFT in proof.
        """
        error=None
        try:
            np=self.np; bits=index(bits)
            if bits<1: raise ValueError('bits must be positive')
            b=np.asarray(b,dtype=object); x=np.asarray(candidate,dtype=object)
            if b.shape!=self.local_shape or x.shape!=self.local_shape: raise ValueError('proof local shape')
            c=np.empty(x.shape,dtype=object); lo=np.empty_like(c); hi=np.empty_like(c)
            for i in np.ndindex(x.shape):
                q=Interval.point(x[i],bits); c[i]=(q.lo+q.hi)//2
                q=b[i] if isinstance(b[i],Interval) else Interval.point(b[i],bits)
                if q.bits!=bits: raise ValueError('mixed proof bits')
                if self.shift==0 and q.lo!=q.hi: raise ValueError('Poisson requires exact grid-point forcing')
                lo[i],hi[i]=q.lo,q.hi
        except Exception as exc: error=str(exc)
        self._errors(error); self._same(bits)
        if self.shift==0 and self._sum(sum(lo.flat))!=0: raise ValueError('nonzero exact forcing sum')
        q=max(a.denominator for a in (*self.weights,self.shift))
        w=tuple(int(a*q) for a in self.weights); s=int(self.shift*q)
        ax=self._stencil(c,np,w,s)
        r2=self._sum(sum(max(abs(int(l)*q-int(t)),abs(int(h)*q-int(t)))**2 for l,h,t in zip(lo.flat,hi.flat,ax.flat)))
        gap=self.shift if self.shift>0 else min(16*a/(n*n) for a,n in zip(self.weights,self.shape))
        radius=_ceil_sqrt(Fraction(r2,q*q)/(gap*gap))
        mean=Fraction(self._sum(sum(c.flat)),self.n) if self.shift==0 else Fraction(0)
        return PeriodicFFTProofDEVResult(c,radius,bits,mean,gap,Fraction(_ceil_sqrt(Fraction(r2)),q*(1<<bits)))
