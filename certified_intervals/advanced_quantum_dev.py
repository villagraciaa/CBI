"""Stage71I matrix-free quantum dynamics. Development paths, not certified.
Periodic collocation, finite spin Hilbert spaces and finite density operators.
All units consistent; no continuum or many-body truncation certificate.
"""
from __future__ import annotations
from fractions import Fraction as Q
from math import isfinite, prod
from operator import index
from bisect import bisect_left
from itertools import islice
from .core import Interval
from .complex import ComplexBall
from .linalg import Matrix
from .sparse_solvers_dev import RealIntervalCSR
from .spectral import _norm2_upper
from .quantum_dynamics_dev import _numeric, _vec, _positive, _cap, QuantumStepProofDEVResult, _complex_matrix
from .periodic_fft_dev import PeriodicFFTDEV, _parts
from .multigrid_dev import _backend, _host
from .native_fft_dev import NativeFFTPlanDEV
from .physics_extensions_dev import schrodinger_dirichlet_1d_dev


def _collective(comm, fn):
    try: value=fn(); error=None
    except Exception as exc: value=None; error=f'{type(exc).__name__}: {exc}'
    errors=[error] if comm is None else comm.allgather(error)
    if any(e is not None for e in errors):
        raise ValueError('quantum collective admission: '+str(errors))
    return value


def _same(comm, sig):
    if comm is not None and any(s!=sig for s in comm.allgather(sig)):
        raise ValueError('inconsistent quantum MPI controls')


def _scalar(x,positive=False):
    v=float(x)
    if not isfinite(v) or (positive and v<=0):raise ValueError('invalid finite scalar')
    return v


class DistributedSplitQuantumDEV:
    """1--3D static real potential, periodic Fourier collocation, Strang step.
    Slab layout in real space, spectral column layout during x FFT. Reuses
    Stage47 transpose; host-staged all-to-all, never gathers global state.
    MPI requires >=2D and nonempty slab/column partitions. Dedicated comm.
    """
    status='DEV_DISTRIBUTED_QUANTUM_SPLIT_PENDING'
    verification_certified=False
    def __init__(self,potential,shape,*,spacing,step,mass=1,hbar=1,backend='cpu',comm=None,gpu_device=None,fft_plan=None,max_workspace_bytes=256*1024**2):
        self.comm=comm;self.rank=0 if comm is None else comm.Get_rank();self.size=1 if comm is None else comm.Get_size()
        def setup():
            self.np,self.xp=_backend(backend,gpu_device);xp=self.xp
            self.shape=tuple(map(index,shape));dx=tuple(_scalar(v,True) for v in spacing)
            h=_scalar(step);m=_scalar(mass,True);hb=_scalar(hbar,True);cap=_cap(max_workspace_bytes)
            if not 1<=len(self.shape)<=3 or len(dx)!=len(self.shape) or min(self.shape)<2 or h==0:raise ValueError('invalid periodic shape/spacing/step')
            self.cols=prod(self.shape[1:]);n=self.shape[0]
            if self.size>min(n,self.cols):raise ValueError('MPI requires nonempty slabs and spectral columns')
            self.rows=_parts(n,self.size);self.columns=_parts(self.cols,self.size)
            lo,hi=self.rows[self.rank];cl,ch=self.columns[self.rank]
            self.local_shape=(hi-lo,)+self.shape[1:];a=prod(self.local_shape);b=n*(ch-cl)
            # Explicit principal arrays plus host send/receive and transpose copies.
            self.workspace_estimate=16*(12*a+12*b+4*(n+ch-cl)+32)
            if self.workspace_estimate>cap:raise MemoryError('split quantum workspace admission cap')
            V=_numeric(xp,potential,xp.float64,real=True)
            if V.shape!=self.local_shape:raise ValueError('local potential slab shape')
            if fft_plan is not None and (self.size!=1 or backend!='cpu' or not isinstance(fft_plan,NativeFFTPlanDEV) or fft_plan.shape!=self.shape or fft_plan.axes!=tuple(range(len(self.shape))) or fft_plan.norm=='none'):raise ValueError('compatible normalized serial native FFT plan required')
            self.plan=fft_plan;vp=-h*V/(2*hb)
            c=xp.arange(cl,ch,dtype=xp.int64);k2=xp.zeros(ch-cl,dtype=xp.float64);stride=self.cols
            for length,d in zip(self.shape[1:],dx[1:]):
                stride//=length;k=(c//stride)%length;k=xp.where(k<((length+1)//2),k,k-length)
                k2+=(2*xp.pi*k/(length*d))**2
            kx=2*xp.pi*xp.fft.fftfreq(n,d=dx[0]);tp=-(h*hb/(2*m))*(kx[:,None]**2+k2[None,:])
            if not bool(xp.all(xp.isfinite(vp)).item()) or not bool(xp.all(xp.isfinite(tp)).item()):raise ArithmeticError('nonfinite phase')
            self.v=xp.exp(1j*vp);self.t=xp.exp(1j*tp)
            return self.shape,dx,h,m,hb,backend,cap,fft_plan is not None
        sig=_collective(comm,setup);_same(comm,sig)
    def step(self,psi):
        xp=self.xp
        def prep():
            x=_numeric(xp,psi,xp.complex128)
            if x.shape!=self.local_shape:raise ValueError('local wavefunction slab shape')
            return self.v*x
        z=_collective(self.comm,prep)
        if self.plan is not None:
            y=self.v*self.plan.execute(self.t.reshape(self.shape)*self.plan.execute(z),inverse=True)
        else:
            axes=tuple(range(1,len(self.shape)))
            f=xp.fft.fftn(z,axes=axes) if axes else z
            f=PeriodicFFTDEV._transpose(self,f.reshape(self.local_shape[0],self.cols),True)
            f=xp.fft.fft(f,axis=0);f*=self.t;f=xp.fft.ifft(f,axis=0)
            f=PeriodicFFTDEV._transpose(self,f,False).reshape(self.local_shape)
            y=self.v*(xp.fft.ifftn(f,axes=axes) if axes else f)
        def check():
            if not bool(xp.all(xp.isfinite(y)).item()):raise ArithmeticError('nonfinite split update')
            return y
        return _collective(self.comm,check)


class SpinChainHamiltonianDEV:
    """Matrix-free open/periodic transverse-field Ising H=-J sum ZZ-g sum X.
    Computational basis bit i is spin i. P=2^p ranks, contiguous shards,
    remote bit flip exchanges one local block with XOR partner. No global state.
    Callable on local vectors or blocks for inherited Hermitian Krylov engines.
    """
    status='DEV_SPIN_CHAIN_PENDING'
    verification_certified=False
    def __init__(self,spins,*,coupling=1,field=1,periodic=False,backend='cpu',comm=None,gpu_device=None,tile=65536,max_workspace_bytes=256*1024**2):
        self.comm=comm;self.rank=0 if comm is None else comm.Get_rank();self.size=1 if comm is None else comm.Get_size()
        def setup():
            self.np,self.xp=_backend(backend,gpu_device);xp=self.xp
            self.spins=index(spins);self.J=_scalar(coupling);self.g=_scalar(field);self.periodic=bool(periodic);self.cap=_cap(max_workspace_bytes);self.tile=_cap(tile)
            if not 2<=self.spins<=60 or self.size&(self.size-1) or self.size>1<<self.spins:raise ValueError('2..60 spins and power-of-two MPI size <= 2**spins required')
            self.local_bits=self.spins-(self.size.bit_length()-1);self.nlocal=1<<self.local_bits;self.start=self.rank*self.nlocal;self.tile=min(self.tile,self.nlocal)
            if 16*(8*self.nlocal+8*self.tile)>self.cap:raise MemoryError('spin chain workspace cap')
            self.diag=xp.empty(self.nlocal,dtype=xp.float64)
            for lo in range(0,self.nlocal,self.tile):
                hi=min(lo+self.tile,self.nlocal);i=xp.arange(self.start+lo,self.start+hi,dtype=xp.int64);v=xp.zeros(hi-lo,dtype=xp.float64)
                for b in range(self.spins if self.periodic else self.spins-1):
                    diff=((i>>b)^(i>>((b+1)%self.spins)))&1;v+=self.J*(2*diff-1)
                self.diag[lo:hi]=v
            if not bool(xp.all(xp.isfinite(self.diag)).item()):raise ArithmeticError('nonfinite spin diagonal')
            return self.spins,self.J,self.g,self.periodic,backend,self.tile,self.cap
        _same(comm,_collective(comm,setup))
    def __call__(self,state):
        xp,np=self.xp,self.np
        def prep():
            raw=xp.asarray(state);single=raw.ndim==1;x=raw[:,None] if single else raw
            if x.ndim!=2 or x.shape[0]!=self.nlocal or x.shape[1]<1:raise ValueError('local spin vector/block shape')
            k=x.shape[1]
            if 16*(8*self.nlocal*k+8*self.tile*k+self.nlocal)>self.cap:raise MemoryError('spin block workspace cap')
            x=_numeric(xp,x,xp.complex128 if xp.iscomplexobj(x) else xp.float64)
            return x,single,k,str(x.dtype)
        x,single,k,dtype=_collective(self.comm,prep);_same(self.comm,(single,k,dtype))
        y=self.diag[:,None]*x
        if self.g:
            for b in range(self.local_bits):
                for lo in range(0,self.nlocal,self.tile):
                    hi=min(lo+self.tile,self.nlocal);ix=xp.arange(lo,hi,dtype=xp.int64)^(1<<b);y[lo:hi]-=self.g*x[ix]
            if self.local_bits<self.spins:
                send=np.ascontiguousarray(_host(x,xp,np));recv=np.empty_like(send)
                for b in range(self.local_bits,self.spins):
                    peer=self.rank^(1<<(b-self.local_bits))
                    self.comm.Sendrecv(send,dest=peer,sendtag=711,recvbuf=recv,source=peer,recvtag=711)
                    y-=self.g*xp.asarray(recv)
                    # Do not overwrite host receive storage while an asynchronous
                    # device copy from it is pending.
                    if xp is not np:xp.cuda.get_current_stream().synchronize()
        def check():
            if not bool(xp.all(xp.isfinite(y)).item()):raise ArithmeticError('nonfinite spin action')
            return y[:,0] if single else y
        return _collective(self.comm,check)


def hydrogenic_radial_dev(points,spacing,*,nuclear_charge=1,angular_momentum=0,mass=1,hbar=1,coulomb=1,bits=128,max_points=100000):
    """Radial reduced u=rR on r_i=i*dr, u(0)=u((N+1)dr)=0.
    H=-hbar²/(2m)d²/dr² + hbar²*l(l+1)/(2mr²)-Z*coulomb/r.
    Reuses Stage71F sparse stencil; no radial box or discretization certificate.
    """
    n=index(points);l=index(angular_momentum);z=_positive(nuclear_charge);d=_positive(spacing);m=_positive(mass);hb=_positive(hbar);c=_positive(coulomb)
    if not 1<=n<=_cap(max_points) or l<0:raise ValueError('invalid radial grid or angular momentum')
    V=[hb*hb*l*(l+1)/(2*m*(i*d)**2)-z*c/(i*d) for i in range(1,n+1)]
    return schrodinger_dirichlet_1d_dev(V,d,mass=m,hbar=hb,bits=bits,max_points=max_points)


def hydrogenic_energy_dev(principal,*,nuclear_charge=1,mass=1,hbar=1,coulomb=1,bits=128):
    """Exact nonrelativistic point-Coulomb infinite-domain bound-state energy."""
    n=index(principal);z=_positive(nuclear_charge);m=_positive(mass);hb=_positive(hbar);c=_positive(coulomb)
    if n<1:raise ValueError('positive principal quantum number')
    return Interval.point(-m*(z*c)**2/(2*hb**2*n*n),bits)


def verify_sparse_quantum_cn_dev(H,initial,candidate,*,step,hbar=1,max_nnz=1000000):
    """Independent sparse CN residual + time error for shared symmetric real H.
    Mirrored interval entries must describe the SAME real parameter; symmetry
    of each physical realization is a caller contract, not inferred from boxes.
    Bounds finite-dimensional exact evolution only, CPU, O(n+nnz) storage/work
    except binary-search symmetry audit. Does not certify solver runtime.
    """
    if not isinstance(H,RealIntervalCSR) or max(H.n,len(H.data))>_cap(max_nnz):raise ValueError('CSR type/entry cap')
    n,b=H.n,H.bits;h=Q(step);hb=_positive(hbar);a=h/(2*hb)
    x=_vec(initial,b,n);y=_vec(candidate,b,n);z=tuple(u+v for u,v in zip(x,y));zero=Interval.point(0,b)
    r=[];hn=Q(0)
    for i in range(n):
        rownorm=Q(0);s=ComplexBall.point(0,0,b)
        for k in H.row(i):
            j=H.indices[k];v=H.data[k];k2=bisect_left(H.indices,i,H.indptr[j],H.indptr[j+1])
            if k2==H.indptr[j+1] or H.indices[k2]!=i or H.data[k2]!=v:raise ValueError('symmetric CSR interval pattern required')
            rownorm+=v.magnitude;s=s+ComplexBall(v,zero)*z[j]
        hn=max(hn,rownorm);r.append(x[i]-y[i]-ComplexBall.point(0,a,b)*s)
    err=_norm2_upper(r,b);xn=_norm2_upper(x,b);te=min(Q(2),(abs(h)*hn/hb)**3/12)*xn;total=err+te
    out=tuple(ComplexBall.bounds(v.real.lower-total,v.real.upper+total,v.imag.lower-total,v.imag.upper+total,b) for v in y)
    return QuantumStepProofDEVResult(err,err,te,total,hn,out)


class KrausLindbladDEV:
    """First-order dissipative map, unitary coherent half steps. In exact math
    K0=sqrt(I-h sum L^H L), K_j=sqrt(h)L_j, h||sum L^H L||<=1.
    FP64 candidate only, no clipping or trace renormalization. Static H/jumps.
    CPU/GPU; dense small-system density matrices and bounded jump storage.
    """
    status='DEV_KRAUS_LINDBLAD_PENDING'
    verification_certified=False
    def __init__(self,H,jumps,*,step,hbar=1,backend='cpu',gpu_device=None,max_dimension=256,max_jumps=32,max_workspace_bytes=256*1024**2):
        self.np,self.xp=_backend(backend,gpu_device);xp=self.xp
        h=_scalar(step,True);hb=_scalar(hbar,True);cap=_cap(max_workspace_bytes);jcap=_cap(max_jumps)
        A=_numeric(xp,H,xp.complex128);n=A.shape[0] if A.ndim==2 else 0
        if not 1<=n<=_cap(max_dimension) or A.shape!=(n,n) or not bool(xp.array_equal(A,A.conj().T)):raise ValueError('small Hermitian H required')
        if 16*n*n*(jcap+24)>cap:raise MemoryError('dense Kraus workspace admission cap')
        self.n=n;self.jumps=[];S=xp.zeros((n,n),dtype=xp.complex128)
        for i,L in enumerate(islice(jumps,jcap+1)):
            if i==jcap:raise ValueError('jump cap exceeded')
            L=_numeric(xp,L,xp.complex128)
            if L.shape!=(n,n):raise ValueError('jump shape')
            K=(h**.5)*L;self.jumps.append(K);S+=K.conj().T@K
        S=(S+S.conj().T)*.5
        if not bool(xp.all(xp.isfinite(S)).item()):raise ArithmeticError('nonfinite jump Gram')
        # Strict conservative candidate margin avoids marginal square-root failures.
        if float(xp.max(xp.sum(abs(S),axis=1)).item())>=1:raise ValueError('reduce step: jump Gram row bound must be < 1')
        d,v=xp.linalg.eigh(xp.eye(n,dtype=xp.complex128)-S)
        if not bool(xp.all(xp.isfinite(d)&(d>0)).item()):raise ArithmeticError('nonpositive Kraus square root')
        self.K0=(v*xp.sqrt(d)[None,:])@v.conj().T
        d,v=xp.linalg.eigh(A);phase=-h*d/(2*hb)
        if not bool(xp.all(xp.isfinite(phase)).item()):raise ArithmeticError('nonfinite coherent phase')
        self.U=(v*xp.exp(1j*phase)[None,:])@v.conj().T
        if not bool(xp.all(xp.isfinite(self.K0)).item()) or not bool(xp.all(xp.isfinite(self.U)).item()):raise ArithmeticError('nonfinite Kraus setup')
        self.Uh=self.U.conj().T;self.K0h=self.K0.conj().T
    def step(self,rho):
        xp=self.xp;r=_numeric(xp,rho,xp.complex128)
        if r.shape!=(self.n,self.n):raise ValueError('density shape')
        r=self.U@r@self.Uh;y=self.K0@r@self.K0h
        for K in self.jumps:y+=K@r@K.conj().T
        y=self.U@y@self.Uh
        if not bool(xp.all(xp.isfinite(y)).item()):raise ArithmeticError('nonfinite density update')
        return y


def kraus_completeness_bound_dev(operators,*,max_entries=65536,max_operators=64):
    """CPU interval norm bound ||sum K^H K-I||_2 <= ||.||_inf for Hermitian
    effect. For PSD trace-one rho, this bounds absolute trace drift of the
    represented Kraus map, not FP64 GEMM error or continuous-time error.
    Each represented map is CP structurally, exact TP only if defect is zero.
    """
    limit=_cap(max_operators);cap=_cap(max_entries);S=None;n=b=None
    for i,K in enumerate(islice(operators,limit+1)):
        if i==limit or not isinstance(K,Matrix) or K.nrows!=K.ncols:raise ValueError('Kraus cap/type/shape')
        if S is None:
            n,b=K.nrows,K.bits
            if n*n>cap:raise MemoryError('Kraus proof entry cap')
            S=Matrix.identity(n,bits=b,complex_=True)*(-1)
        if K.nrows!=n or K.bits!=b:raise ValueError('Kraus shape/precision mismatch')
        K=_complex_matrix(K);S=S+K.conjugate_transpose()@K
    if S is None:raise ValueError('nonempty Kraus family required')
    return S.norm_inf_upper()


class RadialHydrogenHamiltonianDEV:
    """Matrix-free radial Coulomb finite difference on interior uniform grid.
    CPU/GPU and MPI contiguous radial slabs. Two endpoint exchanges per block;
    zero boundary values at origin/outer box. Same finite-grid Hamiltonian
    as hydrogenic_radial_dev (up to FP64 rounding), no continuum certificate.
    """
    status='DEV_RADIAL_HYDROGEN_PENDING'
    verification_certified=False
    def __init__(self,points,spacing,*,nuclear_charge=1,angular_momentum=0,mass=1,hbar=1,coulomb=1,backend='cpu',comm=None,gpu_device=None,max_workspace_bytes=256*1024**2):
        self.comm=comm;self.rank=0 if comm is None else comm.Get_rank();self.size=1 if comm is None else comm.Get_size()
        def setup():
            self.np,self.xp=_backend(backend,gpu_device);xp=self.xp
            n,l=index(points),index(angular_momentum);d,z,m,hb,c=(_scalar(v,True) for v in (spacing,nuclear_charge,mass,hbar,coulomb));self.cap=_cap(max_workspace_bytes)
            if not self.size<=n<=2**52 or l<0:raise ValueError('nonempty radial slabs and nonnegative angular momentum required')
            lo,hi=_parts(n,self.size)[self.rank];self.nlocal=hi-lo
            if 16*(8*self.nlocal+32)>self.cap:raise MemoryError('radial workspace cap')
            r=d*xp.arange(lo+1,hi+1,dtype=xp.float64);self.k=hb**2/(2*m*d*d)
            self.diag=2*self.k+hb**2*l*(l+1)/(2*m*r*r)-z*c/r
            if not isfinite(self.k) or self.k<=0 or not bool(xp.all(xp.isfinite(self.diag)).item()):raise ArithmeticError('invalid radial operator')
            return n,l,d,z,m,hb,c,backend,self.cap
        _same(comm,_collective(comm,setup))
    def __call__(self,state):
        xp,np=self.xp,self.np
        def prep():
            raw=xp.asarray(state);single=raw.ndim==1;x=raw[:,None] if single else raw
            if x.ndim!=2 or x.shape[0]!=self.nlocal or x.shape[1]<1:raise ValueError('local radial vector/block shape')
            k=x.shape[1]
            if 16*(8*self.nlocal*k+8*k+self.nlocal)>self.cap:raise MemoryError('radial block workspace cap')
            x=_numeric(xp,x,xp.complex128 if xp.iscomplexobj(x) else xp.float64)
            return x,single,k,str(x.dtype)
        x,single,k,dtype=_collective(self.comm,prep);_same(self.comm,(single,k,dtype));y=self.diag[:,None]*x
        y[1:]-=self.k*x[:-1];y[:-1]-=self.k*x[1:]
        if self.size>1:
            from mpi4py import MPI
            left=self.rank-1 if self.rank else MPI.PROC_NULL;right=self.rank+1 if self.rank+1<self.size else MPI.PROC_NULL
            a=np.zeros(k,dtype=dtype);b=np.zeros_like(a)
            self.comm.Sendrecv(np.ascontiguousarray(_host(x[-1],xp,np)),dest=right,sendtag=712,recvbuf=a,source=left,recvtag=712)
            self.comm.Sendrecv(np.ascontiguousarray(_host(x[0],xp,np)),dest=left,sendtag=713,recvbuf=b,source=right,recvtag=713)
            y[0]-=self.k*xp.asarray(a);y[-1]-=self.k*xp.asarray(b)
        def check():
            if not bool(xp.all(xp.isfinite(y)).item()):raise ArithmeticError('nonfinite radial action')
            return y[:,0] if single else y
        return _collective(self.comm,check)
