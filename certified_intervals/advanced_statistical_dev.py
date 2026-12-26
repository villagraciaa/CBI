"""Stage71K: bounded statistical sampling and conditional infinite-spectrum proof.
FP64 candidates are not interval-certified samples or mixing certificates.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as Q
from math import isfinite, expm1
from operator import index
from .core import Interval
from .quantum_primitives_dev import _q, _iv
from .statistical_physics_dev import _positive_int, _bounded, _exp_negative
from .hamiltonian_md_dev import _backend, _host
from .mhd_ct_dev import _all


def _collective(comm, error):
    errors=_all(comm,error)
    if any(e is not None for e in errors):
        raise ValueError('collective statistical rejection: '+next(e for e in errors if e is not None))


def _matching(comm, controls):
    if any(x!=controls for x in _all(comm,controls)):
        raise ValueError('inconsistent MPI controls')


def _sum(comm,a):
    import numpy as np
    a=np.ascontiguousarray(a)
    if comm is None:return a
    out=np.empty_like(a);comm.Allreduce(a,out);return out


def _seed(seed,comm):
    # Distinct seeds for rank indices below 2**32, no claim of statistical independence.
    seed=index(seed);rank=0 if comm is None else comm.Get_rank()
    if not 0<=seed<2**32 or not 0<=rank<2**32:raise ValueError('32-bit seed/rank required')
    return (seed+rank*0x9e3779b9)%2**32


@dataclass(frozen=True,slots=True)
class PartitionTailDEVResult:
    log_partition: Interval
    helmholtz: Interval
    omitted_probability: Interval
    shifted_tail_upper: Q
    ratio_upper: Q
    shift: Q
    prefix_levels: int
    status: str='DEV_PARTITION_TAIL_PENDING'
    verification_certified: bool=False


def partition_tail_dev(energies,temperature,*,first_omitted_lower,energy_gap,
                       degeneracy_scale=1,degeneracy_degree=0,degeneracies=None,
                       boltzmann=1,bits=128,max_states=100000):
    """Prefix n=0..N-1, tail n=N+j: E>=L+j*gap, g<=G*(n+1)**d.
    User must establish complete enumeration and these uniform tail assumptions.
    No spectral oracle or moment-tail certificate. Strict ratio bound required.
    """
    bits=_positive_int(bits);cap=_positive_int(max_states);d=index(degeneracy_degree)
    if bits>4096 or not 0<=d<=64:raise ValueError('precision/degree cap')
    E=tuple(_iv(x,bits) for x in _bounded(energies,cap));N=len(E)
    g=(1,)*N if degeneracies is None else tuple(_positive_int(x) for x in _bounded(degeneracies,N))
    if len(g)!=N or any(x.bit_length()>4096 for x in g):raise ValueError('invalid degeneracies')
    T,k,L,gap,G=map(_q,(temperature,boltzmann,first_omitted_lower,energy_gap,degeneracy_scale))
    if min(T,k,gap,G)<=0 or G.numerator.bit_length()>4096 or G.denominator.bit_length()>4096:
        raise ValueError('positive controls/scale cap required')
    tau=T*k;c=min(L,min(e.lower for e in E));lo=Q(0);hi=Q(0)
    for e,m in zip(E,g):
        w=_exp_negative((e.lower-c)/tau,(e.upper-c)/tau,bits)
        lo+=m*w.lower;hi+=m*w.upper
    if lo<=0:raise ArithmeticError('prefix lower unresolved; raise precision or improve shift')
    r=_exp_negative(gap/tau,gap/tau,bits).upper*Q(N+2,N+1)**d
    if r>=1:raise ArithmeticError('tail ratio not below one; extend prefix or improve envelope')
    u=G*(N+1)**d*_exp_negative((L-c)/tau,(L-c)/tau,bits).upper/(1-r)
    Z=Interval.bounds(lo,hi+u,bits)
    if Z.lo<=0:raise ArithmeticError('partition lower unresolved on grid')
    lz=Z.log();logZ=lz-Interval.point(c/tau,bits)
    F=Interval.bounds(c-tau*lz.upper,c-tau*lz.lower,bits)
    return PartitionTailDEVResult(logZ,F,Interval.bounds(0,u/(lo+u),bits),u,r,c,N)


@dataclass(frozen=True,slots=True)
class HMCSamplingDEVResult:
    beta: tuple
    mean_potential: object
    hmc_acceptance: object
    swap_acceptance: object
    samples_per_beta: int
    final_positions: object
    status: str='DEV_HMC_UNCERTIFIED'
    verification_certified: bool=False


def sample_hmc_replica_dev(potential,gradient,positions,beta,*,step=0.1,leapfrog_steps=8,
                           sweeps=1000,burnin=100,thin=1,exchange=True,seed=0,
                           backend='cpu',gpu_device=None,comm=None,
                           max_workspace_bytes=256*1024**2,max_coordinate_updates=100_000_000):
    """Local (ladders,temperatures,dimension) real array, positive ascending beta.
    Callbacks take flattened (batch,dimension); energy (batch,), gradient same shape.
    Pure deterministic local callbacks, no mutation of inputs, no collective calls.
    Returned energy and gradient buffers must not overwrite one another. Unit kinetic mass.
    MPI shards whole independent ladders; no state gather, only final reductions.
    Memory cap excludes original inputs, callbacks, allocator and MPI internals.
    """
    import numpy as np
    err=None
    try:
        xp=_backend(backend,gpu_device);s=_seed(seed,comm)
        L,sweeps,thin=map(_positive_int,(leapfrog_steps,sweeps,thin));burnin=index(burnin)
        h=float(step);bet=tuple(float(x) for x in _bounded(beta,4096));nt=len(bet)
        if not isfinite(h) or h<=0 or not 0<=burnin<sweeps or any(not isfinite(x) or x<=0 for x in bet) or any(a>=b for a,b in zip(bet,bet[1:])):
            raise ValueError('invalid sampler controls')
        sh=getattr(positions,'shape',None)
        if sh is None or len(sh)!=3 or min(sh)<=0 or sh[1]!=nt:raise ValueError('positions must be a nonempty shaped local array')
        nl,_,d=map(index,sh);nc=nl*nt*d
        if 8*(32*nc+64*nl*nt+64*nt)>_positive_int(max_workspace_bytes) or nc*L*sweeps>_positive_int(max_coordinate_updates):
            raise ValueError('local sampler resource cap')
        a=xp.asarray(positions)
        if xp.iscomplexobj(a):raise ValueError('real positions required')
        q=xp.array(a,dtype=xp.float64,copy=True)
        if not bool(xp.isfinite(q).all().item()):raise ValueError('nonfinite positions')
        b=xp.asarray(bet)[None,:];rng=xp.random.RandomState(s)
        controls=(bet,d,L,sweeps,burnin,thin,h,bool(exchange),backend,index(seed))
    except Exception as exc:err=str(exc)
    _collective(comm,err);_matching(comm,controls)
    if sum(_all(comm,nl*sweeps))>2**53:raise ValueError('global exact counter cap')
    def evaluate(x):
        z=x.reshape(nl*nt,d);u=xp.asarray(potential(z));g=xp.asarray(gradient(z))
        if u.shape!=(nl*nt,) or g.shape!=z.shape or xp.iscomplexobj(u) or xp.iscomplexobj(g):raise ValueError('callback shape/real contract')
        u=u.astype(xp.float64,copy=False).reshape(nl,nt);g=g.astype(xp.float64,copy=False).reshape(q.shape)
        return u,g
    err=None
    try:
        U,G=evaluate(q);U=U.copy();G=G.copy()
        if not bool((xp.isfinite(U).all()&xp.isfinite(G).all()).item()):raise ValueError('nonfinite initial callback')
        total=xp.zeros(nt);accepted=xp.zeros(nt,dtype=xp.int64)
        swaps=xp.zeros(nt-1,dtype=xp.int64);attempts=xp.zeros(nt-1,dtype=xp.int64);count=0
        for i in range(sweeps):
            p=rng.standard_normal(q.shape);oldK=0.5*xp.sum(p*p,axis=-1);z=q.copy()
            p-=0.5*h*b[...,None]*G
            good=xp.asarray(True)
            for j in range(L):
                z+=h*p;V,D=evaluate(z)
                good=good & xp.isfinite(z).all() & xp.isfinite(V).all() & xp.isfinite(D).all()
                p-=(0.5 if j==L-1 else 1.)*h*b[...,None]*D
            delta=b*(U-V)+oldK-0.5*xp.sum(p*p,axis=-1)
            if not bool((good & xp.isfinite(delta).all()).item()):raise ValueError('nonfinite trajectory or Hamiltonian difference')
            take=rng.random_sample((nl,nt))<xp.exp(xp.minimum(delta,0))
            q=xp.where(take[...,None],z,q);G=xp.where(take[...,None],D,G);U=xp.where(take,V,U)
            accepted+=xp.sum(take,axis=0,dtype=xp.int64)
            if exchange and nt>1:
                # Alternating disjoint neighbor matchings; for two temperatures always exchange.
                start=0 if nt==2 else i%2
                left=slice(start,nt-1,2);right=slice(start+1,nt,2)
                if start<nt-1:
                    delta=(b[:,left]-b[:,right])*(U[:,left]-U[:,right])
                    if not bool(xp.isfinite(delta).all().item()):raise ValueError('nonfinite swap ratio')
                    take=rng.random_sample(delta.shape)<xp.exp(xp.minimum(delta,0))
                    for arr in (q,G,U):
                        x,y=arr[:,left].copy(),arr[:,right].copy();m=take[...,None] if arr.ndim==3 else take
                        arr[:,left]=xp.where(m,y,x);arr[:,right]=xp.where(m,x,y)
                    swaps[left]+=xp.sum(take,axis=0,dtype=xp.int64);attempts[left]+=nl
            if i>=burnin and (i-burnin)%thin==0:
                total+=xp.sum(U,axis=0);count+=nl
        stats=np.concatenate([np.asarray(_host(total,xp)),np.asarray(_host(accepted,xp),dtype=float),np.asarray(_host(swaps,xp),dtype=float),np.asarray(_host(attempts,xp),dtype=float),[count,nl*sweeps]])
        if not np.isfinite(stats).all():raise ValueError('nonfinite accumulated statistic')
    except Exception as exc:err=str(exc)
    _collective(comm,err);stats=_sum(comm,stats)
    if not np.isfinite(stats).all():raise ArithmeticError('nonfinite global statistic')
    a=stats[2*nt:3*nt-1];bcount=stats[3*nt-1:4*nt-2]
    rate=np.divide(a,bcount,out=np.full_like(a,np.nan),where=bcount>0)
    return HMCSamplingDEVResult(bet,stats[:nt]/stats[-2],stats[nt:2*nt]/stats[-1],rate,int(stats[-2]),q)


@dataclass(frozen=True,slots=True)
class WolffSamplingDEVResult:
    mean_energy_per_spin: float
    mean_magnetization_per_spin: float
    mean_cluster_size: float
    samples: int
    final_spins: object
    status: str='DEV_WOLFF_UNCERTIFIED'
    verification_certified: bool=False


def sample_ising_wolff_dev(spins,J,temperature,*,boltzmann=1,steps=1000,burnin=100,thin=1,seed=0,
                          comm=None,max_workspace_bytes=256*1024**2,max_spin_visits=100_000_000):
    """CPU/MPI local chains of 2D periodic ferromagnetic zero-field Ising.
    Each step flips one cluster per chain. Mark visited by flipping on insertion.
    Irregular cluster traversal intentionally CPU; no GPU kernel claim.
    """
    import numpy as np
    err=None
    try:
        steps,thin=map(_positive_int,(steps,thin));burnin=index(burnin);J,T,k=map(float,(J,temperature,boltzmann));s=_seed(seed,comm)
        if not 0<=burnin<steps or not all(isfinite(v) and v>0 for v in (J,T,k,T*k)) or not isfinite(2*J/(T*k)):
            raise ValueError('positive ferromagnetic J,T,k and valid controls required')
        sh=getattr(spins,'shape',None)
        if sh is None or len(sh)!=3 or sh[0]<=0 or min(sh[1:])<3:raise ValueError('local shape chains,nx,ny, each spatial extent >=3')
        nc,nx,ny=map(index,sh);n=nx*ny
        if 16*nc*n+16*n>_positive_int(max_workspace_bytes) or nc*n*steps>_positive_int(max_spin_visits):raise ValueError('local Wolff resource cap')
        a=np.asarray(spins)
        if np.iscomplexobj(a) or not np.all((a==1)|(a==-1)):raise ValueError('spins must be +/-1')
        z=a.astype(np.int8,copy=True);stack=np.empty(n,dtype=np.int64);rng=np.random.default_rng(s)
        prob=-expm1(-2*J/(T*k));controls=(nx,ny,J,T,k,steps,burnin,thin,index(seed))
    except Exception as exc:err=str(exc)
    _collective(comm,err);_matching(comm,controls)
    if sum(_all(comm,nc*n*steps))>2**53:raise ValueError('global exact counter cap')
    err=None
    try:
        E=M=clusters=0.;count=0
        for i in range(steps):
            for row in z:
                root=int(rng.integers(n));x,y=divmod(root,ny);sign=row[x,y];row[x,y]=-sign
                stack[0]=root;head=0;end=1
                while head<end:
                    x,y=divmod(int(stack[head]),ny);head+=1
                    for a,b in (((x-1)%nx,y),((x+1)%nx,y),(x,(y-1)%ny),(x,(y+1)%ny)):
                        if row[a,b]==sign and rng.random()<prob:
                            row[a,b]=-sign;stack[end]=a*ny+b;end+=1
                clusters+=end
            if i>=burnin and (i-burnin)%thin==0:
                E-=J*float(np.sum(z*np.roll(z,-1,axis=1),dtype=np.int64)+np.sum(z*np.roll(z,-1,axis=2),dtype=np.int64))/n
                M+=float(np.sum(z,dtype=np.int64))/n;count+=nc
        stats=np.array([E,M,clusters,count,nc*steps],dtype=float)
        if not np.isfinite(stats).all():raise ValueError('nonfinite Wolff statistic')
    except Exception as exc:err=str(exc)
    _collective(comm,err);stats=_sum(comm,stats)
    if not np.isfinite(stats).all():raise ArithmeticError('nonfinite global statistic')
    return WolffSamplingDEVResult(float(stats[0]/stats[3]),float(stats[1]/stats[3]),float(stats[2]/stats[4]),int(stats[3]),z)
