"""Stage71J bounded thermodynamics and periodic implicit conduction. DEV only.
Consistent physical units; independent proof concerns the discrete equation.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as Q
from bisect import bisect_left, bisect_right
from math import prod, isfinite
from operator import index
from .core import Interval
from .physics_extensions_dev import _bounded, _positive, _dense_csr
from .statistical_physics_dev import _positive_divide
from .sparse_solvers_dev import _iv
from .distributed_proofs_dev import distributed_sparse_krawczyk_dev
from .periodic_fft_dev import PeriodicFFTDEV, _parts
from .advanced_quantum_dev import _collective, _same, _scalar
from .quantum_dynamics_dev import _cap, _numeric
from .interpolation_dev import _query


class RegularSolutionDEV:
    """G=sum n_i mu0_i+RT sum n_i log(y_i p/p0)+N*y^T W*y/2.
    Symmetric constant W in molar energy units; positive amounts only.
    Point symmetric W, interval standard chemical potentials allowed.
    No global phase stability claim for nonconvex mixtures.
    """
    def __init__(self,standard_mu,interaction,*,gas_constant=1,reference_pressure=1,bits=128,max_species=128):
        self.bits=index(bits);self.mu=tuple(_iv(x,self.bits) for x in _bounded(standard_mu,max_species));self.n=len(self.mu)
        w=tuple(tuple(Q(x) for x in _bounded(row,self.n)) for row in _bounded(interaction,self.n))
        if len(w)!=self.n or any(len(row)!=self.n for row in w) or any(w[i][j]!=w[j][i] for i in range(self.n) for j in range(i)):raise ValueError('symmetric point interaction matrix required')
        self.W=tuple(tuple(_iv(x,self.bits) for x in row) for row in w)
        self.R=_positive(gas_constant,self.bits);self.p0=_positive(reference_pressure,self.bits)
    def _state(self,amounts,T,p):
        b=self.bits;n=tuple(_positive(x,b) for x in _bounded(amounts,self.n));z=Interval.point(0,b)
        if len(n)!=self.n:raise ValueError('species count mismatch')
        N=sum(n,z);y=tuple(_positive_divide(v,N) for v in n);RT=self.R*_positive(T,b);pr=_positive(p,b)/self.p0
        wy=tuple(sum((a*v for a,v in zip(row,y)),z) for row in self.W);ex=sum((a*v for a,v in zip(wy,y)),z)/2
        mu=tuple(a+RT*(v*pr).log()+w-ex for a,v,w in zip(self.mu,y,wy))
        return n,N,y,RT,mu
    def chemical_potentials(self,amounts,T,p):return self._state(amounts,T,p)[-1]
    def gibbs(self,amounts,T,p):
        n,_,_,_,mu=self._state(amounts,T,p)
        return sum((a*v for a,v in zip(n,mu)),Interval.point(0,self.bits))


def verify_reaction_system_dev(model,amounts,stoichiometry,T,p,box,preconditioner,*,max_reactions=16):
    """Local affinity root in reaction-extent box. Rows of stoichiometry are reactions.
    Exact point n0, nu, T,p; fixed model; caller supplies point dyadic inverse.
    Krawczyk flags pending runtime certification; no global minimum assertion.
    """
    if not isinstance(model,RegularSolutionDEV):raise TypeError('RegularSolutionDEV required')
    b=model.bits;zero=Interval.point(0,b);n0=tuple(Q(x) for x in _bounded(amounts,model.n));X=tuple(_iv(x,b) for x in _bounded(box,max_reactions));m=len(X)
    nu=tuple(tuple(Q(v) for v in _bounded(row,model.n)) for row in _bounded(stoichiometry,m))
    if len(n0)!=model.n or len(nu)!=m or any(len(row)!=model.n for row in nu) or any(x.lo>=x.hi for x in X):raise ValueError('invalid extent shape')
    if Q(T)<=0 or Q(p)<=0:raise ValueError('positive point T,p required')
    def state(x):
        n=tuple(_iv(n0[i],b)+sum((x[k]*nu[k][i] for k in range(m)),zero) for i in range(model.n))
        return model._state(n,T,p)
    mid=tuple(Interval((x.lo+x.hi)//2,(x.lo+x.hi)//2,b) for x in X)
    mu=state(mid)[-1];F=tuple(sum((a*v for a,v in zip(row,mu)),zero) for row in nu)
    n,N,y,RT,_=state(X);s=tuple(sum(row,Q(0)) for row in nu)
    d=tuple(tuple(_iv(v,b)-si*yi for v,yi in zip(row,y)) for row,si in zip(nu,s))
    wd=tuple(tuple(sum((a*v for a,v in zip(row,di)),zero) for row in model.W) for di in d)
    J=tuple(tuple(RT*(sum((_iv(nu[i][k]*nu[j][k],b)/n[k] for k in range(model.n)),zero)-_iv(s[i]*s[j],b)/N)+sum((a*v for a,v in zip(d[i],wd[j])),zero)/N for j in range(m)) for i in range(m))
    R=tuple(tuple(_iv(v,b) for v in _bounded(row,m)) for row in _bounded(preconditioner,m))
    return distributed_sparse_krawczyk_dev(_dense_csr(R,b),_dense_csr(J,b),F,X,max_row_nnz=m,max_row_products=m*m)


class TabulatedEOSDEV:
    """Bounded rectangular T,v table of one scalar property. Bilinear enclosure.
    Optional supplied uniform pure second derivative bounds give physical interpolation error.
    No extrapolation, automatic consistency or derivative reconstruction.
    """
    def __init__(self,temperatures,volumes,values,*,bits=128,max_entries=65536):
        cap=_cap(max_entries);self.bits=index(bits);self.T=tuple(Q(x) for x in _bounded(temperatures,cap));self.V=tuple(Q(x) for x in _bounded(volumes,cap))
        if min(len(self.T),len(self.V))<2 or len(self.T)*len(self.V)>cap or min(self.T[0],self.V[0])<=0 or any(a>=b for axis in (self.T,self.V) for a,b in zip(axis,axis[1:])):raise ValueError('invalid bounded positive rectangular axes')
        self.data=tuple(tuple(_iv(v,self.bits) for v in _bounded(row,len(self.V))) for row in _bounded(values,len(self.T)))
        if len(self.data)!=len(self.T) or any(len(row)!=len(self.V) for row in self.data):raise ValueError('table shape mismatch')
    def evaluate(self,T,v,*,derivative_bounds=None,max_cells=4096):
        bits=self.bits;tl,tu=_query(T,bits,self.T[0],self.T[-1]);vl,vu=_query(v,bits,self.V[0],self.V[-1]);cap=_cap(max_cells)
        def cells(axis,l,u):return range(max(0,min(len(axis)-2,bisect_right(axis,l)-1)),min(len(axis)-2,bisect_left(axis,u))+1)
        I,J=cells(self.T,tl,tu),cells(self.V,vl,vu)
        if len(I)*len(J)>cap:raise MemoryError('table query cell cap')
        D=None if derivative_bounds is None else tuple(Q(a) for a in _bounded(derivative_bounds,2))
        if D is not None and (len(D)!=2 or min(D)<0):raise ValueError('two nonnegative derivative bounds required')
        out=None
        for i in I:
            for j in J:
                a,c=self.T[i:i+2];d,e=self.V[j:j+2];ht=c-a;hv=e-d
                l,u=max(tl,a),min(tu,c);r,s=max(vl,d),min(vu,e)
                if l>u or r>s:continue
                # Bilinear extrema on subrectangle occur at its corners; weights nonnegative.
                corners=[]
                for T0 in (l,u):
                    for V0 in (r,s):
                        f=(T0-a)/ht;g=(V0-d)/hv;w=((1-f)*(1-g),(1-f)*g,f*(1-g),f*g);z=(self.data[i][j],self.data[i][j+1],self.data[i+1][j],self.data[i+1][j+1]);corners.append((sum((q*v.lower for q,v in zip(w,z)),Q(0)),sum((q*v.upper for q,v in zip(w,z)),Q(0))))
                err=Q(0) if D is None else (D[0]*ht**2+D[1]*hv**2)/8
                a=Interval.bounds(min(q[0] for q in corners)-err,max(q[1] for q in corners)+err,bits);out=a if out is None else out.hull(a)
        if out is None:raise ArithmeticError('empty table intersection')
        return out


class PeriodicHeatDEV:
    """C(x) T_t = sum k_j d_j² T + source. Positive stationary capacity,
    constant positive directional conductivity, periodic uniform grid.
    Backward Euler with cached FFT inverse/preconditioner, host-staged MPI.
    Candidate only; output local host array in inherited result.
    """
    status='DEV_PERIODIC_HEAT_PENDING';verification_certified=False
    def __init__(self,shape,*,spacing,conductivity,capacity,step,backend='cpu',comm=None,gpu_device=None,max_workspace_bytes=256*1024**2):
        self.comm=comm;rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
        def controls():
            shape0=tuple(map(index,shape));dx=tuple(_scalar(x,True) for x in spacing);k=tuple(_scalar(x,True) for x in conductivity);h=_scalar(step,True);cap=_cap(max_workspace_bytes)
            if not 1<=len(shape0)<=3 or len(dx)!=len(shape0) or len(k)!=len(dx) or min(shape0)<2 or P>min(shape0[0],prod(shape0[1:])):raise ValueError('invalid grid or slab/column count')
            n=shape0[0];c=prod(shape0[1:]);lo,hi=_parts(n,P)[rank];a=(hi-lo)*c;lo,hi=_parts(c,P)[rank];b=n*(hi-lo)
            self.workspace_estimate=16*(16*a+12*b+4*(n+hi-lo)+32)
            if self.workspace_estimate>cap:raise MemoryError('heat workspace admission cap')
            w=tuple(h*ki/(di*di) for ki,di in zip(k,dx))
            if any(not isfinite(v) or v<=0 for v in w):raise ValueError('conductivity/time coefficient outside FP64')
            return shape0,dx,k,h,backend,cap,w
        sig=_collective(comm,controls);_same(comm,sig);self.shape,_,_,self.h,_,_,w=sig
        # Reuse existing backend to select device, then build FFT once after capacity admission.
        from .multigrid_dev import _backend
        def local():
            np,xp=_backend(backend,gpu_device);lo,hi=_parts(self.shape[0],P)[rank];sh=(hi-lo,)+self.shape[1:]
            if getattr(capacity,'ndim',None)==0 or isinstance(capacity,(int,float,Q,str)):
                C=xp.full(sh,_scalar(capacity,True),dtype=xp.float64)
            else:C=_numeric(xp,capacity,xp.float64,real=True).copy()
            if C.shape!=sh or not bool(xp.all(xp.isfinite(C)&(C>0)).item()):raise ValueError('positive local capacity required')
            return C,float(xp.min(C).item()),float(xp.max(C).item())
        self.C,l,u=_collective(comm,local);bounds=[(l,u)] if comm is None else comm.allgather((l,u));lo=min(x[0] for x in bounds);hi=max(x[1] for x in bounds)
        self.constant=lo==hi;shift=lo if self.constant else lo/2+hi/2
        self.fft=PeriodicFFTDEV(self.shape,weights=w,shift=shift,backend=backend,comm=comm,gpu_device=gpu_device)
    def step(self,temperature,source=None,*,rtol=1e-10,atol=1e-12,maxiter=1000):
        f=self.fft;xp=f.xp
        def rhs():
            u=_numeric(xp,temperature,xp.float64,real=True)
            if u.shape!=f.local_shape:raise ValueError('local temperature shape')
            v=self.C*u
            if source is not None:
                s=_numeric(xp,source,xp.float64,real=True)
                if s.shape!=f.local_shape:raise ValueError('local source shape')
                v+=self.h*s
            if not bool(xp.all(xp.isfinite(v)).item()):raise ArithmeticError('nonfinite thermal forcing')
            return v
        b=_collective(self.comm,rhs)
        return f.solve(b,rtol=rtol,atol=atol) if self.constant else f.solve_reaction(b,self.C,rtol=rtol,atol=atol,maxiter=maxiter)


@dataclass(frozen=True,slots=True)
class HeatStepProofDEVResult:
    residual_inf: Q
    error_inf: Q
    energy_balance_defect: Q
    min_capacity: Q
    status: str='DEV_HEAT_PROOF_PENDING'
    verification_certified: bool=False


def verify_periodic_heat_step_dev(temperature,candidate,capacity,shape,*,spacing,conductivity,step,source=None,comm=None,max_cells=65536):
    """Exact point rational CPU/MPI residual, no FFT and no global field gather.
    A=C+sum h*k_j/d_j²*(2I-S_j-S_j^-1), ||A^-1||inf<=1/min(C).
    Source is power per volume; energy diagnostic includes cell volume.
    """
    import numpy as np
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def q(x):return Q(x.item() if hasattr(x,'item') else x)
    def prep():
        sh=tuple(map(index,shape));dx=tuple(map(q,spacing));k=tuple(map(q,conductivity));h=q(step);cap=_cap(max_cells)
        if not 1<=len(sh)<=3 or len(dx)!=len(sh) or len(k)!=len(sh) or min(sh)<2 or P>sh[0] or min(*dx,*k,h)<=0:raise ValueError('invalid heat proof controls')
        lo,hi=_parts(sh[0],P)[rank];local=(hi-lo,)+sh[1:]
        if prod(local)>cap:raise MemoryError('heat proof local cell cap')
        def arr(v,scalar=False):
            a=np.asarray(v,dtype=object)
            if scalar and a.ndim==0:a=np.full(local,a.item(),dtype=object)
            if a.shape!=local:raise ValueError('local proof field shape')
            return np.asarray([q(v) for v in a.flat],dtype=object).reshape(local)
        u=arr(temperature);y=arr(candidate);C=arr(capacity,True);s=np.zeros(local,dtype=object) if source is None else arr(source)
        cmin=min(C.flat)
        if cmin<=0:raise ValueError('positive capacity required')
        return (sh,dx,k,h,cap),u,y,C,s,cmin
    sig,u,y,C,s,cmin=_collective(comm,prep);_same(comm,sig);sh,dx,k,h,_=sig
    r=C*(u-y)+h*s
    for j,(di,ki) in enumerate(zip(dx,k)):
        l=np.roll(y,1,axis=j);v=np.roll(y,-1,axis=j)
        if j==0 and P>1:
            prev=(rank-1)%P;nxt=(rank+1)%P
            l[0]=comm.sendrecv(y[-1],dest=nxt,sendtag=7110,source=prev,recvtag=7110)
            v[-1]=comm.sendrecv(y[0],dest=prev,sendtag=7111,source=nxt,recvtag=7111)
        r-=h*ki/di**2*(2*y-l-v)
    a=max(abs(x) for x in r.flat);e=sum((C*(y-u)-h*s).flat,Q(0))*prod(dx)
    if comm is not None:
        from mpi4py import MPI
        a=comm.allreduce(a,op=MPI.MAX);cmin=comm.allreduce(cmin,op=MPI.MIN);e=comm.allreduce(e,op=MPI.SUM)
    return HeatStepProofDEVResult(a,a/cmin,abs(e),cmin)
