"""Stage 71G: local-slab finite-volume ideal/viscous/resistive MHD candidates.
Positive-face B convention; arithmetic flux CT; no continuum certificate.
MPI uses host-staged numeric halos, never gathers field arrays. DEV only.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, prod
from operator import index
from .hamiltonian_md_dev import _backend, _host, _finite


@dataclass(frozen=True, slots=True)
class MHDCTStepDEVResult:
    conserved: object
    magnetic: object
    dt: float
    retries: int
    minimum_density: float
    minimum_pressure: float
    workspace_estimate_bytes: int
    status: str = 'DEV_MHD_CT_CANDIDATE_PENDING'
    verification_certified: bool = False


@dataclass(frozen=True, slots=True)
class MHDCTInvariantDEVResult:
    divergence_initial_upper: Fraction
    divergence_final_upper: Fraction
    divergence_drift_upper: Fraction
    conserved_integral_drift: tuple[Fraction,...]
    magnetic_integral_drift: tuple[Fraction,...]
    status: str = 'DEV_MHD_INVARIANTS_PENDING'
    verification_certified: bool = False


def _all(comm,x):
    return [x] if comm is None else comm.allgather(x)


def _agree(comm,error):
    errors=_all(comm,error)
    if any(e is not None for e in errors):
        raise ValueError('collective MHD rejection: '+next(e for e in errors if e is not None))


def _halos(A,g,xp,comm):
    """Axis-zero periodic slab halo exchange. All ranks call in same order.
    Fixed tags: dedicated/nonconcurrent communicator required.
    """
    if comm is None or comm.Get_size()==1:return A
    import numpy as np
    r=comm.Get_rank();n=comm.Get_size();left=(r-1)%n;right=(r+1)%n
    # Host staging only two contiguous planes groups; no device-wide copy.
    lo=np.ascontiguousarray(_host(A[:g],xp));hi=np.ascontiguousarray(_host(A[-g:],xp))
    L=np.empty_like(lo);R=np.empty_like(hi)
    comm.Sendrecv(hi,dest=right,sendtag=710,recvbuf=L,source=left,recvtag=710)
    comm.Sendrecv(lo,dest=left,sendtag=711,recvbuf=R,source=right,recvtag=711)
    return xp.concatenate((xp.asarray(L),A,xp.asarray(R)),axis=0)


def _center_B(B,xp):
    return xp.stack(tuple(.5*(B[...,j]+xp.roll(B[...,j],1,axis=j)) for j in range(3)),axis=-1)


def _primitive(U,B,gamma,xp):
    rho=U[...,0];m=U[...,1:4]
    if bool(xp.any(rho<=0).item()):raise ValueError('nonpositive density')
    v=m/rho[...,None]
    p=(gamma-1)*(U[...,4]-.5*xp.sum(m*v+B*B,axis=-1))
    _finite(p,xp)
    if bool(xp.any(p<=0).item()):raise ValueError('nonpositive pressure')
    return rho,v,p


def _minmod(a,b,xp):
    return xp.where((a>0)&(b>0),xp.minimum(a,b),xp.where((a<0)&(b<0),xp.maximum(a,b),0.))


def _face_states(W,j,order,xp):
    if order==1:return W.copy(),xp.roll(W,-1,axis=j)
    slope=_minmod(W-xp.roll(W,1,axis=j),xp.roll(W,-1,axis=j)-W,xp)
    return W+.5*slope,xp.roll(W-.5*slope,-1,axis=j)


def _physical(W,j,gamma,xp):
    rho=W[...,0];v=W[...,1:4];p=W[...,4];b=W[...,5:8]
    if bool(xp.any(rho<=0).item()) or bool(xp.any(p<=0).item()):raise ValueError('inadmissible reconstructed state')
    m=rho[...,None]*v;b2=xp.sum(b*b,axis=-1);pt=p+.5*b2
    E=p/(gamma-1)+.5*(xp.sum(m*v,axis=-1)+b2)
    U=xp.concatenate((rho[...,None],m,E[...,None],b),axis=-1)
    F=xp.empty_like(U);vn=v[...,j];bn=b[...,j]
    F[...,0]=m[...,j];F[...,1:4]=m*vn[...,None]-b*bn[...,None];F[...,1+j]+=pt
    F[...,4]=(E+pt)*vn-bn*xp.sum(v*b,axis=-1)
    F[...,5:8]=vn[...,None]*b-bn[...,None]*v;F[...,5+j]=0.
    a=xp.abs(vn)+xp.sqrt((gamma*p+b2)/rho)
    return U,F,a


def _curl(A,inv,xp,forward):
    def d(k,j):
        x=A[...,k]
        return ((xp.roll(x,-1,axis=j)-x) if forward else (x-xp.roll(x,1,axis=j)))*inv[j]
    return xp.stack(tuple(d((j+2)%3,(j+1)%3)-d((j+1)%3,(j+2)%3) for j in range(3)),axis=-1)


def _diffusive_flux(F,v,bface,res,j,inv,viscosity,xp):
    # Newtonian deviatoric stress, zero bulk viscosity; energy flux -v.tau.
    if viscosity:
        def avg(a):return .5*(a+xp.roll(a,-1,axis=j))
        normal=(xp.roll(v,-1,axis=j)-v)*inv[j]
        div=normal[...,j].copy()
        for k in range(3):
            if k!=j:
                x=v[...,k];div+=avg((xp.roll(x,-1,axis=k)-xp.roll(x,1,axis=k)))*(.5*inv[k])
        for k in range(3):
            x=v[...,j]
            other=normal[...,j] if k==j else avg((xp.roll(x,-1,axis=k)-xp.roll(x,1,axis=k)))*(.5*inv[k])
            stress=viscosity*(normal[...,k]+other-(2/3*div if k==j else 0.))
            F[...,1+k]-=stress;F[...,4]-=avg(v[...,k])*stress
    if res is not None:
        k,l=(j+1)%3,(j+2)%3
        # Average resistive edge E to positive j face; E x B energy flux.
        ek=.5*(res[...,k]+xp.roll(res[...,k],1,axis=l))
        el=.5*(res[...,l]+xp.roll(res[...,l],1,axis=k))
        F[...,4]+=ek*bface[...,l]-el*bface[...,k]


class PeriodicMHDCTDEV:
    """3D uniform periodic mesh, including singleton transverse dimensions.
    U=(rho,mx,my,mz,E_total), B[...,j] at positive j-face. mu=1.
    Optional minmod primitive reconstruction; constant shear viscosity and
    resistivity. Arithmetic flux CT, not a positivity/stability theorem.
    MPI: one x slab/rank, >=3 owned x cells, equal transverse shape;
    host-staged halos. Caller supplies dedicated communicator. No global gather.
    """
    def __init__(self,spacing,*,gamma='5/3',order=2,viscosity=0.,resistivity=0.,backend='cpu',gpu_device=None,comm=None,max_cells=1000000,max_workspace_bytes=512*1024**2):
        self.comm=comm;self.xp=_backend(backend,gpu_device);self.backend=backend
        self.dx=tuple(float(Fraction(v)) for v in spacing);self.gamma=float(Fraction(gamma));self.order=index(order)
        self.viscosity=float(viscosity);self.resistivity=float(resistivity);self.max_cells=index(max_cells);self.max_workspace_bytes=index(max_workspace_bytes)
        if len(self.dx)!=3 or not all(isfinite(x) and x>0 for x in self.dx) or not isfinite(self.gamma) or self.gamma<=1 or self.order not in (1,2) or not all(isfinite(x) and x>=0 for x in (self.viscosity,self.resistivity)) or min(self.max_cells,self.max_workspace_bytes)<=0:
            raise ValueError('invalid MHD controls')
        self.inv=tuple(1/x for x in self.dx)
        if not all(isfinite(x) for x in self.inv):raise ValueError('spacing reciprocal overflow')
        self.g=3 if comm is not None and comm.Get_size()>1 else 0

    def _input(self,U,B):
        xp=self.xp;err=None;estimate=0;shape=None
        try:
            U=xp.asarray(U);B=xp.asarray(B)
            if xp.iscomplexobj(U) or xp.iscomplexobj(B) or U.ndim!=4 or U.shape[-1]!=5 or B.shape!=U.shape[:-1]+(3,) or min(U.shape[:-1])<1 or (self.g and U.shape[0]<self.g):raise ValueError('invalid local slab shape')
            shape=U.shape[:-1];n=prod(shape);ng=(shape[0]+2*self.g)*shape[1]*shape[2]
            # Conservative logical numeric workspace estimate; excludes allocator/cache/MPI internals.
            estimate=8*256*ng+8*32*n+8*64*self.g*shape[1]*shape[2]
            if n>self.max_cells or estimate>self.max_workspace_bytes:raise ValueError('local memory/cell budget exceeded')
            U=_finite(U.astype(xp.float64,copy=False),xp);B=_finite(B.astype(xp.float64,copy=False),xp)
        except (ValueError,TypeError,OverflowError) as e:err=str(e)
        _agree(self.comm,err)
        configs=_all(self.comm,(shape[1:],self.dx,self.gamma,self.order,self.viscosity,self.resistivity))
        if any(v!=configs[0] for v in configs):raise ValueError('inconsistent MPI grid or physics controls')
        return U,B,estimate

    def _rhs(self,U,B):
        xp=self.xp;g=self.g
        X=_halos(U,g,xp,self.comm);Y=_halos(B,g,xp,self.comm)
        sl=slice(g,-g) if g else slice(None)
        bc=_center_B(Y,xp)
        # First padded plane has no true predecessor. Its primitive state is
        # outside the radius-three stencil of every owned output. Never test
        # its artificial wrapped pressure; fill it with the next true state.
        valid=slice(1,None) if g else slice(None)
        rho,v,p=_primitive(X[valid],bc[valid],self.gamma,xp)
        W=xp.concatenate((rho[...,None],v,p[...,None],bc[valid]),axis=-1)
        if g:W=xp.concatenate((W[:1],W),axis=0)
        rho=W[...,0];v=W[...,1:4]
        del bc
        dU=xp.zeros_like(X);emf=xp.zeros_like(Y);speeds=[]
        res=self.resistivity*_curl(Y,self.inv,xp,True) if self.resistivity else None
        for j in range(3):
            L,R=_face_states(W,j,self.order,xp)
            # Single normal magnetic face value in both Riemann states.
            L[...,5+j]=Y[...,j];R[...,5+j]=Y[...,j]
            UL,FL,aL=_physical(L,j,self.gamma,xp);UR,FR,aR=_physical(R,j,self.gamma,xp)
            alpha=xp.maximum(aL,aR);speeds.append(float(xp.max(alpha[sl]).item())*self.inv[j])
            F=FL
            F+=FR;F-=alpha[...,None]*(UR-UL);F*=.5
            F[...,5+j]=0.
            # Arithmetic flux CT: E_k=-epsilon_jlk F_j(B_l), two faces per direction.
            k,l=(j+1)%3,(j+2)%3
            emf[...,k]+=.25*(F[...,5+l]+xp.roll(F[...,5+l],-1,axis=l))
            emf[...,l]-=.25*(F[...,5+k]+xp.roll(F[...,5+k],-1,axis=k))
            if self.viscosity or res is not None:_diffusive_flux(F,v,.5*(L[...,5:8]+R[...,5:8]),res,j,self.inv,self.viscosity,xp)
            dU-=(F[...,:5]-xp.roll(F[...,:5],1,axis=j))*self.inv[j]
            del L,R,UL,UR,FL,FR,aL,aR,alpha,F
        if res is not None:emf+=res
        dB=-_curl(emf,self.inv,xp,False)
        # Extra explicit diffusion restriction is heuristic, not nonlinear proof.
        diffus=max(self.resistivity,self.viscosity/float(xp.min(rho[sl]).item()))
        diff_rate=diffus*sum(x*x for x in self.inv)
        if not isfinite(sum(speeds)+diff_rate):raise ValueError('nonfinite rate')
        return _finite(dU[sl].copy(),xp),_finite(dB[sl].copy(),xp),tuple(speeds),diff_rate

    def _collective_rhs(self,U,B):
        err=None;out=None
        try:out=self._rhs(U,B)
        except (ValueError,TypeError,OverflowError,FloatingPointError) as e:err=str(e)
        _agree(self.comm,err)
        a,b,s,d=out
        if self.comm is None:return a,b,sum(s),d
        # Four scalar maxima, not a field gather; global axis maxima also
        # bound the negative x face owned by the preceding rank.
        import numpy as np
        from mpi4py import MPI
        local=np.asarray((*s,d),dtype=np.float64);glob=np.empty_like(local)
        self.comm.Allreduce(local,glob,op=MPI.MAX)
        return a,b,float(sum(glob[:3])),float(glob[3])

    def _admissibility(self,U,B):
        # Halo of B is needed for pressure at the first owned cell.
        xp=self.xp;Y=_halos(B,self.g,xp,self.comm);sl=slice(self.g,-self.g) if self.g else slice(None)
        err=None;mins=None
        try:
            _finite(U,xp);_finite(B,xp);rho,_,p=_primitive(U,_center_B(Y,xp)[sl],self.gamma,xp)
            mins=(float(xp.min(rho).item()),float(xp.min(p).item()))
        except (ValueError,TypeError,OverflowError,FloatingPointError) as e:err=str(e)
        _agree(self.comm,err);vals=_all(self.comm,mins)
        return min(v[0] for v in vals),min(v[1] for v in vals)

    def step(self,U,B,*,dt_max,cfl=.35,max_retries=12):
        """SSPRK2 with global synchronized step/rejection; immutable inputs.
        CFL rate uses sum of global directional maxima; stage checks heuristic.
        No density/pressure floors or automatic divergence correction.
        """
        U,B,estimate=self._input(U,B);err=None
        try:
            dt_max=float(dt_max);cfl=float(cfl);cap=index(max_retries)
            if not all(isfinite(x) for x in (dt_max,cfl)) or dt_max<=0 or not 0<cfl<=.5 or not 0<=cap<=64:raise ValueError('invalid step controls')
        except (ValueError,TypeError,OverflowError) as e:err=str(e)
        _agree(self.comm,err)
        controls=_all(self.comm,(dt_max,cfl,cap))
        if any(x!=controls[0] for x in controls):raise ValueError('inconsistent step controls')
        a,b,s,d=self._collective_rhs(U,B)
        dt=min(dt_max,cfl/s if s else dt_max,.1/d if d else dt_max)
        for retries in range(cap+1):
            if dt<=0:break
            try:
                X=U+dt*a;Y=B+dt*b
                c,e,s1,d1=self._collective_rhs(X,Y)
                if dt*s1>cfl or dt*d1>.1:raise ValueError('stage step restriction')
                Z=X+dt*c;W=Y+dt*e
                self._admissibility(Z,W)
                out=.5*U+.5*Z;mag=.5*B+.5*W
                r,p=self._admissibility(out,mag)
                return MHDCTStepDEVResult(out,mag,dt,retries,r,p,estimate)
            except ValueError:dt*=.5
        raise ValueError('MHD retry budget exhausted')


def verify_mhd_ct_invariants_dev(U,B,U1,B1,spacing,*,comm=None,max_cells=65536):
    """Exact rational diagnostics for represented FP64 point states only.
    MPI exchanges B halos and reduces scalar rational maxima/sums, no global
    arrays. Does NOT certify update replay, physics accuracy or positivity.
    """
    import numpy as np
    from itertools import product
    err=None
    try:
        raw=(U,B,U1,B1)
        if any(hasattr(x,'__cuda_array_interface__') for x in raw):raise ValueError('explicit host point data required')
        U,B,U1,B1=(np.asarray(x) for x in raw)
        if U.ndim!=4 or U.shape[-1]!=5 or B.shape!=U.shape[:-1]+(3,) or U1.shape!=U.shape or B1.shape!=B.shape or min(U.shape[:-1])<1 or prod(U.shape[:-1])>index(max_cells):raise ValueError('proof shape/cap')
        if any(x.dtype!=np.dtype('float64') or not np.isfinite(x).all() for x in (U,B,U1,B1)):raise ValueError('finite binary64 host arrays required')
        dx=tuple(Fraction(v) for v in spacing)
        if len(dx)!=3 or min(dx)<=0:raise ValueError('positive spacing')
    except (ValueError,TypeError,OverflowError) as e:err=str(e)
    _agree(comm,err)
    configs=_all(comm,(U.shape[1:3],dx))
    if any(x!=configs[0] for x in configs):raise ValueError('inconsistent proof grid')
    g=1 if comm is not None and comm.Get_size()>1 else 0
    A=_halos(B,g,np,comm);C=_halos(B1,g,np,comm);sh=U.shape[:-1];ps=A.shape[:-1]
    q=lambda x:Fraction(float(x));du=[Fraction(0)]*5;db=[Fraction(0)]*3;d0=d1=dr=Fraction(0)
    for i in product(*(range(n) for n in sh)):
        k=(i[0]+g,i[1],i[2]);a=b=Fraction(0)
        for j in range(3):
            m=list(k);m[j]=(m[j]-1)%ps[j];m=tuple(m)
            a+=(q(A[k+(j,)])-q(A[m+(j,)]))/dx[j]
            b+=(q(C[k+(j,)])-q(C[m+(j,)]))/dx[j]
            db[j]+=q(B1[i+(j,)])-q(B[i+(j,)])
        d0=max(d0,abs(a));d1=max(d1,abs(b));dr=max(dr,abs(b-a))
        for j in range(5):du[j]+=q(U1[i+(j,)])-q(U[i+(j,)])
    vals=_all(comm,(d0,d1,dr,du,db));vol=prod(dx)
    return MHDCTInvariantDEVResult(*(max(x[j] for x in vals) for j in range(3)),tuple(vol*sum(x[3][j] for x in vals) for j in range(5)),tuple(vol*sum(x[4][j] for x in vals) for j in range(3)))
