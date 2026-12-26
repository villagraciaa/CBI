"""Stage71 DEV: periodic finite volume Euler/ideal MHD and MAC projection.
Exact interval replay encloses the discrete update, not a continuum solution.
CPU NumPy/GPU CuPy candidates. No new MPI, runtime certification or GRMHD.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, prod
from operator import index
from itertools import islice
from .core import Interval
from .sparse_solvers_dev import _iv
from .hamiltonian_md_dev import _backend, _finite
from .periodic_fft_dev import PeriodicFFTDEV, _dyadic


def _q(x):
    return Fraction(x.item() if hasattr(x,'item') else x)


@dataclass(frozen=True, slots=True)
class FluidStepDEVResult:
    candidate: object
    dt: float
    wave_bound: float
    retries: int
    minimum_density: float
    minimum_pressure: float
    status: str = 'DEV_FLUID_CANDIDATE_PENDING'
    verification_certified: bool = False


@dataclass(frozen=True, slots=True)
class FluidStepProofDEVResult:
    enclosure: tuple[tuple[Interval,...],...]
    minimum_density: Fraction
    minimum_pressure: Fraction
    wave_bound_required: Fraction
    cfl: Fraction
    candidate_error_upper: Fraction | None
    candidate_conservation_drift: tuple[Interval,...] | None
    status: str = 'DEV_FLUID_DISCRETE_PROOF_PENDING'
    verification_certified: bool = False


class PeriodicFluidDEV:
    """Uniform 1D periodic cell averages, three momentum components.
    Euler (rho,mx,my,mz,E), or MHD (+By,Bz), fixed spatially uniform Bx.
    gamma>1, magnetic permeability=1, caller-consistent units. No floors.
    Global Lax-Friedrichs/Rusanov flux with one frozen alpha per SSPRK2 step.
    """
    def __init__(self,dx,*,gamma='5/3',model='euler',bx=0,backend='cpu',gpu_device=None,max_cells=1000000):
        self.dx=_q(dx);self.gamma=_q(gamma);self.bx=_q(bx);self.model=model
        self.max_cells=index(max_cells)
        if self.dx<=0 or self.gamma<=1 or self.max_cells<2 or model not in ('euler','mhd') or (model=='euler' and self.bx):
            raise ValueError('positive dx, gamma>1, supported model and valid Bx required')
        self.nvar=5 if model=='euler' else 7
        if not all(isfinite(float(v)) for v in (self.dx,self.gamma,self.bx)) or float(self.dx)<=0 or float(self.gamma)<=1:
            raise ValueError('parameters outside FP64 range')
        self.xp=_backend(backend,gpu_device)
        self.backend=backend

    def _input(self,U):
        xp=self.xp;raw=xp.asarray(U)
        if xp.iscomplexobj(raw) or raw.ndim!=2 or raw.shape[1]!=self.nvar or not 2<=raw.shape[0]<=self.max_cells:
            raise ValueError('real (cells, conserved components) within cap required')
        return _finite(xp.asarray(raw,dtype=xp.float64),xp)

    def _primitive(self,U):
        xp=self.xp;rho=U[:,0];m=U[:,1:4];E=U[:,4]
        if bool(xp.any(rho<=0).item()):raise ValueError('nonpositive density')
        v=m/rho[:,None];kin=.5*xp.sum(m*v,axis=1)
        b2=xp.zeros_like(rho)
        if self.nvar==7:b2=float(self.bx)**2+xp.sum(U[:,5:7]**2,axis=1)
        p=_finite((float(self.gamma)-1)*(E-kin-.5*b2),xp)
        if bool(xp.any(p<=0).item()):raise ValueError('nonpositive pressure')
        return rho,v,p,b2

    def _flux(self,U):
        xp=self.xp;rho,v,p,b2=self._primitive(U);vx=v[:,0];bx=float(self.bx)
        f=xp.empty_like(U);f[:,0]=U[:,1];f[:,1:4]=U[:,1:4]*vx[:,None]
        f[:,1]+=p+.5*b2;f[:,4]=(U[:,4]+p+.5*b2)*vx
        if self.nvar==7:
            bt=U[:,5:7];f[:,1]-=bx*bx;f[:,2:4]-=bx*bt
            f[:,4]-=bx*(vx*bx+xp.sum(v[:,1:3]*bt,axis=1))
            f[:,5:7]=vx[:,None]*bt-bx*v[:,1:3]
        speed=_finite(xp.abs(vx)+xp.sqrt((float(self.gamma)*p+b2)/rho),xp)
        return _finite(f,xp),float(xp.max(speed).item())

    def _euler(self,U,F,dt,alpha):
        xp=self.xp
        # Interface i is shared by cells i and i+1; use one flux array.
        faces=.5*(F+xp.roll(F,-1,axis=0)-alpha*(xp.roll(U,-1,axis=0)-U))
        return _finite(U-(dt/float(self.dx))*(faces-xp.roll(faces,1,axis=0)),xp)

    def step(self,U,*,dt_max,cfl=.45,speed_margin=1.1,max_retries=16):
        """Choose dt<=dt_max; halve if stage admissibility/CFL guards fail.
        Floating checks are heuristic; retain returned dt/alpha for exact replay.
        Candidate stays on selected backend. No input mutation or silent clipping.
        """
        xp=self.xp;U=self._input(U);dt_max=float(dt_max);cfl=float(cfl);margin=float(speed_margin);cap=index(max_retries)
        if not all(isfinite(v) for v in (dt_max,cfl,margin)) or dt_max<=0 or not 0<cfl<=1 or margin<=1 or cap<0:
            raise ValueError('invalid step controls')
        f0,a0=self._flux(U);alpha=a0*margin
        if not isfinite(alpha) or alpha<=0:raise ValueError('invalid wave speed')
        dt=min(dt_max,cfl*float(self.dx)/alpha)
        for k in range(cap+1):
            if dt<=0 or not isfinite(dt):break
            try:
                u1=self._euler(U,f0,dt,alpha);f1,a1=self._flux(u1)
                if a1>alpha:raise ValueError('stage wave speed exceeds frozen alpha')
                u2=self._euler(u1,f1,dt,alpha);self._primitive(u2)
                out=_finite(.5*U+.5*u2,xp);rho,_,p,_=self._primitive(out)
                return FluidStepDEVResult(out,dt,alpha,k,float(xp.min(rho).item()),float(xp.min(p).item()))
            except ValueError:
                dt*=.5
        raise ValueError('fluid step retry budget exhausted; no update accepted')

    def _interval_input(self,U,bits,max_cells):
        # Explicit host input; never silently transfer a device array.
        cap=min(self.max_cells,index(max_cells))
        if cap<2 or hasattr(U,'__cuda_array_interface__'):raise ValueError('bounded host proof input required')
        rows=[]
        for row in islice(U,cap+1):
            if len(rows)==cap or hasattr(row,'__cuda_array_interface__'):raise ValueError('proof cell cap or device input')
            r=tuple(islice(row,self.nvar+1))
            if len(r)!=self.nvar:raise ValueError('invalid conserved row')
            rows.append(tuple(_iv(v.item() if hasattr(v,'item') else v,bits) for v in r))
        if len(rows)<2:raise ValueError('at least two cells required')
        return tuple(rows)

    def _interval_flux(self,U,bits):
        g=Interval.point(self.gamma,bits);bx=Interval.point(self.bx,bits);zero=Interval.point(0,bits)
        flux=[];rmin=None;pmin=None;speed=Fraction(0)
        for row in U:
            rho,mx,my,mz,E=row[:5]
            if rho.lo<=0:raise ValueError('cannot establish positive density')
            v=tuple(m/rho for m in (mx,my,mz));vx,vy,vz=v
            b2=zero if self.nvar==5 else bx.square()+row[5].square()+row[6].square()
            p=(g-1)*(E-(mx.square()+my.square()+mz.square())/(2*rho)-b2/2)
            if p.lo<=0:raise ValueError('cannot establish positive pressure')
            a=abs(vx)+((g*p+b2)/rho).sqrt()
            speed=max(speed,a.upper);rmin=rho.lower if rmin is None else min(rmin,rho.lower);pmin=p.lower if pmin is None else min(pmin,p.lower)
            f=[mx,mx*vx+p+b2/2,my*vx,mz*vx,(E+p+b2/2)*vx]
            if self.nvar==7:
                by,bz=row[5:7];f[1]-=bx.square();f[2]-=bx*by;f[3]-=bx*bz
                f[4]-=bx*(bx*vx+by*vy+bz*vz);f.extend((vx*by-bx*vy,vx*bz-bx*vz))
            flux.append(tuple(f))
        return tuple(flux),speed,rmin,pmin

    def verify_step(self,U,dt,alpha,*,candidate=None,bits=128,max_cells=65536):
        """Exact CPU interval replay of frozen-alpha SSPRK2; host data only.
        Raises if required wave/CFL or positivity bounds cannot be established.
        Candidate error compares against exact discrete map, not continuum PDE.
        """
        dt,alpha=_q(dt),_q(alpha)
        if dt<=0 or alpha<=0 or dt*alpha>self.dx:raise ValueError('exact CFL must be <=1')
        U=self._interval_input(U,bits,max_cells);n=len(U)
        A=Interval.point(alpha,bits);ratio=Interval.point(dt/self.dx,bits)
        def euler(X,F):
            face=tuple(tuple((F[i][j]+F[(i+1)%n][j]-A*(X[(i+1)%n][j]-X[i][j]))/2 for j in range(self.nvar)) for i in range(n))
            return tuple(tuple(X[i][j]-ratio*(face[i][j]-face[(i-1)%n][j]) for j in range(self.nvar)) for i in range(n))
        F,s0,r0,p0=self._interval_flux(U,bits)
        if s0>alpha:raise ValueError('initial wave bound not established')
        u1=euler(U,F);F,s1,r1,p1=self._interval_flux(u1,bits)
        if s1>alpha:raise ValueError('stage wave bound not established')
        u2=euler(u1,F);_,_,r2,p2=self._interval_flux(u2,bits)
        out=tuple(tuple((U[i][j]+u2[i][j])/2 for j in range(self.nvar)) for i in range(n))
        _,_,r3,p3=self._interval_flux(out,bits)
        error=None;drift=None
        if candidate is not None:
            C=self._interval_input(candidate,bits,max_cells)
            if len(C)!=n:raise ValueError('candidate shape mismatch')
            error=max((out[i][j]-C[i][j]).magnitude for i in range(n) for j in range(self.nvar))
            # Exact interval sums, physical integral per unit cross-section.
            drift=tuple(Interval.point(self.dx,bits)*sum((C[i][j]-U[i][j] for i in range(n)),Interval.point(0,bits)) for j in range(self.nvar))
        return FluidStepProofDEVResult(out,min(r0,r1,r2,r3),min(p0,p1,p2,p3),max(s0,s1),dt*alpha/self.dx,error,drift)


@dataclass(frozen=True, slots=True)
class FluidProjectionDEVResult:
    velocity: object
    potential: object
    divergence_inf: float
    status: str = 'DEV_PERIODIC_PROJECTION_CANDIDATE_PENDING'
    verification_certified: bool = False


@dataclass(frozen=True, slots=True)
class FluidProjectionProofDEVResult:
    poisson_proof: object
    velocity_error_upper: Fraction
    divergence_inf_exact: Fraction
    status: str = 'DEV_PERIODIC_PROJECTION_PROOF_PENDING'
    verification_certified: bool = False


def _projection_controls(plan,inverse_spacing,max_cells):
    if not isinstance(plan,PeriodicFFTDEV) or plan.size!=1 or plan.shift!=0 or len(plan.shape) not in (2,3):
        raise ValueError('serial 2D/3D zero-shift periodic plan required')
    s=tuple(_dyadic(v) for v in inverse_spacing)
    if len(s)!=len(plan.shape) or min(s)<=0 or tuple(v*v for v in s)!=plan.weights:
        raise ValueError('plan weights must equal squared positive dyadic inverse spacings')
    if prod(plan.shape)>index(max_cells):raise MemoryError('projection cell cap')
    return s


def project_periodic_velocity_dev(plan,velocity,inverse_spacing,*,max_cells=1000000):
    """Staggered periodic face velocities, u[j,i] on positive face of cell i.
    D uses backward differences, G forward; DG=-A. Reuses plan.apply,
    including Stage64 native CPU plan. No collocated checkerboard modes.
    """
    s=_projection_controls(plan,inverse_spacing,max_cells);xp=plan.xp;raw=xp.asarray(velocity)
    if xp.iscomplexobj(raw) or raw.shape!=(len(s),)+plan.shape:raise ValueError('invalid velocity shape')
    u=_finite(xp.asarray(raw,dtype=xp.float64),xp)
    def div(v):
        d=xp.zeros(plan.shape,dtype=xp.float64)
        for j,a in enumerate(s):d+=float(a)*(v[j]-xp.roll(v[j],1,axis=j))
        return _finite(d,xp)
    phi=_finite(plan.apply(-div(u)),xp);out=u.copy()
    for j,a in enumerate(s):out[j]-=float(a)*(xp.roll(phi,-1,axis=j)-phi)
    return FluidProjectionDEVResult(_finite(out,xp),phi,float(xp.max(xp.abs(div(out))).item()))


def verify_periodic_projection_dev(plan,velocity,potential,candidate,inverse_spacing,*,bits=128,max_cells=65536):
    """Host point data: exact discrete divergence, Stage47 Poisson residual proof,
    then interval velocity error. RHS must be exactly representable on proof grid.
    No proof of a full Navier-Stokes time step or continuum incompressibility.
    """
    s=_projection_controls(plan,inverse_spacing,max_cells);np=plan.np
    def points(x,shape):
        if hasattr(x,'__cuda_array_interface__'):raise ValueError('host proof input required')
        a=np.asarray(x,dtype=object)
        if a.shape!=shape:raise ValueError('projection proof shape mismatch')
        return np.array([_q(v) for v in a.flat],dtype=object).reshape(shape)
    u=points(velocity,(len(s),)+plan.shape);c=points(candidate,u.shape);p=points(potential,plan.shape)
    def div(v):
        d=np.zeros(plan.shape,dtype=object)
        for j,a in enumerate(s):d+=a*(v[j]-np.roll(v[j],1,axis=j))
        return d
    proof=plan.verify(-div(u),p,bits=bits)
    P=np.array(proof.enclosure(),dtype=object).reshape(plan.shape)
    error=Fraction(0)
    for j,a in enumerate(s):
        for x,pp,pn,z in zip(u[j].flat,P.flat,np.roll(P,-1,axis=j).flat,c[j].flat):
            value=Interval.point(x,bits)-Interval.point(a,bits)*(pn-pp)
            error=max(error,(value-Interval.point(z,bits)).magnitude)
    return FluidProjectionProofDEVResult(proof,error,max(abs(v) for v in div(c).flat))
