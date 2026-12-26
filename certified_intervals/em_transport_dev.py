"""Stage 71H: bounded 1D transverse Maxwell/ADE, normal-incidence absorbing layer,
PEC waveguide cutoff and electrostatic PIC candidates. Not runtime certified.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from operator import index
from .core import Interval, pi_interval
from .hamiltonian_md_dev import _backend, _host, _finite
from .electrodynamics_dev import _q
from .mhd_ct_dev import _all, _halos


def _check(comm,error):
    errs=_all(comm,error)
    if any(e is not None for e in errs):
        raise ValueError('collective electromagnetic rejection: '+next(e for e in errs if e is not None))


def _scalar(x, positive=False):
    y=float(_q(x))
    if not isfinite(y) or (y<=0 if positive else y<0): raise ValueError('invalid nonnegative/positive control')
    return y


def _array(x,xp,n):
    a=xp.asarray(x)
    if xp.iscomplexobj(a):raise ValueError('real data required')
    a=_finite(xp.asarray(a,dtype=xp.float64),xp)
    if a.shape!=(n,):raise ValueError('expected one-dimensional local array')
    return a


def _material(x,xp,n,positive=False):
    a=xp.asarray(x)
    if xp.iscomplexobj(a):raise ValueError('real material required')
    a=_finite(xp.asarray(a,dtype=xp.float64),xp)
    if a.ndim==0:a=xp.full(n,a.item(),dtype=xp.float64)
    if a.shape!=(n,) or bool(xp.any(a<=0 if positive else a<0).item()):raise ValueError('invalid material')
    return a


def _dif(a,forward,dx,xp,comm,pec=False):
    # Local slab length >=1; reuse periodic host-staged exchange. For PEC only
    # physical exterior ghosts are overwritten. E at nodes, H at right faces.
    if comm is None or comm.Get_size()==1:
        b=xp.roll(a,-1 if forward else 1)
        if pec:b[-1 if forward else 0]=0
    else:
        z=_halos(a,1,xp,comm)
        b=z[2:] if forward else z[:-2]
        if pec and ((forward and comm.Get_rank()==comm.Get_size()-1) or (not forward and comm.Get_rank()==0)):
            b[-1 if forward else 0]=0
    return (b-a)/dx if forward else (a-b)/dx


@dataclass(frozen=True,slots=True)
class TransverseEMDEVResult:
    electric: object
    magnetic_h: object
    polarization: object
    polarization_current: object
    workspace_estimate_bytes: int
    status: str='DEV_EM_TRANSPORT_PENDING'
    verification_certified: bool=False


class TransverseMaxwellDEV:
    """E_y at integer nodes/time, H_z at positive faces/half time; Lorentz P at
    nodes/integer time and Jp at nodes/half time. Constant step, immutable
    material coefficients by contract. Periodic or PEC ends (E_0=E_N=0).
    Dedicated MPI communicator, matching scalar controls, consecutive x slabs.
    sigma_e/sigma_m are nonnegative conductivities, with matching normalized
    damping in a homogeneous medium for a normal-incidence absorbing layer.
    """
    def __init__(self,n,*,dx,dt,epsilon=1,mu=1,sigma_e=0,sigma_m=0,
                 omega0=0,plasma_strength=0,damping=0,boundary='periodic',
                 backend='cpu',gpu_device=None,comm=None,max_workspace_bytes=256*1024**2):
        self.comm=comm;err=None
        try:
            self.xp=xp=_backend(backend,gpu_device);self.n=n=index(n)
            self.dx=dx=_scalar(dx,True);self.dt=h=_scalar(dt,True)
            if n<1 or boundary not in ('periodic','pec'):raise ValueError('invalid grid/boundary')
            self.pec=boundary=='pec';self.workspace_estimate_bytes=8*(48*n+32)
            if self.workspace_estimate_bytes>index(max_workspace_bytes):raise MemoryError('local logical workspace cap')
            e=_material(epsilon,xp,n,True);m=_material(mu,xp,n,True)
            se=_material(sigma_e,xp,n);sm=_material(sigma_m,xp,n)
            w=_material(omega0,xp,n);self.w2=_finite(w*w,xp)
            self.strength=_material(plasma_strength,xp,n);g=_material(damping,xp,n)
            # Conservative candidate admission, not a proof of general ADE stability.
            local=(float(xp.min(e).item()),float(xp.min(m).item()),float(xp.max(self.w2+self.strength/e).item()))
            self.ae=_finite((1-h*se/(2*e))/(1+h*se/(2*e)),xp);self.be=_finite(h/(e+h*se/2),xp)
            self.ah=_finite((1-h*sm/(2*m))/(1+h*sm/(2*m)),xp);self.bh=_finite(h/(m+h*sm/2),xp)
            self.aj=_finite((1-h*g/2)/(1+h*g/2),xp);self.bj=_finite(h/(1+h*g/2),xp)
        except Exception as exc:err=str(exc)
        _check(comm,err)
        records=_all(comm,(dx,h,boundary,local))
        if any(r[:3]!=records[0][:3] for r in records):raise ValueError('inconsistent grid controls')
        emin=min(r[3][0] for r in records);mmin=min(r[3][1] for r in records);om=max(r[3][2] for r in records)
        if h*h*(4/(emin*mmin*dx*dx)+om)>=1:raise ValueError('conservative electromagnetic/ADE step admission failed')
        self.left=(comm is None or comm.Get_rank()==0)

    def step(self,electric,magnetic_h,*,polarization=None,polarization_current=None,current=None):
        xp=self.xp;n=self.n;h=self.dt;err=None
        try:
            if (polarization is None)!=(polarization_current is None):raise ValueError('supply both ADE state arrays or neither')
            E=_array(electric,xp,n);H=_array(magnetic_h,xp,n)
            P=xp.zeros_like(E) if polarization is None else _array(polarization,xp,n)
            J=xp.zeros_like(E) if polarization_current is None else _array(polarization_current,xp,n)
            I=xp.zeros_like(E) if current is None else _array(current,xp,n)
            if self.pec and self.left and (E[0].item()!=0 or P[0].item()!=0 or J[0].item()!=0):raise ValueError('PEC left node must have E=P=Jp=0')
            J1=self.aj*J+self.bj*(self.strength*E-self.w2*P);P1=P+h*J1
        except Exception as exc:err=str(exc)
        _check(self.comm,err)
        H1=self.ah*H-self.bh*_dif(E,True,self.dx,xp,self.comm,self.pec)
        E1=self.ae*E-self.be*(_dif(H1,False,self.dx,xp,self.comm,self.pec)+J1+I)
        if self.pec and self.left:E1[0]=0
        err=None
        try:
            for a in (E1,H1,P1,J1):_finite(a,xp)
        except Exception as exc:err=str(exc)
        _check(self.comm,err)
        return TransverseEMDEVResult(E1,H1,P1,J1,self.workspace_estimate_bytes)


def matched_absorber_1d_dev(n,thickness,*,rate,epsilon=1,mu=1,order=3,backend='cpu',gpu_device=None):
    """Two-ended polynomial damping profile; full global 1D mesh only. Sample
    node and half-node profiles separately; matched continuum impedances.
    Not a reflection certificate or multidimensional PML.
    """
    n=index(n);t=index(thickness);p=index(order)
    if n>1_000_000 or not 1<=t<=n//2 or not 1<=p<=8:raise ValueError('invalid absorber extent')
    xp=_backend(backend,gpu_device);r=_scalar(rate);e=_scalar(epsilon,True);m=_scalar(mu,True)
    x=xp.arange(n,dtype=xp.float64)
    def profile(x):return xp.maximum(0,xp.maximum(t-x,x-(n-t)))**p/t**p
    return _finite(e*r*profile(x),xp),_finite(m*r*profile(x+.5),xp)


def rectangular_waveguide_cutoff_dev(a,b,m,n,*,epsilon=1,mu=1,mode='TE',bits=128):
    """Exact continuum cutoff angular frequency of uniform PEC rectangle.
    TE indices nonnegative not both zero; TM indices strictly positive.
    """
    m=index(m);n=index(n)
    if mode not in ('TE','TM') or min(m,n)<0 or m+n==0 or (mode=='TM' and min(m,n)==0):raise ValueError('invalid mode indices')
    vals=[Interval.point(_q(x),bits) if not isinstance(x,Interval) else Interval.bounds(x.lower,x.upper,bits) for x in (a,b,epsilon,mu)]
    if any(x.lo<=0 for x in vals):raise ValueError('strictly positive geometry/material')
    a,b,e,u=vals
    return pi_interval(bits)*((m/a).square()+(n/b).square()).sqrt()/(e*u).sqrt()


def verify_transverse_em_step_dev(E,H,P,J,candidate,*,dx,dt,epsilon=1,mu=1,sigma_e=0,sigma_m=0,omega0=0,plasma_strength=0,damping=0,current=0,boundary='periodic',max_cells=16384):
    """CPU exact rational point-data replay, serial global 1D mesh. Returns
    componentwise max absolute errors (E,H,P,Jp). No continuum proof.
    """
    import numpy as np
    n=len(E)
    if not 1<=n<=index(max_cells) or boundary not in ('periodic','pec'):raise ValueError('invalid proof grid')
    h=_q(dt);d=_q(dx)
    if min(h,d)<=0:raise ValueError('invalid step')
    def vec(a):
        a=np.asarray(a,dtype=object)
        if a.ndim==0:return (_q(a.item()),)*n
        if a.shape!=(n,):raise ValueError('proof shape')
        return tuple(map(_q,a))
    E,H,P,J,e,m,se,sm,w,s,g,I=map(vec,(E,H,P,J,epsilon,mu,sigma_e,sigma_m,omega0,plasma_strength,damping,current))
    if min(e+m)<=0 or min(se+sm+w+s+g)<0:raise ValueError('invalid material')
    pec=boundary=='pec'
    if pec and any((E[0],P[0],J[0])):raise ValueError('invalid PEC node')
    j=tuple(((1-h*g[i]/2)*J[i]+h*(s[i]*E[i]-w[i]**2*P[i]))/(1+h*g[i]/2) for i in range(n))
    p=tuple(P[i]+h*j[i] for i in range(n))
    hh=tuple(((m[i]-h*sm[i]/2)*H[i]-h*((0 if pec and i==n-1 else E[(i+1)%n])-E[i])/d)/(m[i]+h*sm[i]/2) for i in range(n))
    ee=tuple(Fraction(0) if pec and i==0 else ((e[i]-h*se[i]/2)*E[i]-h*((hh[i]-hh[i-1])/d+j[i]+I[i]))/(e[i]+h*se[i]/2) for i in range(n))
    return tuple(max(abs(a-b) for a,b in zip(ref,vec(c))) for ref,c in zip((ee,hh,p,j),(candidate.electric,candidate.magnetic_h,candidate.polarization,candidate.polarization_current)))


@dataclass(frozen=True,slots=True)
class ElectrostaticPICDEVResult:
    position: object
    velocity: object
    electric: object
    charge_initial: object
    charge_final: object
    current: object
    workspace_estimate_bytes: int
    status: str='DEV_PIC_CANDIDATE_PENDING'
    verification_certified: bool=False


def electrostatic_pic_1d_dev(position,velocity,electric,particle_charge,charge_to_mass,*,dx,dt,epsilon=1,background=0,backend='cpu',gpu_device=None,comm=None,max_workspace_bytes=256*1024**2):
    """Periodic 1D electrostatic Ampere PIC; E at positive faces, x at integer
    time, v at previous half time. CIC node charge and face force gather.
    MPI particles sharded, bounded 1D mesh replicated; two mesh Allreduces
    plus one scalar current reduction, no particle gather or migration.
    background is fixed charge density, not automatically neutralized.
    """
    err=None
    try:
        xp=_backend(backend,gpu_device)
        n=len(electric);p=len(position);d=_scalar(dx,True);h=_scalar(dt,True);eps=_scalar(epsilon,True)
        bg=float(_q(background));qm=float(_q(charge_to_mass))
        estimate=8*(32*n+32*p+32)
        if n<2 or estimate>index(max_workspace_bytes):raise MemoryError('PIC grid/workspace cap')
        E=_array(electric,xp,n);x=_array(position,xp,p);v=_array(velocity,xp,p);q=_array(particle_charge,xp,p)
        L=n*d
        if not isfinite(L) or not isfinite(qm) or not isfinite(bg) or bool(xp.any((x<0)|(x>=L)).item()):raise ValueError('invalid periodic positions/controls')
        # local particles can be empty. Replicated E must be identical by caller contract.
        def cic(z,offset):
            u=z/d-offset;k=xp.floor(u).astype(xp.int64);f=u-k
            return k%n,(k+1)%n,f
        def rho(z):
            i,j,f=cic(z,0);out=xp.zeros(n,dtype=xp.float64)
            xp.add.at(out,i,q*(1-f)/d);xp.add.at(out,j,q*f/d)
            return _finite(out,xp)
        i,j,f=cic(x,.5);v1=_finite(v+h*qm*((1-f)*E[i]+f*E[j]),xp)
        displacement=_finite(h*v1,xp)
        if bool(xp.any(xp.abs(displacement)>d).item()):raise ValueError('PIC cell-crossing admission exceeded')
        x1=_finite((x+displacement)%L,xp)
        r0=rho(x);r1=rho(x1);mean=float(xp.sum(q*v1).item())/L
        if not isfinite(mean):raise ValueError('nonfinite mean current')
    except Exception as exc:err=str(exc)
    _check(comm,err)
    rec=_all(comm,(n,d,h,eps,bg,qm))
    if any(x!=rec[0] for x in rec):raise ValueError('inconsistent replicated PIC controls')
    if comm is not None and comm.Get_size()>1:
        import numpy as np
        from mpi4py import MPI
        def reduce(a):
            buf=np.ascontiguousarray(_host(a,xp));out=np.empty_like(buf);comm.Allreduce(buf,out,op=MPI.SUM);return xp.asarray(out)
        r0=reduce(r0);r1=reduce(r1);mean=comm.allreduce(mean,op=MPI.SUM)
    delta=r1-r0
    # Periodic inverse divergence, remove floating-point zero-mode drift only
    # in the current solve, not in deposited rho. Diagnostic exposes drift.
    J=-d/h*xp.cumsum(delta-xp.mean(delta));J=J+(mean-xp.mean(J))
    E1=E-h*J/eps
    return ElectrostaticPICDEVResult(x1,v1,_finite(E1,xp),_finite(r0+bg,xp),_finite(r1+bg,xp),_finite(J,xp),estimate)


def verify_pic_continuity_dev(E0,result,*,dx,dt,epsilon=1,max_cells=65536):
    """Exact rational diagnostics on host point-data meshes, not a proof of
    particle deposition, integration, mixing, energy or continuum accuracy.
    Returns (charge continuity max, initial Gauss max, final Gauss max,
    Gauss drift max, total charge drift per unit transverse area).
    """
    n=len(E0);d=_q(dx);h=_q(dt);e=_q(epsilon)
    if not 1<=n<=index(max_cells) or min(d,h,e)<=0:raise ValueError('invalid proof controls')
    def vec(a):
        if len(a)!=n or hasattr(a,'__cuda_array_interface__'):raise ValueError('explicit matching host arrays required')
        return tuple(map(_q,a))
    a,b,r,s,j=map(vec,(E0,result.electric,result.charge_initial,result.charge_final,result.current))
    g0=tuple(e*(a[i]-a[i-1])/d-r[i] for i in range(n));g1=tuple(e*(b[i]-b[i-1])/d-s[i] for i in range(n))
    return (max(abs(s[i]-r[i]+h*(j[i]-j[i-1])/d) for i in range(n)),max(map(abs,g0)),max(map(abs,g1)),max(abs(x-y) for x,y in zip(g0,g1)),d*abs(sum(s)-sum(r)))
