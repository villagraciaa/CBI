"""Stage71M DEV: local ideal SRMHD recovery and fixed-segment polarized GRRT.
Geometrized units c=G=1, magnetic permeability absorbed into B. Eulerian
orthonormal frame; no curved-spacetime flux evolution or ray tracing claim.
MPI distributes independent batches, never gathers complete fields or images.
"""
from __future__ import annotations
from dataclasses import dataclass
from operator import index
from fractions import Fraction as Q
from math import isfinite
from .core import Interval
from .quantum_primitives_dev import _iv, _q
from .advanced_classical_dev import _local, _real, _admit
from .hamiltonian_md_dev import _backend, _finite, _host


def _gamma(gamma):
    g=_q(gamma)
    if not 1<g<=2:raise ValueError('causal gamma-law EOS requires 1<gamma<=2')
    return g


def _shape3(v,b,xp):
    v=_real(v,xp);b=_real(b,xp)
    if v.ndim<1 or v.shape[-1]!=3 or v.shape!=b.shape:raise ValueError('matching (...,3) vectors required')
    return v,b


@dataclass(frozen=True,slots=True)
class RelativisticConservedDEVResult:
    density: object
    momentum: object
    tau: object
    status: str='DEV_SRMHD_CONSERVED_PENDING'
    verification_certified: bool=False


def srmhd_conserved_dev(rho,pressure,velocity,magnetic,*,gamma='5/3',backend='cpu',gpu_device=None,comm=None,max_workspace_bytes=256*1024**2):
    """Ideal gamma-law MHD in a local orthonormal Eulerian frame. tau=E-D."""
    def run():
        xp=_backend(backend,gpu_device);g=float(_gamma(gamma));v,b=_shape3(velocity,magnetic,xp)
        _admit(v.size,max_workspace_bytes,40)
        r=xp.broadcast_to(_real(rho,xp),v.shape[:-1]);p=xp.broadcast_to(_real(pressure,xp),r.shape)
        v2=xp.sum(v*v,axis=-1);b2=xp.sum(b*b,axis=-1);vb=xp.sum(v*b,axis=-1)
        if bool(xp.any((r<=0)|(p<=0)|(v2>=1)).item()) or not 1<g<=2:raise ValueError('nonphysical primitive state')
        W=1/xp.sqrt(1-v2);D=r*W;Z=(r+g/(g-1)*p)*W*W
        S=(Z+b2)[...,None]*v-vb[...,None]*b
        tau=Z-p+.5*(b2*(1+v2)-vb*vb)-D
        return RelativisticConservedDEVResult(_finite(D,xp),_finite(S,xp),_finite(tau,xp))
    return _local(comm,run)


@dataclass(frozen=True,slots=True)
class RelativisticPrimitiveDEVResult:
    density: object
    pressure: object
    velocity: object
    enthalpy_variable: object
    residual: object
    iterations: int
    status: str='DEV_SRMHD_RECOVERY_PENDING'
    verification_certified: bool=False


def srmhd_recover_dev(D,S,tau,B,z_lower,z_upper,*,gamma='5/3',rtol=1e-12,maxiter=80,backend='cpu',gpu_device=None,comm=None,max_workspace_bytes=256*1024**2):
    """Batched bracketed recovery of Z=rho*h*W^2. Caller supplies a physically
    admissible bracket with opposite residual signs. No global uniqueness claim.
    Fixed vectorized bisection; no Newton derivative or per-cell Python loop.
    """
    def run():
        xp=_backend(backend,gpu_device);g=float(_gamma(gamma));s,b=_shape3(S,B,xp)
        _admit(s.size,max_workspace_bytes,48)
        shape=s.shape[:-1];d,e,l,u=(xp.broadcast_to(_real(x,xp),shape) for x in (D,tau,z_lower,z_upper))
        l=l.copy();u=u.copy();tol=float(rtol);n=index(maxiter)
        if not (1<g<=2 and isfinite(tol) and 0<tol<1 and 1<=n<=256):raise ValueError('invalid recovery settings')
        if bool(xp.any((d<=0)|(l<=0)|(u<=l)).item()):raise ValueError('invalid bracket or density')
        b2=_finite(xp.sum(b*b,axis=-1),xp);s2=_finite(xp.sum(s*s,axis=-1),xp);c=_finite(xp.sum(s*b,axis=-1),xp)
        def evalz(z):
            v2=(s2+2*c*(c/z)+b2*(c/z)**2)/(z+b2)**2
            w=xp.sqrt(xp.maximum(0,1-v2));p=(g-1)/g*w*(z*w-d)
            f=z-p+.5*(b2*(1+v2)-(c/z)**2)-e-d
            return v2,w,p,f
        v2,w,p,fl=evalz(l);_,_,pu,fu=evalz(u)
        if bool(xp.any((v2>=1)|(p<=0)|(pu<=0)|(~xp.isfinite(fl))|(~xp.isfinite(fu))|~(((fl<=0)&(fu>=0))|((fl>=0)&(fu<=0)))).item()):raise ValueError('bracket must be physical and sign changing')
        invalid=xp.asarray(False)
        # Relative bracket-width stopping; endpoint zeros retained.
        for it in range(1,n+1):
            m=l+(u-l)*.5;_,_,_,fm=evalz(m)
            invalid=invalid|xp.any(~xp.isfinite(fm))
            same=((fl<0)&(fm<0))|((fl>0)&(fm>0))
            zero=fm==0;leftzero=fl==0
            l=xp.where(zero,m,xp.where(same,m,l));u=xp.where(zero,m,xp.where(same,u,xp.where(leftzero,l,m)))
            fl=xp.where(same,fm,fl);fl=xp.where(zero,0,fl)
            if it%8==0 or it==n:
                if bool(xp.all((u-l)<=tol*xp.maximum(xp.abs(l),xp.abs(u))).item()):break
        else:raise ArithmeticError('recovery iteration budget exhausted')
        if bool(invalid.item()) or not bool(xp.all((u-l)<=tol*xp.maximum(xp.abs(l),xp.abs(u))).item()):raise ArithmeticError('recovery bracket not resolved')
        z=l+(u-l)*.5;v2,w,p,f=evalz(z);v=(s+(c/z)[...,None]*b)/(z+b2)[...,None]
        if bool(xp.any((v2>=1)|(p<=0)|(w<=0)).item()):raise ArithmeticError('recovered state nonphysical')
        return RelativisticPrimitiveDEVResult(_finite(d*w,xp),_finite(p,xp),_finite(v,xp),_finite(z,xp),_finite(f,xp),it)
    return _local(comm,run)


@dataclass(frozen=True,slots=True)
class RelativisticRecoveryProofDEVResult:
    z: Interval
    density: Interval
    pressure: Interval
    velocity: tuple
    residual: Interval
    strict_sign_change: bool
    status: str='DEV_SRMHD_RECOVERY_PROOF_PENDING'
    verification_certified: bool=False


def verify_srmhd_recovery_dev(D,S,tau,B,z_lower,z_upper,*,gamma='5/3',bits=128,maxiter=96):
    """Exact point conservative data. Sign change + physical bracket proves
    existence of at least one root; not uniqueness. Interval bisection preserves
    sign change. If a midpoint sign is unresolved, retain the last valid bracket.
    """
    d,e,g=map(_q,(D,tau,gamma));_gamma(g);s=tuple(map(_q,S));b=tuple(map(_q,B));l,u=map(_q,(z_lower,z_upper));n=index(maxiter)
    if len(s)!=3 or len(b)!=3 or not 0<d or not 0<l<u or not 0<=n<=256:raise ValueError('invalid recovery proof inputs')
    b2=sum(x*x for x in b);s2=sum(x*x for x in s);c=sum(x*y for x,y in zip(s,b));one=Interval.point(1,bits)
    def evaluate(z):
        v2=(_iv(s2,bits)+_iv(2*c*c,bits)/z+_iv(b2*c*c,bits)/z.square())/(z+b2).square()
        w=(one-v2).sqrt() if v2.upper<1 else None
        if w is None or w.lower<=0:raise ValueError('cannot establish subluminal bracket')
        p=_iv((g-1)/g,bits)*w*(z*w-d)
        f=z-p+(b2*(one+v2)-(_iv(c,bits)/z).square())/2-e-d
        return w,p,f
    def sign(z):
        w,p,f=evaluate(_iv(z,bits));return (1 if f.lo>0 else -1 if f.hi<0 else 0),p
    sl,pl=sign(l);su,pu=sign(u)
    # v^2 nonincreasing in Z, so W^-1 and Z*W^-1 increasing; positive p at lower endpoint ensures entire bracket physical.
    if pl.lo<=0 or pu.lo<=0 or sl*su!=-1:raise ValueError('strict physical sign-changing bracket not proved')
    for _ in range(n):
        m=(l+u)/2;sm,_=sign(m)
        if sm==0:break
        if sm==sl:l=m
        else:u=m
    z=Interval.bounds(l,u,bits);w,p,f=evaluate(z)
    if p.lo<=0:raise ValueError('physical enclosure unresolved')
    v=tuple((_iv(si,bits)+_iv(c*bi,bits)/z)/(z+b2) for si,bi in zip(s,b))
    return RelativisticRecoveryProofDEVResult(z,_iv(d,bits)*w,p,v,f,True)


@dataclass(frozen=True,slots=True)
class KerrSchildMetricDEVResult:
    radius: object
    H: object
    null_covector: object
    lapse: object
    shift: object
    status: str='DEV_KERR_SCHILD_METRIC_PENDING'
    verification_certified: bool=False


def kerr_schild_metric_dev(position,*,mass=1,spin=0,backend='cpu',gpu_device=None,comm=None,max_workspace_bytes=256*1024**2):
    """Exterior Cartesian ingoing Kerr-Schild metric, signature -+++.
    Compact representation g=eta+2H*l*l, g^-1=eta-2H*l^up*l^up.
    No dense metric arrays, no axis singularity outside horizon.
    """
    def run():
        xp=_backend(backend,gpu_device);x=_real(position,xp);M=float(mass);a=float(spin)
        if x.ndim<1 or x.shape[-1]!=3 or not (isfinite(M) and isfinite(a) and M>0 and abs(a)<=M):raise ValueError('invalid Kerr-Schild data')
        _admit(x.size,max_workspace_bytes,32)
        X,Y,Z=x[...,0],x[...,1],x[...,2];u=X*X+Y*Y+Z*Z-a*a;v=2*a*Z;d=xp.hypot(u,v)
        # Cancellation-resistant root for u<0; guard unused branch denominator.
        r2=xp.where(u>=0,(u+d)*.5,v*v/(2*xp.where(u<0,d-u,1)))
        r=xp.sqrt(r2);rp=M+M*(max(0.,1-(a/M)**2))**.5
        if bool(xp.any((r<=rp)|(~xp.isfinite(r))).item()):raise ValueError('outside strict exterior domain')
        den=r2+a*a;H=M*r/(r2+a*a*(Z/r)**2)
        l=xp.stack(((r*X+a*Y)/den,(r*Y-a*X)/den,Z/r),axis=-1)
        lapse=1/xp.sqrt(1+2*H);shift=(2*H/(1+2*H))[...,None]*l
        return KerrSchildMetricDEVResult(_finite(r,xp),_finite(H,xp),_finite(xp.concatenate((xp.ones_like(r)[...,None],l),axis=-1),xp),_finite(lapse,xp),_finite(shift,xp))
    return _local(comm,run)


def _stokes_step(xp,s,j,a,w,h):
    """Scalar absorption + pure Faraday Q/U rotation; fixed screen basis."""
    e=xp.exp(-a*h);z=(-a+1j*w)*h;ez=xp.exp(z)
    # Integral exp((-alpha+i omega)t) dt, cancellation-resistant.
    f=xp.where(z==0,h,h*xp.expm1(z)/xp.where(z==0,1,z));f0=xp.where(a==0,h,-xp.expm1(-a*h)/xp.where(a==0,1,a))
    qu=ez*(s[...,1]+1j*s[...,2])+f*(j[...,1]+1j*j[...,2])
    return xp.stack((e*s[...,0]+f0*j[...,0],qu.real,qu.imag,e*s[...,3]+f0*j[...,3]),axis=-1)


def polarized_transfer_dev(stokes,segments,*,backend='cpu',gpu_device=None,comm=None,max_workspace_bytes=256*1024**2,max_segments=100000):
    """Stream ray-local constant segments (j[...,4], alpha, omega, length).
    Invariant Stokes/emissivity in a caller-transported screen basis, Q+iU
    rotates with +omega. Scalar nonnegative absorption, no dichroism/conversion.
    Segment arrays broadcast to local ray batch. No trajectory storage.
    """
    def run():
        xp=_backend(backend,gpu_device);s=_real(stokes,xp)
        if s.ndim<1 or s.shape[-1]!=4:raise ValueError('Stokes shape (...,4)')
        _admit(s.size,max_workspace_bytes,32);cap=index(max_segments)
        if cap<0:raise ValueError('segment cap')
        shape=s.shape[:-1]
        for k,(j,a,w,h) in enumerate(segments):
            if k>=cap:raise ValueError('segment cap exceeded')
            j=xp.broadcast_to(_real(j,xp),s.shape);a,w,h=(xp.broadcast_to(_real(x,xp),shape) for x in (a,w,h))
            if bool(xp.any((a<0)|(h<0)).item()):raise ValueError('negative absorption or length')
            s=_finite(_stokes_step(xp,s,j,a,w,h),xp)
        return s
    return _local(comm,run)


def verify_polarized_segment_dev(stokes,emissivity,absorption,rotation,length,*,bits=128):
    """Interval exact constant-segment solution, for point coefficients or
    boxes excluding alpha^2+omega^2=0, or exact zero rotation/absorption.
    No claim about errors from approximating varying coefficients or ray geometry.
    """
    s=tuple(_iv(x,bits) for x in stokes);j=tuple(_iv(x,bits) for x in emissivity)
    if len(s)!=4 or len(j)!=4:raise ValueError('four Stokes components required')
    a,w,h=(_iv(x,bits) for x in (absorption,rotation,length))
    if a.lo<0 or h.lo<0:raise ValueError('negative absorption or length')
    e=(-a*h).exp();c=(w*h).cos();sn=(w*h).sin();zero=_iv(0,bits)
    # For alpha including zero, monotone integral bound via endpoint evaluation.
    def scalar_integral(q,t):
        if q==0:return _iv(t,bits)
        A=_iv(q,bits);T=_iv(t,bits)
        if A.lo<=0:return Interval.bounds(0,t,bits)
        return -(-A*T).expm1()/A
    fl=scalar_integral(a.upper,h.lower);fu=scalar_integral(a.lower,h.upper);f0=Interval.bounds(max(Q(0),fl.lower),min(h.upper,fu.upper),bits)
    if w.lo==w.hi==0:fc,fs=f0,zero
    else:
        den=a.square()+w.square()
        if den.lo<=0:raise ValueError('rotation/absorption denominator unresolved')
        fc=(a+e*(-a*c+w*sn))/den;fs=(w-e*(a*sn+w*c))/den
    return (e*s[0]+f0*j[0],e*(c*s[1]-sn*s[2])+fc*j[1]-fs*j[2],e*(sn*s[1]+c*s[2])+fs*j[1]+fc*j[2],e*s[3]+f0*j[3])


def grrt_flux_dev(stokes,solid_angle,*,observer_frequency=1,backend='cpu',gpu_device=None,comm=None,max_workspace_bytes=256*1024**2):
    """Integrated Stokes flux from independently owned pixels. Input invariant
    intensity, observer frequency positive, solid angle nonnegative; no image gather.
    """
    def run():
        xp=_backend(backend,gpu_device);s=_real(stokes,xp)
        if s.ndim<1 or s.shape[-1]!=4:raise ValueError('Stokes shape (...,4)')
        _admit(s.size,max_workspace_bytes,12)
        d=xp.broadcast_to(_real(solid_angle,xp),s.shape[:-1]);nu=xp.broadcast_to(_real(observer_frequency,xp),d.shape)
        if bool(xp.any((d<0)|(nu<=0)).item()):raise ValueError('invalid pixel weight or frequency')
        return _host(_finite(xp.sum((d*nu**3)[...,None]*s,axis=tuple(range(s.ndim-1))),xp),xp)
    local=_local(comm,run)
    if comm is None:return local
    import numpy as np
    total=np.empty_like(local);comm.Allreduce(local,total);return _finite(total,np)
