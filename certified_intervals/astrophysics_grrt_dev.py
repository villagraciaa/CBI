"""Stage70 DEV: gravity, Kerr null rays and invariant scalar radiative transfer.

No results are runtime certified. Geometrized units G=c=1 for Kerr; the
Newtonian model uses caller-consistent units. No GRMHD or polarized transfer.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, pi, exp, expm1
from operator import index
from .core import Interval, pi_interval
from .calculus import DualInterval
from .sparse_solvers_dev import _vec, _iv, RealIntervalCSR
from .hamiltonian_md_dev import _backend, _finite, integrate_hamiltonian_dev
from .dense_ode_dev import integrate_rk45_dev, DenseSegmentProofDEV, verify_dense_segment_dev


class NewtonianGravityDEV:
    """Unsoftened isolated point masses; tiled CPU/GPU forces and exact CPU proof.
    G and masses must use mutually consistent units. Collisions fail closed.
    Reuse integrate_hamiltonian_dev(model.force, q,p,model.masses,...).
    """
    def __init__(self,masses,G=1,*,backend='cpu',gpu_device=None,tile=64,max_pairs=1000000):
        self.masses=tuple(map(Fraction,masses));self.G=Fraction(G)
        self.n=len(self.masses);self.tile=index(tile);self.max_pairs=index(max_pairs)
        if not self.n or min(self.masses)<=0 or self.G<=0 or not 1<=self.tile<=256 or self.n*(self.n-1)//2>self.max_pairs:
            raise ValueError('positive masses/G and bounded pair count/tile required')
        self.xp=_backend(backend,gpu_device)
        self.backend=backend;self.gpu_device=None if backend=='cpu' else self.xp.cuda.Device().id
    def evaluate(self,q):
        xp=self.xp;q=_finite(xp.asarray(q,dtype=xp.float64),xp)
        if q.ndim!=2 or q.shape!=(self.n,3):raise ValueError('positions must be (N,3)')
        m=_finite(xp.asarray(tuple(map(float,self.masses))),xp);g=float(self.G)
        if not isfinite(g) or g<=0 or bool(xp.any(m<=0).item()):raise ValueError('mass/G outside FP64')
        f=xp.zeros_like(q);e=xp.asarray(0.,dtype=xp.float64);b=self.tile;n=self.n
        for i in range(0,n,b):
            for j in range(i,n,b):
                x=q[i:i+b];y=q[j:j+b];d=x[:,None,:]-y[None,:,:]
                mask=xp.arange(i,i+len(x))[:,None]<xp.arange(j,j+len(y))[None,:]
                s=xp.sum(d*d,axis=2)
                if bool(xp.any(mask&((s<=0)|~xp.isfinite(s))).item()):raise ValueError('collision or nonfinite distance')
                s=xp.where(mask,s,1.);v=xp.where(mask,g*m[i:i+len(x),None]*m[None,j:j+len(y)]/xp.sqrt(s),0.)
                e=e-xp.sum(v);z=(-v/s)[:,:,None]*xp.where(mask[:,:,None],d,0.)
                f[i:i+len(x)]+=xp.sum(z,axis=1);f[j:j+len(y)]-=xp.sum(z,axis=0)
        return _finite(f,xp),float(_finite(e,xp).item())
    def force(self,q):return self.evaluate(q)[0]
    def potential(self,q):return self.evaluate(q)[1]
    def integrate(self,q,p,**kwargs):
        # The inherited integrator evaluates potential only after the current
        # force; reuse its same-position energy within this one call.
        cached=None
        def force(x):
            nonlocal cached
            f,e=self.evaluate(x);cached=(x,e);return f
        def potential(x):
            return cached[1] if cached is not None and cached[0] is x else self.potential(x)
        return integrate_hamiltonian_dev(force,q,p,tuple(map(float,self.masses)),potential=potential,
            backend=self.backend,gpu_device=self.gpu_device,**kwargs)
    def _pairs(self,q,bits):
        q=_vec(q,3*self.n,bits);zero=Interval.point(0,bits)
        for i in range(self.n):
            for j in range(i+1,self.n):
                d=tuple(q[3*i+k]-q[3*j+k] for k in range(3));s=sum((v.square() for v in d),zero)
                if s.lo<=0:raise ValueError('cannot exclude collision')
                U=-Interval.point(self.G*self.masses[i]*self.masses[j],bits)/s.sqrt();a=U/s
                yield i,j,d,U,a,-3*a/s # force a*d; 2 da/ds=-3a/s
    def interval_evaluate(self,q,*,bits=128):
        zero=Interval.point(0,bits);f=[zero]*(3*self.n);U=zero
        for i,j,d,V,a,_ in self._pairs(q,bits):
            U=U+V
            for k,x in enumerate(d):
                v=a*x;f[3*i+k]=f[3*i+k]+v;f[3*j+k]=f[3*j+k]-v
        return tuple(f),U
    def minimum_separation(self,q,*,bits=128):
        """Enclose the minimum pair distance over a state box; positive lower bound excludes collision there."""
        if self.n<2:raise ValueError('at least two bodies required')
        q=_vec(q,3*self.n,bits);zero=Interval.point(0,bits);lo=hi=None
        for i in range(self.n):
            for j in range(i+1,self.n):
                d=sum(((q[3*i+k]-q[3*j+k]).square() for k in range(3)),zero).sqrt()
                lo=d.lo if lo is None else min(lo,d.lo);hi=d.hi if hi is None else min(hi,d.hi)
        return Interval(lo,hi,bits)
    def interval_callbacks(self,*,bits=128,max_jacobian_entries=65536):
        k=3*self.n
        if k*k+k>index(max_jacobian_entries):raise ValueError('gravity Jacobian cap exceeded')
        zero=Interval.point(0,bits);inv=tuple(Interval.point(1/m,bits) for m in self.masses for _ in range(3))
        def field(t,y):
            y=_vec(y,2*k,bits);f,_=self.interval_evaluate(y[:k],bits=bits)
            return tuple(a*b for a,b in zip(inv,y[k:]))+f
        def jac(t,y):
            y=_vec(y,2*k,bits);rows=[{} for _ in range(2*k)]
            for l,v in enumerate(inv):rows[l][k+l]=v
            def add(i,j,v):rows[i][j]=rows[i].get(j,zero)+v
            for i,j,d,_,a,b in self._pairs(y[:k],bits):
                for l in range(3):
                    for r in range(3):
                        v=b*d[l]*d[r]+(a if l==r else zero)
                        il,jl,ir,jr=3*i+l,3*j+l,3*i+r,3*j+r
                        add(k+il,ir,v);add(k+il,jr,-v);add(k+jl,ir,-v);add(k+jl,jr,v)
            return _csr(rows,bits)
        return field,jac


def _csr(rows,bits):
    ptr=[0];cols=[];data=[]
    for row in rows:
        for c,v in sorted(row.items()):
            if v.lo!=0 or v.hi!=0:cols.append(c);data.append(v)
        ptr.append(len(cols))
    return RealIntervalCSR(tuple(ptr),tuple(cols),tuple(data),bits)


@dataclass(frozen=True,slots=True)
class KerrNullRayDEV:
    """Exterior Boyer-Lindquist vacuum null geodesic in Mino parameter gamma.
    State (t,r,theta,phi,v,w,lambda), v=dr/dgamma, w=dtheta/dgamma,
    d lambda/dgamma=Sigma. E=-p_t, L=p_phi, Q=Carter constant. The caller
    must select a physically valid null initial state (see initial_enclosure).
    Exact M,a,E,L,Q rational; |a|<=M. Coordinate axes/horizon excluded.
    """
    M: Fraction=Fraction(1)
    a: Fraction=Fraction(0)
    E: Fraction=Fraction(1)
    L: Fraction=Fraction(0)
    Q: Fraction=Fraction(0)
    def __post_init__(self):
        for n in ('M','a','E','L','Q'):object.__setattr__(self,n,Fraction(getattr(self,n)))
        if self.M<=0 or abs(self.a)>self.M or self.E<=0:raise ValueError('M>0, |a|<=M, E>0 required')
    def _expr(self,y,params,sin,cos):
        _,r,th,_,v,w,_=y;M,a,E,L,Q=params
        s=sin(th);c=cos(th);s2=s*s;c2=c*c
        D=r*r-2*M*r+a*a;P=E*(r*r+a*a)-a*L;K=Q+(L-a*E)**2
        Sigma=r*r+a*a*c2
        R=P*P-D*K;Theta=Q+c2*(a*a*E*E-L*L/s2)
        dr2=2*E*r*P-(r-M)*K
        dth2=-a*a*E*E*s*c+L*L*c/(s*s*s)
        dt=a*(L-a*E*s2)+(r*r+a*a)*P/D
        dp=L/s2-a*E+a*P/D
        return (dt,v,w,dp,dr2,dth2,Sigma),R,Theta,D
    def _guard(self,y,bits):
        r,th=y[1],y[2];D=r.square()-2*self.M*r+self.a*self.a
        if r.lower<=self.M or D.lo<=0 or th.lo<=0 or th.upper>=pi_interval(bits).lower or th.sin().lo<=0:
            raise ValueError('ray box not strictly in exterior BL chart')
    def interval_field(self,t,y,*,bits=128):
        y=_vec(y,7,bits);self._guard(y,bits)
        return self._expr(y,(self.M,self.a,self.E,self.L,self.Q),lambda x:x.sin(),lambda x:x.cos())[0]
    def interval_jacobian(self,t,y,*,bits=128):
        y=_vec(y,7,bits);self._guard(y,bits);zero=Interval.point(0,bits);one=Interval.point(1,bits)
        rows=[{} for _ in y]
        # All equations depend only on r,theta,v,w. Reuse stable interval AD.
        for j in (1,2,4,5):
            dy=tuple(DualInterval(x,one if i==j else zero) for i,x in enumerate(y))
            vals=self._expr(dy,(self.M,self.a,self.E,self.L,self.Q),lambda x:x.sin(),lambda x:x.cos())[0]
            for i,x in enumerate(vals):rows[i][j]=x.derivative
        return _csr(rows,bits)
    def interval_callbacks(self,*,bits=128):
        return (lambda t,y:self.interval_field(t,y,bits=bits),lambda t,y:self.interval_jacobian(t,y,bits=bits))
    def candidate_field(self,*,backend='cpu',gpu_device=None):
        xp=_backend(backend,gpu_device);params=tuple(map(float,(self.M,self.a,self.E,self.L,self.Q)))
        if not all(map(isfinite,params)) or params[0]<=0 or abs(params[1])>params[0] or params[2]<=0:raise ValueError('Kerr parameters outside FP64')
        def field(t,y):
            if y.shape!=(7,):raise ValueError('seven ray components required')
            r,th=y[1],y[2];M,a,*_=params;D=r*r-2*M*r+a*a
            if not bool(((r>M)&(D>0)&(th>0)&(th<pi)).item()):raise ValueError('outside BL chart')
            f=self._expr(y,params,xp.sin,xp.cos)[0]
            return _finite(xp.stack(f),xp)
        return field
    def trace(self,initial,*,backend='cpu',gpu_device=None,**kwargs):
        return integrate_rk45_dev(self.candidate_field(backend=backend,gpu_device=gpu_device),initial,backend=backend,gpu_device=gpu_device,**kwargs)
    def initial_enclosure(self,r,theta,*,radial_sign=1,polar_sign=1,t=0,phi=0,affine=0,bits=128):
        """Enclose null data for exact point r,theta and exact constants; not an arbitrary box existence test."""
        if radial_sign not in (-1,1) or polar_sign not in (-1,1):raise ValueError('branch signs must be +/-1')
        y=_vec((Fraction(t),Fraction(r),Fraction(theta),Fraction(phi),0,0,Fraction(affine)),7,bits);self._guard(y,bits)
        field,R,T,_=self._expr(y,(self.M,self.a,self.E,self.L,self.Q),lambda x:x.sin(),lambda x:x.cos())
        if field[0].lo<=0:raise ValueError('cannot prove future time orientation')
        if R.lo<0 or T.lo<0:raise ValueError('cannot prove real initial null velocities')
        return y[:4]+(radial_sign*R.sqrt(),polar_sign*T.sqrt(),y[6])
    def constraint_residuals(self,y,*,bits=128):
        y=_vec(y,7,bits);self._guard(y,bits)
        _,R,T,_=self._expr(y,(self.M,self.a,self.E,self.L,self.Q),lambda x:x.sin(),lambda x:x.cos())
        return y[4].square()-R,y[5].square()-T
    def covariant_momentum(self,y,*,bits=128):
        y=_vec(y,7,bits);self._guard(y,bits);r=y[1];D=r.square()-2*self.M*r+self.a*self.a
        return (Interval.point(-self.E,bits),y[4]/D,y[5],Interval.point(self.L,bits))


def grrt_frequency_dev(momentum,velocity,*,bits=128):
    """nu=-p_mu u^mu>0. Caller guarantees future-directed null p and unit timelike u."""
    p=_vec(momentum,4,bits);u=_vec(velocity,4,bits)
    nu=-sum((a*b for a,b in zip(p,u)),Interval.point(0,bits))
    if nu.lo<=0:raise ValueError('cannot establish positive comoving frequency')
    return nu


def _attenuation(tau,bits):
    # tau nonnegative rational, analytic tail avoids huge exponent work.
    if tau>=bits+4:return Interval(0,1,bits)
    return Interval.point(-tau,bits).exp()


def _transfer_point(i,j,a,h,bits):
    I=Interval.point(i,bits);J=Interval.point(j,bits)
    if a==0:return I+J*Interval.point(h,bits)
    if h==0:return I
    A=_attenuation(a*h,bits)
    # Bound the response as integral exp(-a s) ds; intersect with [0,h].
    B=(1-A)/Interval.point(a,bits) if Interval.point(a,bits).lo>0 else None
    if B is None:
        # Thin-cell lower bound h exp(-a h), upper h. Safe even below one ulp.
        B=Interval.bounds(h*A.lower,h,bits)
    else:
        B=Interval.bounds(max(Fraction(0),h*A.lower,B.lower),min(h,B.upper),bits)
    return I*A+J*B


@dataclass(frozen=True,slots=True)
class GRRTTransferDEVResult:
    intensity: Interval
    optical_depth: Interval
    status: str='DEV_GRRT_TRANSFER_PENDING'
    verification_certified: bool=False


def grrt_transfer_interval_dev(intensity,emissivity,absorption,affine_length,*,bits=128):
    """dI/dlambda=J-A I, nonnegative coefficients over entire physical segment.
    Bounds variable-coefficient solutions by constant extremal coefficients.
    Affine length may be interval; each extremal constant solution is monotone
    in length, so evaluate both endpoints. No scattering or stimulated gain.
    """
    I,J,A,h=_vec((intensity,emissivity,absorption,affine_length),4,bits)
    if min(I.lo,J.lo,A.lo,h.lo)<0:raise ValueError('nonnegative intensity/coefficient/length ranges required')
    low=[_transfer_point(I.lower,J.lower,A.upper,v,bits).lower for v in (h.lower,h.upper)]
    high=[_transfer_point(I.upper,J.upper,A.lower,v,bits).upper for v in (h.lower,h.upper)]
    return GRRTTransferDEVResult(Interval.bounds(max(Fraction(0),min(low)),max(high),bits),A*h)


def grrt_transfer_constant_dev(intensity,emissivity,absorption,affine_length):
    """FP64 constant-coefficient candidate, stable optically thin formula."""
    I,J,A,h=map(float,(intensity,emissivity,absorption,affine_length))
    if not all(map(isfinite,(I,J,A,h))) or min(I,J,A,h)<0:raise ValueError('finite nonnegative inputs required')
    tau=A*h
    if tau==0:out=I+J*h
    else:out=I*exp(-tau)+J*(-expm1(-tau)/A)
    if not isfinite(out):raise ArithmeticError('nonfinite intensity')
    return out


@dataclass(frozen=True,slots=True)
class KerrRaySegmentDEV:
    ray: KerrNullRayDEV
    proof: DenseSegmentProofDEV
    verification_certified: bool=False


def verify_kerr_segment_dev(ray,segment,initial,*,bits=128,**kwargs):
    """Bind the Stage67 dense proof to this exact ray model; null initial data are caller's responsibility."""
    if not isinstance(ray,KerrNullRayDEV):raise TypeError('KerrNullRayDEV required')
    field,jac=ray.interval_callbacks(bits=bits)
    return KerrRaySegmentDEV(ray,verify_dense_segment_dev(segment,initial,field,jac,bits=bits,**kwargs))


def grrt_observed_intensity_dev(invariant_intensity,observer_frequency,*,bits=128):
    I,nu=_vec((invariant_intensity,observer_frequency),2,bits)
    if I.lo<0 or nu.lo<=0:raise ValueError('nonnegative intensity and positive frequency required')
    return I*nu**3


def grrt_verified_segment_dev(ray,proof,intensity,velocity_interval,coefficients_interval):
    """Transport along a conditionally enclosed future-directed Kerr null ray.
    Uses Stage67 proof tube, not merely sampled states. Caller must establish
    null initial data, future orientation and normalized timelike fluid velocity.
    Callbacks velocity(T,Y), coefficients(T,Y,nu)->(j_nu,alpha_nu) enclose
    all local coefficients; include any interpolation/model uncertainty there.
    Output is invariant intensity, not observed I_nu. Process source->observer.
    """
    if not isinstance(ray,KerrNullRayDEV) or not isinstance(proof,KerrRaySegmentDEV) or proof.ray!=ray:
        raise ValueError('matching Kerr dense proof wrapper required')
    proof=proof.proof
    if not proof.inclusion_met or proof.uniform_error_upper is None:
        raise ValueError('successful conditional dense ray proof required')
    bits=proof.bits;s=proof.segment;P,_=s.enclose(s.t0,s.t1,bits=bits)
    if len(P)!=7 or len(proof.weights)!=7:raise ValueError('Kerr state dimensions required')
    Y=tuple(x.increase(proof.uniform_error_upper*w) for x,w in zip(P,proof.weights));ray._guard(Y,bits)
    T=Interval.bounds(s.t0,s.t1,bits);p=ray.covariant_momentum(Y,bits=bits)
    nu=grrt_frequency_dev(p,velocity_interval(T,Y),bits=bits)
    j,a=_vec(coefficients_interval(T,Y,nu),2,bits)
    if j.lo<0 or a.lo<0:raise ValueError('nonnegative comoving emissivity/absorption required')
    Sigma=Y[1].square()+ray.a**2*Y[2].cos().square()
    h=Sigma*Interval.point(s.t1-s.t0,bits)
    return grrt_transfer_interval_dev(intensity,j/nu.square(),nu*a,h,bits=bits)
