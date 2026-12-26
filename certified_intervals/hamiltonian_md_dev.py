"""Development-only separable Hamiltonian dynamics and interval LJ checks.
No numerical or proof result is production certified. Coordinates stay unwrapped.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from operator import index
from .core import Interval
from .sparse_solvers_dev import _vec, RealIntervalCSR
from .dense_ode_dev import CubicHermiteSegmentDEV, verify_dense_trajectory_dev

@dataclass(frozen=True, slots=True)
class HamiltonianDEVResult:
    positions: object
    momenta: object
    time: float
    steps: int
    force_calls: int
    initial_energy: float | None
    final_energy: float | None
    max_energy_drift: float | None
    status: str = 'DEV_HAMILTONIAN_PENDING'
    verification_certified: bool = False


def _backend(backend, gpu_device):
    if backend == 'cpu':
        import numpy as xp
        if gpu_device is not None: raise ValueError('GPU device only with GPU backend')
    elif backend == 'gpu':
        import cupy as xp
        if gpu_device is not None: xp.cuda.Device(index(gpu_device)).use()
    else: raise ValueError('backend must be cpu or gpu')
    return xp


def _host(x, xp):
    return x if xp.__name__ == 'numpy' else xp.asnumpy(x)


def _finite(x, xp):
    if not bool(xp.all(xp.isfinite(x)).item()): raise ValueError('nonfinite state or callback')
    return x


def integrate_hamiltonian_dev(force, positions, momenta, masses, *, step, steps,
        t0=0., method='verlet', potential=None, backend='cpu', gpu_device=None,
        on_segment=None):
    """Autonomous separable H=p^T M^-1 p/2+V(q), force=-grad V.
    force(q) receives unwrapped q (N,d); masses are positive per particle.
    Fixed step; optional callback receives cubic phase-space reference, not exact flow.
    Returned arrays are host arrays. Callbacks must not mutate arguments.
    """
    xp=_backend(backend,gpu_device); h=float(step); t=float(t0); count=index(steps)
    if not isfinite(h) or h<=0 or not isfinite(t) or count<0 or not callable(force):
        raise ValueError('positive step, finite time, nonnegative step count and force required')
    if method not in ('verlet','yoshida4'): raise ValueError('unsupported method')
    if potential is not None and not callable(potential): raise TypeError('potential callback required')
    if on_segment is not None and not callable(on_segment): raise TypeError('segment callback required')
    q=_finite(xp.asarray(positions,dtype=xp.float64).copy(),xp)
    p=_finite(xp.asarray(momenta,dtype=xp.float64).copy(),xp)
    m=_finite(xp.asarray(masses,dtype=xp.float64),xp)
    if q.ndim!=2 or not all(q.shape) or p.shape!=q.shape or m.shape!=(q.shape[0],) or bool(xp.any(m<=0).item()):
        raise ValueError('shape (N,d), matching momenta and positive masses (N,) required')
    inv=1/m[:,None]; _finite(inv,xp)
    calls=0
    def evaluate(a):
        nonlocal calls
        f=_finite(xp.asarray(force(a),dtype=xp.float64),xp)
        if f.shape!=q.shape: raise ValueError('force shape mismatch')
        calls+=1
        return f.copy()
    def energy(a,b):
        if potential is None:return None
        e=float((xp.sum(b*b*inv)*0.5).item())+float(potential(a))
        if not isfinite(e): raise ValueError('nonfinite energy')
        return e
    def flat(a,b):return tuple(_host(xp.concatenate((a.ravel(),b.ravel())),xp).tolist())
    f=evaluate(q) if count else None
    initial=last=energy(q,p); drift=0. if initial is not None else None
    w=1/(2-2**(1/3)); coeff=(1.,) if method=='verlet' else (w,1-2*w,w)
    for _ in range(count):
        end=t+h
        if not isfinite(end) or end<=t: raise ValueError('time step not representable')
        if on_segment is not None:y0=flat(q,p);f0=flat(p*inv,f)
        for c in coeff:
            dt=c*h
            p=p+(dt*0.5)*f
            q=_finite(q+dt*p*inv,xp)
            f=evaluate(q)
            p=_finite(p+(dt*0.5)*f,xp)
        if on_segment is not None:
            on_segment(CubicHermiteSegmentDEV(t,end,y0,flat(q,p),f0,flat(p*inv,f)))
        t=end
        last=energy(q,p)
        if last is not None:drift=max(drift,abs(last-initial))
    return HamiltonianDEVResult(_host(q,xp),_host(p,xp),t,count,calls,initial,last,drift)


def wrap_positions_dev(positions,cell,*,backend='cpu',gpu_device=None):
    """Orthorhombic primary-cell display coordinates; do not use for dense proof."""
    xp=_backend(backend,gpu_device);q=_finite(xp.asarray(positions,dtype=xp.float64),xp)
    L=_finite(xp.asarray(cell,dtype=xp.float64),xp)
    if q.ndim!=2 or L.shape!=(q.shape[1],) or bool(xp.any(L<=0).item()):raise ValueError('invalid orthorhombic cell')
    return xp.mod(q,L)


class LennardJonesDEV:
    """Single-species, untruncated pair potential, optional orthorhombic nearest image.
    Bounded FP64 pair tiles; same physical formula independently evaluated in intervals.
    Periodic proofs reject image switches and collisions. No Ewald or cutoff model.
    """
    def __init__(self,epsilon=1,sigma=1,*,cell=None,backend='cpu',gpu_device=None,tile=64,max_pairs=1000000):
        self.epsilon=Fraction(epsilon);self.sigma=Fraction(sigma)
        self.cell=None if cell is None else tuple(map(Fraction,cell));self.tile=index(tile);self.max_pairs=index(max_pairs)
        if self.epsilon<=0 or self.sigma<=0 or not 1<=self.tile<=256 or self.max_pairs<0 or (self.cell is not None and (not self.cell or min(self.cell)<=0)):
            raise ValueError('positive LJ parameters, valid cell and bounded tile/pair budget required')
        self.xp=_backend(backend,gpu_device)
    def _shape(self,n,d):
        if n<1 or d<1 or (self.cell is not None and len(self.cell)!=d) or n*(n-1)//2>self.max_pairs:raise ValueError('invalid shape or pair budget exceeded')
    def evaluate(self,positions):
        xp=self.xp;q=_finite(xp.asarray(positions,dtype=xp.float64),xp)
        if q.ndim!=2:raise ValueError('positions must have shape (N,d)')
        n,d=q.shape;self._shape(n,d);L=None if self.cell is None else _finite(xp.asarray(tuple(map(float,self.cell))),xp)
        if L is not None and bool(xp.any(L<=0).item()):raise ValueError('cell underflows FP64')
        eps=float(self.epsilon);sig=float(self.sigma)
        if not isfinite(eps) or not isfinite(sig) or eps<=0 or sig<=0:raise ValueError('LJ parameters outside FP64')
        f=xp.zeros_like(q);e=xp.asarray(0.,dtype=xp.float64);b=self.tile
        for i in range(0,n,b):
            for j in range(i,n,b):
                a=q[i:i+b];c=q[j:j+b];delta=a[:,None,:]-c[None,:,:]
                mask=xp.arange(i,i+len(a))[:,None]<xp.arange(j,j+len(c))[None,:]
                if L is not None:
                    delta=delta-L*xp.floor(delta/L+0.5)
                    if bool(xp.any(mask[:,:,None] & (xp.abs(delta)>=L/2)).item()):raise ValueError('nearest-image boundary')
                r2=xp.sum(delta*delta,axis=2)
                if bool(xp.any(mask & ((r2<=0)|~xp.isfinite(r2))).item()):raise ValueError('collision or nonfinite distance')
                s=xp.where(mask,r2,1.);v=xp.where(mask,(sig*sig/s)**3,0.)
                e=e+xp.sum(4*eps*(v*v-v))
                z=(24*eps*(2*v*v-v)/s)[:,:,None]*xp.where(mask[:,:,None],delta,0.)
                f[i:i+len(a)]+=xp.sum(z,axis=1);f[j:j+len(c)]-=xp.sum(z,axis=0)
        _finite(f,xp);_finite(e,xp)
        return f,float(e.item())
    def force(self,q):return self.evaluate(q)[0]
    def potential(self,q):return self.evaluate(q)[1]
    def _interval_pairs(self,q,n,d,bits):
        self._shape(n,d);q=_vec(q,n*d,bits);zero=Interval.point(0,bits)
        eps=Interval.point(self.epsilon,bits);sig6=Interval.point(self.sigma**6,bits);sig12=Interval.point(self.sigma**12,bits)
        for i in range(n):
            for j in range(i+1,n):
                delta=[]
                for k in range(d):
                    z=q[i*d+k]-q[j*d+k]
                    if self.cell is not None:
                        L=self.cell[k];image=(z.midpoint/L+Fraction(1,2))//1
                        z=z-Interval.point(image*L,bits)
                        if z.lower<=-L/2 or z.upper>=L/2:raise ValueError('interval crosses nearest-image boundary')
                    delta.append(z)
                s=sum((z.square() for z in delta),zero)
                if s.lo<=0:raise ValueError('interval cannot exclude collision')
                inv=s.reciprocal();v=sig6*inv**3;v2=sig12*inv**6
                energy=4*eps*(v2-v);a=24*eps*(2*v2-v)*inv
                deriv=24*eps*(-14*v2+4*v)*inv.square()
                yield i,j,delta,energy,a,deriv
    def interval_evaluate(self,q,n,d,*,bits=128):
        n=index(n);d=index(d);self._shape(n,d);zero=Interval.point(0,bits);f=[zero]*(n*d);e=zero
        for i,j,delta,u,a,_ in self._interval_pairs(q,n,d,bits):
            e=e+u
            for k,z in enumerate(delta):
                v=a*z;f[i*d+k]=f[i*d+k]+v;f[j*d+k]=f[j*d+k]-v
        return tuple(f),e
    def interval_callbacks(self,masses,d,*,bits=128,max_jacobian_entries=65536):
        """Autonomous phase-space interval field/Jacobian for Stage67 dense proof."""
        masses=tuple(map(Fraction,masses));n=len(masses);d=index(d);self._shape(n,d);k=n*d
        if min(masses)<=0 or k*k+k>index(max_jacobian_entries):raise ValueError('mass or dense LJ Jacobian cap')
        inv=tuple(Interval.point(1/m,bits) for m in masses for _ in range(d));zero=Interval.point(0,bits)
        def field(t,y):
            y=_vec(y,2*k,bits);f,_=self.interval_evaluate(y[:k],n,d,bits=bits)
            return tuple(a*b for a,b in zip(y[k:],inv))+f
        def jacobian(t,y):
            y=_vec(y,2*k,bits);rows=[{} for _ in range(2*k)]
            for l,v in enumerate(inv):rows[l][k+l]=v
            def add(row,col,v):rows[row][col]=rows[row].get(col,zero)+v
            for i,j,z,_,a,ap in self._interval_pairs(y[:k],n,d,bits):
                for l in range(d):
                    for r in range(d):
                        v=2*ap*z[l]*z[r]+(a if l==r else zero)
                        il=i*d+l;jl=j*d+l;ir=i*d+r;jr=j*d+r
                        add(k+il,ir,v);add(k+il,jr,-v);add(k+jl,ir,-v);add(k+jl,jr,v)
            ptr=[0];cols=[];vals=[]
            for row in rows:
                for c,v in sorted(row.items()):cols.append(c);vals.append(v)
                ptr.append(len(cols))
            return RealIntervalCSR(tuple(ptr),tuple(cols),tuple(vals),bits)
        return field,jacobian


@dataclass(frozen=True,slots=True)
class HamiltonianEnergyDEVResult:
    initial_energy: Interval
    final_energy: Interval
    energy_change: Interval
    absolute_change_upper: Fraction
    verification_certified: bool=False
    status: str='DEV_HAMILTONIAN_ENERGY_PENDING'


def verify_hamiltonian_energy_dev(initial,final,masses,d,potential_interval,*,bits=128):
    """Independent endpoint energies for interval phase-space states (q,p)."""
    masses=tuple(map(Fraction,masses));d=index(d);k=len(masses)*d
    if not masses or d<1 or min(masses)<=0 or not callable(potential_interval):raise ValueError('positive masses, dimension and interval potential required')
    def energy(y):
        y=_vec(y,2*k,bits);v=potential_interval(y[:k]);v=_vec((v,),1,bits)[0]
        return v+sum((p.square()*Interval.point(1/(2*m),bits) for p,m in zip(y[k:],(m for m in masses for _ in range(d)))),Interval.point(0,bits))
    a=energy(initial);b=energy(final);delta=b-a
    return HamiltonianEnergyDEVResult(a,b,delta,delta.magnitude)


def verify_hamiltonian_trajectory_dev(segments,initial,model,masses,d,*,bits=128,max_jacobian_entries=65536,**kwargs):
    """Reuse Stage67 proof, including its strict tube and continuity assumptions."""
    if not isinstance(model,LennardJonesDEV):raise TypeError('LJ model required')
    f,j=model.interval_callbacks(masses,d,bits=bits,max_jacobian_entries=max_jacobian_entries)
    return verify_dense_trajectory_dev(segments,initial,f,j,bits=bits,**kwargs)
