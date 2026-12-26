"""Stage 71Q: bounded complex-system candidates and independent local proofs.
No runtime certification. FP64 finite-time diagnostics are not chaos proofs.
Use Stage71N streaming for independent MPI shards, never for coupled vertices.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as Q
from math import isfinite
from .core import Interval
from .quantum_primitives_dev import _q, _iv
from .graph_theory_dev import _int, _admit, _DSU
from .network_science_dev import _graph, _strength, NetworkSparseDEV
from .hamiltonian_md_dev import _backend, _host, _finite

_CAP=256*1024**2


def _steps(steps,burnin=0,*,items=1,max_work=100_000_000):
    s,b,m=map(_int,(steps,burnin,max_work))
    if s<1 or not 0<=b<s or m<1 or items*s>m:
        raise ValueError('step/burn-in/work budget exceeded')
    return s,b


def _precision(bits):
    b=_int(bits)
    if not 16<=b<=4096: raise ValueError('precision outside 16..4096 bits')
    return b


def _shape(x,ndim):
    sh=getattr(x,'shape',None)
    if sh is None or len(sh)!=ndim or any(_int(i)<1 for i in sh):
        raise ValueError('nonempty sized array required')
    if getattr(getattr(x,'dtype',None),'kind',None) not in ('b','i','u','f'):
        raise TypeError('real numeric array required')
    return tuple(map(_int,sh))


@dataclass(frozen=True,slots=True)
class LogisticFixedPointsDEV:
    points: tuple
    multipliers: tuple
    stability: tuple
    status: str='DEV_LOGISTIC_EXACT_PENDING'


def logistic_fixed_points_dev(r):
    """Exact point parameter 0<=r<=4; stability only from linear multiplier."""
    r=_q(r)
    if not 0<=r<=4: raise ValueError('r outside [0,4]')
    pts=(Q(0),);m=(r,)
    if r>1: pts+=(1-1/r,);m+=(2-r,)
    return LogisticFixedPointsDEV(pts,m,tuple('ATTRACTING_LINEAR' if abs(x)<1 else
        'REPELLING_LINEAR' if abs(x)>1 else 'NONHYPERBOLIC' for x in m))


def logistic_interval_dev(initial,r,*,steps=1,bits=128,max_work=100_000):
    """Exact interval range per discrete step for constant exact r in [0,4].
    Monotone on each side of 1/2; includes interior maximum when present.
    Outward fixed-grid rounding; enclosure can widen, not a shadowing proof.
    """
    bits=_precision(bits);s,_=_steps(steps,max_work=max_work)
    r=_q(r); x=_iv(initial,bits)
    if not 0<=r<=4 or x.lower<0 or x.upper>1:raise ValueError('r or state outside invariant interval')
    for _ in range(s):
        a,b=x.lower,x.upper;fa=r*a*(1-a);fb=r*b*(1-b)
        x=Interval.bounds(min(fa,fb),r/4 if a<=Q(1,2)<=b else max(fa,fb),bits)
    return x


@dataclass(frozen=True,slots=True)
class FiniteTimeDynamicsDEV:
    final: object
    exponent: object
    steps: int
    burnin: int
    status: str='DEV_FINITE_TIME_DIAGNOSTIC_PENDING'
    verification_certified: bool=False


def logistic_batch_dev(initial,parameters,*,steps=1000,burnin=100,backend='cpu',gpu_device=None,
                       max_workspace_bytes=_CAP,max_work=100_000_000):
    """One parameter per independent initial state; FP64 finite-time log growth.
    A zero represented derivative gives -inf, not a certified critical orbit.
    Return host arrays; no sample histories. MPI via rank-local streaming.
    """
    n,=_shape(initial,1)
    if _shape(parameters,1)!=(n,):raise ValueError('parameter shape mismatch')
    s,b=_steps(steps,burnin,items=n,max_work=max_work);_admit(max_workspace_bytes,256*n+4096)
    xp=_backend(backend,gpu_device);x=xp.asarray(initial,dtype=xp.float64).copy();r=xp.asarray(parameters,dtype=xp.float64)
    _finite(x,xp);_finite(r,xp)
    if bool(xp.any((x<0)|(x>1)|(r<0)|(r>4)).item()):raise ValueError('outside invariant interval')
    acc=xp.zeros_like(x);zero=xp.zeros(n,dtype=xp.bool_)
    for k in range(s):
        if k>=b:
            a=xp.abs(r*(1-2*x));zero|=a==0;acc+=xp.log(xp.where(a>0,a,1.))
        x=r*x*(1-x)
    _finite(x,xp);_finite(acc,xp)
    return FiniteTimeDynamicsDEV(_host(x,xp),_host(xp.where(zero,-xp.inf,acc/(s-b)),xp),s,b)


def chaotic_flow_batch_dev(initial,*,model='lorenz',parameters=None,step=.01,steps=1000,burnin=100,
                           backend='cpu',gpu_device=None,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Batched RK4 for state and one tangent vector, normalized each step.
    Dimensionless Lorenz (sigma,rho,beta) or Rossler (a,b,c). Fixed initial
    tangent e1, so directional finite-time exponent, not full Lyapunov spectrum
    or necessarily largest exponent. Finite-step/truncation error unverified.
    """
    n,d=_shape(initial,2)
    if d!=3 or model not in ('lorenz','rossler'):raise ValueError('three-component supported model required')
    h=float(step);s,b=_steps(steps,burnin,items=n,max_work=max_work)
    if not isfinite(h) or h<=0 or not isfinite(h*s) or h*(s-b)==0:raise ValueError('invalid timestep')
    a,c,e=map(float,parameters if parameters is not None else ((10,28,8/3) if model=='lorenz' else (.2,.2,5.7)))
    if not all(map(isfinite,(a,c,e))):raise ValueError('nonfinite parameters')
    _admit(max_workspace_bytes,4096*n+8192);xp=_backend(backend,gpu_device)
    x=_finite(xp.asarray(initial,dtype=xp.float64).copy(),xp);v=xp.zeros_like(x);v[:,0]=1
    acc=xp.zeros(n,dtype=xp.float64);bad=xp.zeros(n,dtype=xp.bool_)
    def field(x,v):
        X,Y,Z=x.T;U,V,W=v.T
        if model=='lorenz':
            return (xp.stack((a*(Y-X),X*(c-Z)-Y,X*Y-e*Z),axis=1),
                    xp.stack((a*(V-U),(c-Z)*U-V-X*W,Y*U+X*V-e*W),axis=1))
        return (xp.stack((-Y-Z,X+a*Y,c+Z*(X-e)),axis=1),
                xp.stack((-V-W,U+a*V,Z*U+(X-e)*W),axis=1))
    for k in range(s):
        f1,g1=field(x,v);f2,g2=field(x+h/2*f1,v+h/2*g1)
        f3,g3=field(x+h/2*f2,v+h/2*g2);f4,g4=field(x+h*f3,v+h*g3)
        x+=h/6*(f1+2*f2+2*f3+f4);v+=h/6*(g1+2*g2+2*g3+g4)
        scale=xp.max(xp.abs(v),axis=1);ok=(scale>0)&xp.isfinite(scale)
        safe=xp.where(ok,scale,1.);v/=safe[:,None]
        norm=xp.sqrt(xp.sum(v*v,axis=1));ok&=(norm>0)&xp.isfinite(norm)
        norm=xp.where(ok,norm,1.);v/=norm[:,None];bad|=~ok
        if k>=b:acc+=xp.log(safe)+xp.log(norm)
    if bool(xp.any(bad).item()):raise ArithmeticError('tangent growth unresolved')
    _finite(x,xp);_finite(acc,xp)
    return FiniteTimeDynamicsDEV(_host(x,xp),_host(_finite(acc/(h*(s-b)),xp),xp),s,b)


def cellular_automaton_dev(initial,rule,*,steps=1,backend='cpu',gpu_device=None,
                           max_workspace_bytes=_CAP,max_work=100_000_000):
    """Batched periodic elementary 1D cellular automata, Wolfram bit ordering.
    Exact binary updates, no history. Size >=3, one row per independent ring.
    """
    n,w=_shape(initial,2);rule=_int(rule)
    if w<3 or not 0<=rule<=255:raise ValueError('invalid ring width or rule')
    s,_=_steps(steps,items=n*w,max_work=max_work);_admit(max_workspace_bytes,64*n*w+4096)
    xp=_backend(backend,gpu_device);x=xp.asarray(initial)
    if bool(xp.any((x!=0)&(x!=1)).item()):raise ValueError('binary states required')
    x=x.astype(xp.uint8,copy=True)
    for _ in range(s):
        code=(xp.roll(x,1,axis=1)<<2)|(x<<1)|xp.roll(x,-1,axis=1)
        x=((xp.uint8(rule)>>code)&1).astype(xp.uint8,copy=False)
    return _host(x,xp)


def _network(op,initial,steps,work,max_workspace_bytes):
    if not isinstance(op,NetworkSparseDEV):raise TypeError('NetworkSparseDEV required')
    _graph(op.g,undirected=True,nonnegative=True,nonempty=True)
    n=op.g.n
    if _shape(initial,1)!=(n,):raise ValueError('state shape mismatch')
    s,_=_steps(steps,items=n+op.g.arc_count,max_work=work)
    # Include resident constructor estimate plus dynamics buffers before conversion.
    c=op.max_columns;E=op.g.arc_count
    _admit(min(op.cap,_int(max_workspace_bytes)),op.g.storage_bytes+160*(n+E)+256*n*c+128*c*c+8192+512*n)
    op._device();return s,op.xp


def _diffusion_controls(g,step,diffusivity):
    h,k=map(_q,(step,diffusivity));d=_strength(g)
    if h<=0 or k<0 or h*k*max(d,default=0)>1:raise ValueError('positive step, nonnegative diffusivity and h*k*maxdegree<=1 required')
    return h,k,d


def network_diffusion_dev(operator,initial,*,step,diffusivity=1,steps=1,
                          max_workspace_bytes=_CAP,max_work=100_000_000):
    """FP64 explicit Euler on symmetric nonnegative graph. Exact scheme is
    stochastic and nonexpansive under h*k*maxdegree<=1. No continuum claim.
    """
    s,xp=_network(operator,initial,steps,max_work,max_workspace_bytes)
    h,k,_=_diffusion_controls(operator.g,step,diffusivity);a=float(h*k)
    if not isfinite(a) or (h*k>0 and a==0):raise ValueError('unrepresentable step coefficient')
    x=_finite(operator._array(initial).copy(),xp)
    for _ in range(s):x-=a*operator.laplacian(x)
    return _host(_finite(x,xp),xp)


@dataclass(frozen=True,slots=True)
class NetworkDiffusionBoundDEV:
    residual_linf: Q
    endpoint_error_upper: Q
    mass_drift: Q
    status: str='DEV_NETWORK_DIFFUSION_PROOF_PENDING'
    verification_certified: bool=False


def verify_network_diffusion_step_dev(g,initial,candidate,*,step,diffusivity=1,
                                      initial_error=0,max_work=1_000_000,max_scalar_bits=4096):
    """Exact rational one-step residual against original integer weights.
    With true previous discrete state within initial_error in l-infinity,
    next endpoint error <= initial_error+residual. This is NOT ODE time error.
    Only exact point inputs, bounded scalar bit sizes; CPU proof.
    """
    _graph(g,undirected=True,nonnegative=True,nonempty=True);n=g.n
    if len(initial)!=n or len(candidate)!=n:raise ValueError('state length mismatch')
    _steps(1,items=n+g.arc_count,max_work=max_work)
    cap=_int(max_scalar_bits)
    if not 1<=cap<=4096:raise ValueError('invalid scalar bit cap')
    # Restrict values to dyadic points to bound cumulative exact arithmetic.
    def q(z):
        v=_q(z);d=v.denominator
        if max(v.numerator.bit_length(),d.bit_length())>cap or d&(d-1):raise ValueError('bounded dyadic point required')
        return v
    h,k=q(step),q(diffusivity);err=q(initial_error)
    if err<0:raise ValueError('negative initial error')
    # conservative logical estimate for dyadic Fraction workspace including bit lengths
    g._guard((2048+16*cap)*n+8192)
    h,k,d=_diffusion_controls(g,h,k);x=tuple(q(z) for z in initial);y=tuple(q(z) for z in candidate)
    a=h*k;r=Q(0)
    for u in range(n):
        L=sum((g.weights[j]*(x[u]-x[g.indices[j]]) for j in range(g.indptr[u],g.indptr[u+1])),Q(0))
        r=max(r,abs(y[u]-x[u]+a*L))
    return NetworkDiffusionBoundDEV(r,err+r,sum(y,Q(0))-sum(x,Q(0)))


@dataclass(frozen=True,slots=True)
class KuramotoDEVResult:
    phase: object
    order_parameter: float
    status: str='DEV_KURAMOTO_PENDING'
    verification_certified: bool=False


def network_kuramoto_dev(operator,initial,frequencies,*,step,coupling=1,steps=1,
                        max_workspace_bytes=_CAP,max_work=100_000_000):
    """Unnormalized weighted Kuramoto RK4; angles radians, frequency/coupling
    inverse time. Identity sin(y-x)=sin(y)cos(x)-cos(y)sin(x) uses two SpMVs.
    Returned phases unwrapped. Finite-time order diagnostic, no lock proof.
    """
    s,xp=_network(operator,initial,steps,max_work,max_workspace_bytes)
    h,K=map(float,(step,coupling));n=operator.g.n
    if _shape(frequencies,1)!=(n,) or not isfinite(h) or h<=0 or not isfinite(K):raise ValueError('invalid frequency/step/coupling')
    x=_finite(operator._array(initial).copy(),xp);w=_finite(operator._array(frequencies),xp)
    def f(y):
        si=xp.sin(y);co=xp.cos(y)
        return w+K*(co*(operator.A@si)-si*(operator.A@co))
    for _ in range(s):
        a=f(x);b=f(x+h/2*a);c=f(x+h/2*b);d=f(x+h*c)
        x+=h/6*(a+2*b+2*c+d)
    _finite(x,xp);R=float(xp.hypot(xp.mean(xp.cos(x)),xp.mean(xp.sin(x))).item())
    return KuramotoDEVResult(_host(x,xp),R)


def network_site_percolation_dev(g,active,*,max_work=10_000_000):
    """Exact induced active-site connectivity, unweighted structural topology
    (zero-weight edges count). Returns (active_count,component_count,largest).
    One supplied realization only; no infinite-size threshold inference.
    """
    _graph(g,undirected=True);n=g.n
    if len(active)!=n:raise ValueError('mask length mismatch')
    _steps(1,items=n+g.arc_count,max_work=max_work);g._guard(64*n+4096)
    mask=bytearray(n)
    for i,v in enumerate(active):
        if v not in (0,1):raise ValueError('binary mask required')
        mask[i]=int(v)
    count=sum(mask);components=count;largest=int(count>0);d=_DSU(n)
    for u,v,_ in g.arcs():
        if u<v and mask[u] and mask[v] and d.join(u,v):
            components-=1;largest=max(largest,d.size[d.find(u)])
    return count,components,largest
