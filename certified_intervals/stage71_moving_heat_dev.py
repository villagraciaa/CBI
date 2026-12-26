"""Independent exact continuum heat certificate on moving 1D material cells.
Physical PDE u_t=(a u_x)_x+f. Outer endpoints fixed.
Prescribed interface motion with optional exact enthalpy jump. No free-boundary solve.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from bisect import bisect_right
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_residual_dev import (_row,_grid,_precision,_combine,_derivative,
    _product,_elevate,_same_trace,_eval)
from .core import Interval

@dataclass(frozen=True,slots=True)
class MovingHeatDEVResult:
    error_bound:F
    initial_bound:F
    residual_bound:F
    length_lower_bounds:tuple
    final_breakpoints:tuple
    final_values:tuple


def _column(z):return tuple((x,) for x in z)

def _limited(x):
    a=_grid(x)
    if max(len(a),len(a[0]))>9:raise ValueError('moving heat degree limit 8')
    _precision(a)
    return a


def _moving_heat_residual(candidates,diffusivities,sources,initials,positions,duration,interfaces,*,left,right,initial_tail_bound=0,bits=128,max_work=100_000_000,max_workspace_bytes=_CAP,_latent_heats=None,_melting_temperatures=None):
    """Tensor Bernstein data on s=t/T, q=(x-X_i(s))/L_i(s).
    Interfaces are time Bernstein controls, outer endpoints constant.
    Strictly positive length controls and diffusivity controls are sufficient
    admission conditions. Continuous comparison solution, exact conductive
    flux continuity, compatible Dirichlet data assumed. Returns final-time
    enclosures at physical positions. Resource proxies not bit complexity.
    """
    C=_nat(len(candidates),1,32);N=_nat(len(positions),0,100000);b=_nat(bits,32,256)
    if any(len(z)!=C for z in (diffusivities,sources,initials)) or len(interfaces)!=C+1:raise ValueError('cell count mismatch')
    if 1_500_000*C+1000*N>_nat(max_work,1):raise ValueError('moving heat work admission')
    _guard(max_workspace_bytes,24_000_000+2_000_000*C+4096*N)
    T,eps=map(_rational,(duration,initial_tail_bound))
    if T<=0 or eps<0:raise ValueError('invalid duration or tail')
    latent=(F(0),)*(C-1) if _latent_heats is None else tuple(map(_rational,_latent_heats))
    if len(latent)!=C-1 or any(x<0 for x in latent):raise ValueError("invalid latent heats")
    melt=None if _melting_temperatures is None else tuple(map(_rational,_melting_temperatures))
    if melt is not None and len(melt)!=C-1:raise ValueError("invalid melting temperatures")
    X=tuple(_column(_row(z)) for z in interfaces)
    if any(len(z)>9 for z in X):raise ValueError('moving heat degree limit 8')
    for z in X:_precision(z)
    if any(any(r[0]!=z[0][0] for r in z) for z in (X[0],X[-1])):raise ValueError('outer endpoints must be fixed')
    le,ri=map(_row,(left,right));_precision((le,));_precision((ri,))
    E0=F(0);envelopes=[];lengths=[];final=[];prev=None
    for i in range(C):
        L=_combine(((1,X[i+1]),(-1,X[i])));ell=min(row[0] for row in L)
        if ell<=0:raise ValueError('strict positive length controls required')
        lengths.append(ell)
        v,a,f=map(_limited,(candidates[i],diffusivities[i],sources[i]));u0=_row(initials[i]);_precision((u0,))
        if min(min(r) for r in a)<=0:raise ValueError('strict positive diffusivity controls required')
        vq=_derivative(v,1);flux=_product(a,vq) # physical flux = flux/L
        lv=tuple(r[0] for r in v);lf=_column(tuple(r[0] for r in flux))
        if not _same_trace(lv,le if prev is None else prev[0]):raise ValueError('temperature trace mismatch')
        if prev is not None:
            # previous numerator/current width =? cross multiply physical fluxes
            cross=_combine(((1,_product(prev[1],L)),(-1,_product(lf,prev[2]))))
            if latent[i-1]:
                # [a u_x] = -X_i'(s)*latent/T for enthalpy jump +latent.
                jump=_product(_product(prev[2],L),_derivative(X[i],0))
                cross=_combine(((1,cross),(-latent[i-1]/T,jump)))
            if any(any(row) for row in cross):raise ValueError('moving interface flux mismatch')
            if melt is not None and not _same_trace(lv,(melt[i-1],)):raise ValueError('melting temperature mismatch')
        prev=(tuple(r[-1] for r in v),_column(tuple(r[-1] for r in flux)),L)
        E0=max(E0,max(map(abs,_combine(((1,(v[0],)),(-1,(u0,))))[0])))
        # x_s = X_i' + q L'; R = L^2 (v_s - T f) - L x_s v_q - T (a v_q)_q
        velocity=_combine(((1,_derivative(X[i],0)),(1,_product(_derivative(L,0),((F(0),F(1)),)))))
        L2=_product(L,L)
        R=_combine(((1,_product(L2,_combine(((1,_derivative(v,0)),(-T,f))))),(-1,_product(_product(L,velocity),vq)),(-T,_derivative(flux,1))))
        envelopes.append(tuple((max(map(abs,r))/ell**2,) for r in R));final.append(v[-1])
    if not _same_trace(prev[0],ri):raise ValueError('right boundary mismatch')
    d=max(len(z) for z in envelopes)-1
    majorants=[_elevate(z,d,0) for z in envelopes]
    Er=sum((max(z[j][0] for z in majorants) for j in range(d+1)),F(0))/(d+1)
    E0+=eps;E=E0+Er;xs=tuple(z[-1][0] for z in X);out=[]
    for x in positions:
        if len(out)>=N:raise ValueError('position count mismatch')
        x=_rational(x)
        if not xs[0]<=x<=xs[-1]:raise ValueError('position outside final domain')
        i=min(C-1,bisect_right(xs,x)-1);val=_eval(final[i],(x-xs[i])/(xs[i+1]-xs[i]));err=F(0) if x in (xs[0],xs[-1]) else E
        out.append(Interval.bounds(val-err,val+err,b))
    if len(out)!=N:raise ValueError('position count mismatch')
    return MovingHeatDEVResult(E,E0,Er,tuple(lengths),xs,tuple(out))


def continuum_moving_heat_residual_dev(candidates,diffusivities,sources,initials,positions,duration,interfaces,*,left,right,initial_tail_bound=0,bits=128,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Continuous temperature and zero conductive flux jump on prescribed moving cells."""
    return _moving_heat_residual(candidates,diffusivities,sources,initials,positions,duration,interfaces,left=left,right=right,initial_tail_bound=initial_tail_bound,bits=bits,max_work=max_work,max_workspace_bytes=max_workspace_bytes)


def continuum_prescribed_stefan_residual_dev(candidates,diffusivities,sources,initials,positions,duration,interfaces,*,left,right,latent_heats,melting_temperatures,initial_tail_bound=0,bits=128,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Prescribed moving interfaces, capacity-normalized enthalpy jump +latent.
    Checks phase temperature and Rankine-Hugoniot flux identity exactly. The
    comparison solution must exist on the SAME given moving geometry with
    the same phase law; not a free-boundary existence or location certificate.
    Error bound follows from homogeneous difference transmission conditions.
    """
    return _moving_heat_residual(candidates,diffusivities,sources,initials,positions,duration,interfaces,left=left,right=right,initial_tail_bound=initial_tail_bound,bits=bits,max_work=max_work,max_workspace_bytes=max_workspace_bytes,_latent_heats=latent_heats,_melting_temperatures=melting_temperatures)
