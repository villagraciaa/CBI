"""Stage 71F: complementary physics primitives. DEV only; no runtime certification.
Reuse existing operators and exact interval functions. Consistent caller units.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import islice
from math import isfinite, prod
from operator import index
from .core import Interval
from .complex import ComplexBall
from .linalg import Matrix
from .sparse_solvers_dev import RealIntervalCSR
from .distributed_proofs_dev import distributed_sparse_krawczyk_dev
from .classical_mechanics_dev import _array
from .electrodynamics_dev import _curl, _div, _points, _shape, _fp, _q, _cross
from .hamiltonian_md_dev import _backend, _finite
from .fluid_mhd_dev import PeriodicFluidDEV
from .thermodynamics_dev import VanDerWaalsHelmholtzDEV, verify_phase_coexistence_dev
from .statistical_physics_dev import _positive_divide, _scale, _exp_negative
from .quantum_primitives_dev import _iv


def _bounded(values, cap):
    cap=index(cap)
    if cap<1: raise ValueError('positive cap required')
    vals=tuple(islice(values,cap+1))
    if not 0<len(vals)<=cap: raise ValueError('empty input or cap exceeded')
    return vals


def _positive(x,bits):
    a=_iv(x,bits)
    if a.lo<=0: raise ValueError('strictly positive interval required')
    return a


def _dense_csr(rows,bits):
    n=len(rows)
    if not n or any(len(row)!=n for row in rows): raise ValueError('square rows required')
    return RealIntervalCSR(tuple(i*n for i in range(n+1)),tuple(range(n))*n,
                           tuple(a for row in rows for a in row),bits)


@dataclass(frozen=True,slots=True)
class ImplicitMidpointDEVResult:
    state: object
    iterations: int
    residual: float
    status: str='DEV_IMPLICIT_MIDPOINT_PENDING'
    verification_certified: bool=False


def implicit_midpoint_dev(initial,field,jacobian,*,step,tolerance=1e-12,maxiter=32,max_dof=256):
    """Autonomous real field, in canonical phase coordinates for Hamiltonian use.
    Local Newton candidate, no automatic symplecticity for non-Hamiltonian fields.
    """
    import numpy as np
    x=_array(initial);h=float(step);tol=float(tolerance);cap=index(maxiter)
    if x.ndim!=1 or not 0<x.size<=index(max_dof) or not isfinite(h) or h==0 or not isfinite(tol) or tol<=0 or cap<1:
        raise ValueError('invalid midpoint controls')
    n=x.size;z=_array(x+h*_array(field(x),(n,)),(n,));eye=np.eye(n)
    for it in range(cap+1):
        m=(x+z)*.5;r=_array(z-x-h*_array(field(m),(n,)),(n,));err=float(np.max(np.abs(r)))
        if err<=tol:return ImplicitMidpointDEVResult(z,it,err)
        if it==cap:break
        J=eye-h*.5*_array(jacobian(m),(n,n));z=_array(z-np.linalg.solve(J,r),(n,))
    raise ArithmeticError('midpoint Newton budget exhausted')


def verify_implicit_midpoint_dev(initial,box,field,jacobian,*,step,bits=128,max_dof=64):
    """Conditional local root of z-x-h f((x+z)/2)=0 for each initial x.
    C1 field on neighborhood of all midpoint boxes; interval callbacks required.
    Calls inherited Krawczyk; does not bound time truncation.
    """
    import numpy as np
    X=tuple(_iv(v,bits) for v in _bounded(initial,max_dof));Z=tuple(_iv(v,bits) for v in _bounded(box,max_dof));n=len(X)
    if len(Z)!=n or Q(step)==0:raise ValueError('shape/step')
    h=Interval.point(step,bits);one=Interval.point(1,bits);zero=Interval.point(0,bits)
    center=tuple(Interval((v.lo+v.hi)//2,(v.lo+v.hi)//2,bits) for v in Z)
    mid=tuple((a+b)/2 for a,b in zip(X,Z));mc=tuple((a+b)/2 for a,b in zip(X,center))
    f=tuple(_iv(v,bits) for v in _bounded(field(mc),n))
    if len(f)!=n:raise ValueError('field length')
    J=tuple(tuple(_iv(v,bits) for v in _bounded(row,n)) for row in _bounded(jacobian(mid),n))
    if len(J)!=n or any(len(row)!=n for row in J):raise ValueError('Jacobian dimensions')
    A=tuple(tuple((one if i==j else zero)-h*J[i][j]/2 for j in range(n)) for i in range(n))
    inverse=np.linalg.inv(np.array([[float(v.midpoint) for v in row] for row in A]));_finite(inverse,np)
    scale=1<<bits
    def exact_point(v):
        k=(Q(float(v))*scale).__floor__();return Interval(k,k,bits)
    R=_dense_csr(tuple(tuple(exact_point(v) for v in row) for row in inverse),bits)
    F=tuple(z-x-h*a for z,x,a in zip(center,X,f))
    return distributed_sparse_krawczyk_dev(R,_dense_csr(A,bits),F,Z,backend='cpu')


@dataclass(frozen=True,slots=True)
class EulerSplitDEVResult:
    state: object
    sweep_steps: tuple
    sweep_speeds: tuple
    status: str='DEV_EULER_SPLIT_PENDING'
    verification_certified: bool=False


def periodic_euler_split_dev(U,spacing,*,dt,gamma='5/3',backend='cpu',gpu_device=None,max_cells=1000000):
    """Periodic 2D/3D Euler cell averages (...,5), dimension split Strang.
    Each line reuses Stage71 Rusanov flux and SSPRK2 with global frozen speed
    per sweep. Fixed caller dt; reject when CFL or stage positivity fails.
    No MHD use. Returned steps and speeds are required for discrete replay.
    """
    xp=_backend(backend,gpu_device);A=xp.asarray(U);d=A.ndim-1
    ds=tuple(Q(x) for x in spacing);h=float(dt)
    if d not in (2,3) or len(ds)!=d or min(ds)<=0 or A.shape[-1]!=5 or min(A.shape[:-1])<2 or prod(A.shape[:-1])>index(max_cells) or not isfinite(h) or h<=0 or xp.iscomplexobj(A):raise ValueError('invalid Euler grid')
    A=_finite(xp.asarray(A,dtype=xp.float64),xp)
    # Cyclic palindrome: half sweeps, full last direction, reverse half sweeps.
    order=[(j,h*.5) for j in range(d-1)]+[(d-1,h)]+[(j,h*.5) for j in range(d-2,-1,-1)]
    speeds=[]
    for j,hs in order:
        # Reorder momentum components so Stage71 x flux is direction j.
        perm=list(range(5));perm[1],perm[1+j]=perm[1+j],perm[1]
        X=xp.moveaxis(A,j,0)[...,perm];sh=X.shape;n=sh[0];X=X.reshape(n,-1,5)
        solver=PeriodicFluidDEV(ds[j],gamma=gamma,backend=backend,gpu_device=gpu_device,max_cells=max_cells)
        def flux(Y):
            f,s=solver._flux(Y.reshape(-1,5));return f.reshape(Y.shape),s
        F,a0=flux(X);alpha=1.1*a0
        if not isfinite(alpha) or alpha<=0 or Q(hs)*Q(alpha)>ds[j]:raise ArithmeticError('split sweep CFL failed')
        Y=solver._euler(X,F,hs,alpha);FY,a1=flux(Y)
        if a1>alpha:raise ArithmeticError('split sweep stage speed exceeded')
        Z=solver._euler(Y,FY,hs,alpha);flux(Z);W=_finite((X+Z)*.5,xp);flux(W)
        A=xp.moveaxis(W.reshape(sh)[...,perm],0,j);speeds.append(alpha)
    return EulerSplitDEVResult(A,tuple(hs for _,hs in order),tuple(speeds))


def verify_euler_split_dev(U,spacing,sweep_steps,sweep_speeds,*,gamma='5/3',candidate=None,bits=128,max_cells=4096):
    """Compose inherited line-by-line interval SSPRK2 replay, prescribed steps/speeds.
    Returns rectangular state enclosure and optional max candidate error.
    All exact intermediate states included; interval wrapping may reject wide boxes.
    """
    import numpy as np
    if hasattr(U,'__cuda_array_interface__'):raise ValueError('explicit host proof data required')
    A=np.asarray(U,dtype=object);d=A.ndim-1;ds=tuple(Q(v) for v in spacing)
    if d not in (2,3) or A.shape[-1]!=5 or len(ds)!=d or min(ds)<=0 or min(A.shape[:-1])<2 or prod(A.shape[:-1])>index(max_cells):raise ValueError('invalid proof grid')
    order=tuple(range(d-1))+(d-1,)+tuple(range(d-2,-1,-1));hs=tuple(Q(v) for v in sweep_steps);alpha=tuple(Q(v) for v in sweep_speeds)
    if len(hs)!=len(order) or len(alpha)!=len(order) or min(hs)<=0 or min(alpha)<=0:raise ValueError('invalid sweep controls')
    A=np.array([_iv(v.item() if hasattr(v,'item') else v,bits) for v in A.flat],dtype=object).reshape(A.shape)
    for j,h,a in zip(order,hs,alpha):
        perm=list(range(5));perm[1],perm[1+j]=perm[1+j],perm[1]
        X=np.moveaxis(A,j,0)[...,perm];sh=X.shape;n=sh[0];X=X.reshape(n,-1,5);Y=np.empty_like(X)
        solver=PeriodicFluidDEV(ds[j],gamma=gamma,max_cells=max_cells)
        for k in range(X.shape[1]):
            result=solver.verify_step(X[:,k,:],h,a,bits=bits,max_cells=max_cells);Y[:,k,:]=np.asarray(result.enclosure,dtype=object)
        A=np.moveaxis(Y.reshape(sh)[...,perm],0,j)
    err=None
    if candidate is not None:
        if hasattr(candidate,'__cuda_array_interface__'):raise ValueError('explicit host proof data required')
        C=np.asarray(candidate,dtype=object)
        if C.shape!=A.shape:raise ValueError('candidate shape')
        err=max((v-_iv(c.item() if hasattr(c,'item') else c,bits)).magnitude for v,c in zip(A.flat,C.flat))
    return A,err


def constrained_induction_step_dev(B,emf,*,dt,inverse_spacing,backend='cpu',gpu_device=None,max_cells=1000000):
    """Face B, edge electric field/EMF. B1=B-h curl+ EMF; CT induction only.
    Caller supplies physically consistent EMF, no fluid or energy coupling.
    """
    xp=_backend(backend,gpu_device);B=_fp(B,xp);sh=_shape(B,max_cells);E=_fp(emf,xp,sh)
    h=float(dt);s=tuple(float(v) for v in inverse_spacing)
    if len(s)!=3 or not all(isfinite(v) and v>0 for v in (h,*s)):raise ValueError('invalid controls')
    return _finite(B-h*_curl(E,s,True,xp),xp)


def verify_constrained_induction_dev(B,emf,candidate,*,dt,inverse_spacing,max_cells=16384):
    """Exact rational replay and divergence preservation, point host data."""
    import numpy as np
    if hasattr(B,'__cuda_array_interface__'):raise ValueError('explicit host proof data required')
    B=np.asarray(B,dtype=object);sh=_shape(B,max_cells);B=_points(B,np);E=_points(emf,np,sh);C=_points(candidate,np,sh)
    h=_q(dt);s=tuple(_q(v) for v in inverse_spacing)
    if len(s)!=3 or min(s)<=0 or h<=0:raise ValueError('invalid controls')
    exact=B-h*_curl(E,s,True,np);delta=_div(exact,s,True,np)-_div(B,s,True,np)
    if any(delta.flat):raise ArithmeticError('discrete curl identity failure')
    return (max(map(abs,(C-exact).flat)),max(map(abs,(_div(C,s,True,np)-_div(B,s,True,np)).flat)))


def material_maxwell_step_dev(E,B,epsilon,mu,*,dt,inverse_spacing,current=None,backend='cpu',gpu_device=None,max_cells=1000000):
    """Periodic Yee with static positive diagonal material arrays, E edges/B faces.
    epsilon and mu have same shape as fields; scalar broadcasting intentionally excluded.
    Conservative CFL based on minimum epsilon and mu, no PML/dispersion.
    """
    xp=_backend(backend,gpu_device);E=_fp(E,xp);sh=_shape(E,max_cells);B=_fp(B,xp,sh)
    e=_fp(epsilon,xp,sh);m=_fp(mu,xp,sh);J=xp.zeros_like(E) if current is None else _fp(current,xp,sh)
    h=float(dt);s=tuple(float(v) for v in inverse_spacing)
    emin=float(xp.min(e).item());mmin=float(xp.min(m).item())
    if len(s)!=3 or not all(isfinite(v) and v>0 for v in (h,*s,emin,mmin)) or Q(h)**2*sum(Q(v)**2 for v in s)>=Q(emin)*Q(mmin):raise ValueError('material CFL or positivity')
    B1=_finite(B-h*_curl(E,s,True,xp),xp);E1=_finite(E+h*(_curl(B1/m,s,False,xp)-J)/e,xp)
    return E1,B1


def verify_material_maxwell_dev(E,B,epsilon,mu,candidate_E,candidate_B,*,dt,inverse_spacing,current=None,max_cells=16384):
    """Point rational exact discrete replay; energy/source identity and Gauss change.
    Returns (E error,B error,divB drift,divD+dt divJ drift,energy-balance error)
    for candidate, unweighted infinity field residuals and volume-scaled energy.
    """
    import numpy as np
    if hasattr(E,'__cuda_array_interface__'):raise ValueError('host proof data required')
    sh=_shape(np.asarray(E,dtype=object),max_cells);E=_points(E,np);B=_points(B,np,sh);e=_points(epsilon,np,sh);m=_points(mu,np,sh)
    J=np.full(sh,Q(0),dtype=object) if current is None else _points(current,np,sh)
    C=_points(candidate_E,np,sh);D=_points(candidate_B,np,sh);h=_q(dt);s=tuple(_q(v) for v in inverse_spacing)
    if len(s)!=3 or min(s)<=0 or min(e.flat)<=0 or min(m.flat)<=0 or h<=0 or h*h*sum(v*v for v in s)>=min(e.flat)*min(m.flat):raise ValueError('material CFL or positivity')
    B1=B-h*_curl(E,s,True,np);E1=E+h*(_curl(B1/m,s,False,np)-J)/e
    def balance(X,Y):
        B2=Y-h*_curl(X,s,True,np)
        return (sum((e*(X*X-E*E)+(Y*B2-B*Y)/m).flat)/2+h*sum((J*(X+E)).flat)/2)/prod(s)
    if balance(E1,B1)!=0:raise ArithmeticError('exact material energy identity failed')
    return (max(map(abs,(C-E1).flat)),max(map(abs,(D-B1).flat)),max(map(abs,(_div(D,s,True,np)-_div(B,s,True,np)).flat)),max(map(abs,(_div(e*(C-E),s,False,np)+h*_div(J,s,False,np)).flat)),abs(balance(C,D)))


def fresnel_normal_dev(epsilon1,mu1,epsilon2,mu2,*,bits=128):
    """Normal incidence lossless positive isotropic half-spaces; E reflection/transmission, power R,T.
    Impedance Z=sqrt(mu/epsilon). No absorbing, magnetic-negative or oblique media.
    """
    z1=(_positive(mu1,bits)/_positive(epsilon1,bits)).sqrt();z2=(_positive(mu2,bits)/_positive(epsilon2,bits)).sqrt()
    r=(z2-z1)/(z2+z1);t=2*z2/(z1+z2)
    return r,t,r.square(),4*z1*z2/(z1+z2).square()


def schrodinger_dirichlet_1d_dev(potential,spacing,*,mass=1,hbar=1,bits=128,max_points=100000):
    """Real 1D centered FD Hamiltonian on n interior sites, zero Dirichlet ends.
    Returns inherited RealIntervalCSR; exact operator discretization not continuum eigenvalues.
    """
    V=tuple(_iv(x,bits) for x in _bounded(potential,max_points));n=len(V)
    k=_positive(hbar,bits).square()/(2*_positive(mass,bits)*_positive(spacing,bits).square())
    ptr=[0];cols=[];data=[]
    for i,v in enumerate(V):
        if i:cols.append(i-1);data.append(-k)
        cols.append(i);data.append(2*k+v)
        if i+1<n:cols.append(i+1);data.append(-k)
        ptr.append(len(cols))
    return RealIntervalCSR(tuple(ptr),tuple(cols),tuple(data),bits)


def rectangular_barrier_dev(energy,height,width,*,mass=1,hbar=1,bits=128):
    """Exact 1D equal-lead rectangular barrier flux probabilities. E>0,V>=0,L>=0.
    Separate E<V, E>V and exact equality; threshold-spanning input rejected.
    Bound sinh argument for finite work. No numerical propagation.
    """
    E=_positive(energy,bits);V=_iv(height,bits);L=_iv(width,bits);m=_positive(mass,bits);hb=_positive(hbar,bits)
    if V.lo<0 or L.lo<0:raise ValueError('nonnegative barrier height/width')
    D=V-E
    if D.lo==D.hi==0:
        factor=m*V*L.square()/(2*hb.square())
    elif D.lo>0:
        x=(2*m*D).sqrt()*L/hb
        if x.upper>4096:raise ValueError('barrier hyperbolic argument cap')
        factor=V.square()*x.sinh().square()/(4*E*D)
    elif D.hi<0:
        x=(2*m*(-D)).sqrt()*L/hb
        factor=V.square()*x.sin().square()/(4*E*(-D))
    else:raise ValueError('split energy box at barrier threshold')
    T=_positive_divide(Interval.point(1,bits),1+factor);return T,1-T


def lindblad_rhs_dev(rho,H,jumps,*,hbar=1,backend='cpu',gpu_device=None,max_dimension=128,max_jumps=64):
    """Finite-dimensional GKSL derivative. Jump operators include sqrt(rate).
    Exact Hermitian H required as represented in FP64; no numerical CPTP claim.
    """
    xp=_backend(backend,gpu_device);r=xp.asarray(rho,dtype=xp.complex128);A=xp.asarray(H,dtype=xp.complex128);hb=float(hbar)
    if r.ndim!=2 or r.shape[0]!=r.shape[1] or not 0<r.shape[0]<=index(max_dimension) or A.shape!=r.shape or not isfinite(hb) or hb<=0:raise ValueError('invalid density/Hamiltonian')
    _finite(r,xp);_finite(A,xp)
    if not bool(xp.all(A==A.conj().T).item()):raise ValueError('Hermitian H required')
    out=(-1j/hb)*(A@r-r@A)
    cap=index(max_jumps)
    if cap<0:raise ValueError('jump cap')
    for i,L in enumerate(islice(jumps,cap+1)):
        if i==cap:raise ValueError('jump cap exceeded')
        L=_finite(xp.asarray(L,dtype=xp.complex128),xp)
        if L.shape!=r.shape:raise ValueError('jump shape')
        K=L.conj().T@L;out+=L@r@L.conj().T-(K@r+r@K)*.5
    return _finite(out,xp)


def amplitude_damping_qubit_dev(rho:Matrix,rate,time,*,max_argument=4096):
    """Exact analytic zero-temperature qubit amplitude damping channel.
    Basis |0> ground, |1> excited. Conditional CPTP for physical input rho.
    Rectangular interval output does not assert each enclosed matrix physical.
    """
    if not isinstance(rho,Matrix) or rho.nrows!=2 or rho.ncols!=2:raise ValueError('2x2 Matrix required')
    bits=rho.bits;g=_iv(rate,bits);t=_iv(time,bits)
    if g.lo<0 or t.lo<0:raise ValueError('nonnegative rate/time')
    x=g*t
    if x.upper>index(max_argument):raise ValueError('exponential cap')
    a=(-x).exp();b=(-x/2).exp();r=rho.rows
    # ComplexBall multiplication expects a complex or scalar; lift intervals explicitly.
    if isinstance(r[0][0],ComplexBall):
        z=Interval.point(0,bits);a=ComplexBall(a,z);b=ComplexBall(b,z)
    return Matrix([[r[0][0]+(1-a)*r[1][1],b*r[0][1]],[b*r[1][0],a*r[1][1]]],bits=bits)


@dataclass(frozen=True,slots=True)
class GlobalVanDerWaalsDEVResult:
    local: object
    global_minima_conditions: bool
    status: str='DEV_VDW_GLOBAL_PROOF_PENDING'
    verification_certified: bool=False


def verify_vdw_global_coexistence_dev(eos,T,liquid,gas,*,bits=128):
    """For analytic VdW a,b>0 and positive coex pressure only. Two distinct
    strict local minima at equal Gibbs energy imply both global minima:
    derivative numerator is cubic, at least one intervening stationary point;
    no more stationary points; f+p*v diverges at both ends v>b.
    """
    if type(eos) is not VanDerWaalsHelmholtzDEV or eos.a<=0 or eos.b<=0:raise ValueError('analytic positive VdW model required')
    r=verify_phase_coexistence_dev(eos.free_energy,eos.gradient,T,liquid,gas,bits=bits)
    ok=bool(r.local_root_conditions and r.locally_stable_branches and r.pressure is not None and r.pressure.lo>0)
    return GlobalVanDerWaalsDEVResult(r,ok)


def ideal_mixture_chemical_potentials_dev(amounts,standard_mu,temperature,pressure,*,gas_constant=1,reference_pressure=1,bits=128,max_species=1024):
    """Ideal gas mixture, positive component amounts and p,T. mu_i=mu_i0(T)+RT log(y_i p/p0).
    Standard chemical potentials are caller inputs at T. No nonideal or absent-species limits.
    """
    n=tuple(_positive(v,bits) for v in _bounded(amounts,max_species));u=tuple(_iv(v,bits) for v in _bounded(standard_mu,max_species))
    if len(n)!=len(u):raise ValueError('species mismatch')
    N=sum(n,Interval.point(0,bits));RT=_positive(temperature,bits)*_positive(gas_constant,bits);p=_positive(pressure,bits)/_positive(reference_pressure,bits)
    return tuple(a+RT*(p*_positive_divide(v,N)).log() for v,a in zip(n,u))


def verify_ideal_reaction_bracket_dev(amounts,stoichiometry,standard_mu,T,p,extent,*,gas_constant=1,reference_pressure=1,bits=128,max_species=1024,maxiter=256,tolerance='1e-12'):
    """One ideal-gas reaction at fixed T,p, strictly positive species over extent bracket.
    Point rational amounts, stoichiometry, T,p and standard mu. Affinity A=sum nu mu.
    A'=RT(sum nu²/n-(sum nu)²/N)>0 for nonproportional nu,n0.
    Strict endpoint signs and monotonicity establish unique interior minimizer.
    Stop on ambiguous interval sign; retain rigorous enclosing bracket.
    """
    n=tuple(Q(v) for v in _bounded(amounts,max_species));nu=tuple(Q(v) for v in _bounded(stoichiometry,max_species));u=tuple(Q(v) for v in _bounded(standard_mu,max_species))
    l,r=map(Q,extent);tol=Q(tolerance);cap=index(maxiter);T,p,gas_constant,reference_pressure=map(Q,(T,p,gas_constant,reference_pressure))
    if len(n)!=len(nu) or len(n)!=len(u) or l>=r or tol<=0 or cap<0 or min(T,p,gas_constant,reference_pressure)<=0:raise ValueError('reaction controls')
    if any(min(a+b*l,a+b*r)<=0 for a,b in zip(n,nu)):raise ValueError('extent leaves positive amounts')
    nl=tuple(a+b*l for a,b in zip(n,nu))
    if not any(v*nl[0]!=nu[0]*a for v,a in zip(nu,nl)):raise ValueError('strict convexity not established')
    def affinity(x):
        mu=ideal_mixture_chemical_potentials_dev(tuple(a+b*x for a,b in zip(n,nu)),u,T,p,gas_constant=gas_constant,reference_pressure=reference_pressure,bits=bits,max_species=max_species)
        return sum((a*b for a,b in zip(nu,mu)),Interval.point(0,bits))
    if affinity(l).hi>=0 or affinity(r).lo<=0:raise ValueError('strict affinity bracket not established')
    for _ in range(cap):
        if r-l<=tol:break
        mid=(l+r)/2;a=affinity(mid)
        if a.hi<0:l=mid
        elif a.lo>0:r=mid
        else:break
    return Interval.bounds(l,r,bits)


def harmonic_oscillator_ensemble_dev(spacing,temperature,*,boltzmann=1,bits=128):
    """Infinite exact quantum oscillator E_n=(n+1/2)*spacing, n>=0.
    Geometric summation, no state truncation. Positive gap and temperature.
    Returns logZ,F,U,S,Cv. Fail if 1-exp(-x) not separated from zero.
    """
    d=_positive(spacing,bits);T=_positive(temperature,bits);k=_positive(boltzmann,bits);tau=k*T;x=d/tau
    q=_exp_negative(x.lower,x.upper,bits);den=1-q
    if den.lo<=0:raise ArithmeticError('oscillator denominator unresolved; increase precision')
    occ=_positive_divide(q,den);logZ=-x/2-den.log();F=d/2+tau*den.log();U=d*(Interval.point(Q(1,2),bits)+occ)
    S=k*(x*occ-den.log());Cv=k*x.square()*occ*(1+occ)
    return logZ,F,U,S,Cv


def microcanonical_window_dev(energies,lower,upper,*,degeneracies=None,boltzmann=1,bits=128,max_states=100000):
    """Finite point-energy closed window [lower,upper]. Counts exact microstates.
    Returns count, entropy k log(count), mean energy. Empty windows rejected.
    No derivative temperature or thermodynamic limit claim.
    """
    E=tuple(Q(v) for v in _bounded(energies,max_states));g=(1,)*len(E) if degeneracies is None else tuple(index(v) for v in _bounded(degeneracies,max_states));lo,hi=Q(lower),Q(upper)
    if len(E)!=len(g) or lo>hi or any(v<=0 or v.bit_length()>4096 for v in g):raise ValueError('invalid spectrum/degeneracies/window')
    count=0;total=Q(0)
    for e,w in zip(E,g):
        if lo<=e<=hi:count+=w;total+=e*w
    if count==0:raise ValueError('empty energy window')
    return count,_positive(boltzmann,bits)*Interval.point(count,bits).log(),Interval.point(total/count,bits)


def autocorrelation_ess_dev(samples,*,max_samples=1000000):
    """CPU FP64 single stationary-chain diagnostic, FFT autocovariance and
    initial-positive paired sum (heuristic, not confidence or mixing proof).
    Constant/too short traces rejected; lag cap by input length.
    """
    import numpy as np
    x=_array(samples);n=x.size
    if x.ndim!=1 or not 4<=n<=index(max_samples):raise ValueError('1D trace within cap required')
    x=x-x.mean();scale=float(np.max(np.abs(x)))
    if not isfinite(scale) or scale<=0:raise ValueError('constant/nonfinite centered trace')
    x=x/scale;N=1<<(2*n-1).bit_length();F=np.fft.rfft(x,n=N);c=np.fft.irfft(F.conj()*F,n=N)[:n]
    if c[0]<=0 or not np.all(np.isfinite(c)):raise ArithmeticError('autocovariance failed')
    rho=c/c[0];s=0.;used=0
    for j in range(0,n-1,2):
        pair=float(rho[j]+rho[j+1])
        if pair<=0:break
        s+=pair;used=j+1
    tau=max(1.,2*s-1);return tau,n/tau,used


def relativistic_boris_momentum_dev(proper_velocity,electric,magnetic,*,dt,charge_to_mass,light_speed,backend='cpu',gpu_device=None,max_particles=1000000):
    """Relativistic Boris in proper velocity u=p/m=gamma*v. External sampled fields.
    The gamma of the intermediate electric half-kick sets magnetic rotation.
    Returns proper velocity, not coordinate velocity. No self-consistent PIC.
    """
    xp=_backend(backend,gpu_device);u=_fp(proper_velocity,xp)
    if u.ndim!=2 or u.shape[1]!=3 or not 0<u.shape[0]<=index(max_particles):raise ValueError('particle shape or cap')
    E=_fp(electric,xp,u.shape);B=_fp(magnetic,xp,u.shape);h=_q(dt);c=float(light_speed);k=float(h*_q(charge_to_mass)/2)
    if h<=0 or not isfinite(k) or not isfinite(c) or c<=0:raise ValueError('invalid controls')
    um=_finite(u+k*E,xp);gamma=_finite(xp.sqrt(1+xp.sum((um/c)**2,axis=1,keepdims=True)),xp)
    t=_finite(k*B/gamma,xp);s=_finite(2*t/_finite(1+xp.sum(t*t,axis=1,keepdims=True),xp),xp)
    w=_finite(um+_cross(um,t,xp),xp)
    return _finite(um+_cross(w,s,xp)+k*E,xp)
