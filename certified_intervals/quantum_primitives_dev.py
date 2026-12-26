"""Reuse-first electronic structure primitives, source-only DEV.
Consistent units: energies and thermal energy k_B T use the same unit;
Gaussian integrals use atomic units. No physical SCF or eigenvalue certification.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as Q
from math import isfinite
from collections import defaultdict
from operator import index
from .core import Interval, pi_interval
from .complex import ComplexBall
from .linalg import Matrix
from .native_blas_dev import NativeBLASDEV


def _q(x):
    if isinstance(x, float) and not isfinite(x):
        raise ValueError('finite scalar required')
    return Q(x)


def _iv(x,bits):
    return x.rescale(bits) if isinstance(x,Interval) else Interval.point(x,bits)


def _capint(x):
    n=index(x)
    if n<=0: raise ValueError('positive resource cap required')
    return n


@dataclass(frozen=True, slots=True)
class FermiOccupationDEVResult:
    chemical_potential: Interval
    occupations: tuple
    electron_count: Interval
    width_met: bool
    iterations: int
    status: str = 'DEV_FERMI_OCCUPATION_PENDING'
    verification_certified: bool = False


def _fermi_scalar(t,bits):
    # t=(epsilon-mu)/kBT, f=1/(1+exp(t)). Avoid unbounded exp arguments.
    a=abs(t)
    if a>=bits+4:
        e=Interval(0,1,bits)  # exp(-a) <= 2^-a <= 2^-bits, since e>2.
    else:
        e=(-Interval.point(a,bits)).exp()
    return e/(1+e) if t>=0 else 1/(1+e)


def _fermi(e,mu,T,bits):
    lo=_fermi_scalar((e.upper-mu.lower)/T,bits)
    hi=_fermi_scalar((e.lower-mu.upper)/T,bits)
    return Interval.bounds(max(Q(0),lo.lower),min(Q(1),hi.upper),bits)


def solve_fermi_occupations_dev(energies,electrons,thermal_energy,*,weights=None,
                                bits=128,width_tolerance='1e-20',maxiter=512,max_states=100000):
    """Enclose finite-temperature chemical potential for independent real energy boxes.
    weights are exact positive state capacities (including spin/k-point factors).
    Returned occupations are per-state fractions in [0,1], not weighted populations.
    Strictly interior electron count; T>0. Two endpoint-spectrum bisections.
    An ambiguous sign stops refinement rather than excluding a possible root.
    """
    cap=_capint(max_states); iterations=_capint(maxiter)
    e=tuple(_iv(x,bits) for x in energies)
    if not e or len(e)>cap:raise ValueError('state count outside budget')
    w=tuple(Q(1) for _ in e) if weights is None else tuple(_q(x) for x in weights)
    target,T,tol=map(_q,(electrons,thermal_energy,width_tolerance))
    if len(w)!=len(e) or any(x<=0 for x in w) or T<=0 or tol<=0:raise ValueError('invalid weights, T or tolerance')
    W=sum(w)
    if not 0<target<W:raise ValueError('finite chemical potential requires 0 < N < capacity')
    # Choose L with 2^-L < min(N,W-N)/W; strict signs by logistic tails.
    ratio=min(target,W-target)/W
    L=max(1,ratio.denominator.bit_length()-ratio.numerator.bit_length()+2)
    if L>100000:raise ValueError('chemical potential bracket exponent cap')
    assert Q(1,2**L)<ratio
    a=min(x.lower for x in e)-T*L;b=max(x.upper for x in e)+T*L
    used=0
    def count_at(vals,mu):
        lo=hi=Q(0)
        for v,weight in vals.items():
            f=_fermi_scalar((v-mu)/T,bits);lo+=weight*f.lower;hi+=weight*f.upper
        return lo,hi
    def root(vals):
        nonlocal used
        grouped=defaultdict(Q)
        for v,weight in zip(vals,w):grouped[v]+=weight
        l,r=a,b
        for _ in range(iterations):
            if r-l<=tol:break
            m=(l+r)/2;lo,hi=count_at(grouped,m);used+=1
            if hi<target:l=m
            elif lo>target:r=m
            elif lo==hi==target:l=r=m;break
            else:
                # A near-root enclosure may straddle target; try both quarter points.
                old_l,old_r=l,r
                for q in ((l+m)/2,(m+r)/2):
                    qlo,qhi=count_at(grouped,q);used+=1
                    if qhi<target:l=max(l,q)
                    elif qlo>target:r=min(r,q)
                    elif qlo==qhi==target:return q,q
                if (l,r)==(old_l,old_r):break
        return l,r
    # Monotonicity: increasing every energy increases the root.
    low=tuple(x.lower for x in e);high=tuple(x.upper for x in e)
    left,right=root(low)
    if high!=low:_,right=root(high)
    mu=Interval.bounds(left,right,bits)
    occ=tuple(_fermi(x,mu,T,bits) for x in e)
    count=Interval.bounds(sum(v*f.lower for v,f in zip(w,occ)),sum(v*f.upper for v,f in zip(w,occ)),bits)
    return FermiOccupationDEVResult(mu,occ,count,mu.width<=tol,used)


def _array_inputs(coefficients,occupations,backend,gpu_device,blas):
    import numpy as np
    if backend=='cpu':
        from contextlib import nullcontext
        xp=np;ctx=nullcontext()
    elif backend=='gpu':
        import cupy as xp
        ctx=xp.cuda.Device(xp.cuda.Device().id if gpu_device is None else index(gpu_device))
    else:raise ValueError('backend must be cpu or gpu')
    if blas is not None and (not isinstance(blas,NativeBLASDEV) or blas.backend!=backend):
        raise ValueError('matching NativeBLASDEV backend required')
    return xp,ctx


def _arrays(xp,coefficients,occupations):
    c=xp.asarray(coefficients);f=xp.asarray(occupations)
    if c.dtype.kind not in 'biufc' or f.dtype.kind not in 'biuf':raise TypeError('numeric orbitals and real populations required')
    c=xp.asarray(c,dtype=xp.complex128 if c.dtype.kind=='c' else xp.float64);f=xp.asarray(f,dtype=xp.float64)
    if c.ndim!=2 or min(c.shape)<=0 or f.shape!=(c.shape[1],):raise ValueError('orbitals must have shape (rows,bands) and populations shape (bands,)')
    if not bool(xp.all(xp.isfinite(c))) or not bool(xp.all(xp.isfinite(f))) or bool(xp.any(f<0)):
        raise ValueError('finite orbitals and nonnegative populations required')
    return c,f


def density_matrix_dev(coefficients,populations,*,backend='cpu',gpu_device=None,blas=None,
                       band_tile=32,max_payload_bytes=256*1024**2):
    """P=C diag(populations) C^H. Optional Stage61 native GEMM; no dense diagonal.
    Caller includes spin/k weights in populations. One k block per call.
    Payload cap for primary C, f, P and conservative explicit panel/output copies;
    excludes allocator, external library scratch and original inputs.
    """
    t=_capint(band_tile);cap=_capint(max_payload_bytes)
    xp,ctx=_array_inputs(coefficients,populations,backend,gpu_device,blas)
    with ctx:
        if blas is not None and backend=='gpu' and blas.device!=xp.cuda.Device().id:raise ValueError('GPU device mismatch')
        c,f=_arrays(xp,coefficients,populations);n,b=c.shape;t=min(t,b);d=c.dtype.itemsize
        if d*(n*b+3*n*n+6*n*t)+8*b>cap:raise MemoryError('density matrix payload cap')
        P=xp.zeros((n,n),dtype=c.dtype)
        for j in range(0,b,t):
            v=c[:,j:j+t];weighted=v*f[j:j+t]
            P+=weighted@v.conj().T if blas is None else blas.gemm(weighted,v,trans_b='C')
        if not bool(xp.all(xp.isfinite(P))):raise ArithmeticError('nonfinite density matrix')
        return P


def grid_density_dev(orbitals,populations,*,backend='cpu',gpu_device=None,band_tile=32,
                     max_payload_bytes=256*1024**2):
    """rho_g=sum_b f_b |psi_gb|^2; caller supplies normalization and quadrature.
    Tile bands; no density matrix or grid-by-grid product. One k block per call.
    """
    t=_capint(band_tile);cap=_capint(max_payload_bytes)
    xp,ctx=_array_inputs(orbitals,populations,backend,gpu_device,None)
    with ctx:
        c,f=_arrays(xp,orbitals,populations);n,b=c.shape;t=min(t,b)
        if c.dtype.itemsize*n*b+8*(b+2*n+4*n*t)>cap:raise MemoryError('grid density payload cap')
        rho=xp.zeros(n,dtype=xp.float64)
        for j in range(0,b,t):
            v=c[:,j:j+t];z=v.real*v.real
            if xp.iscomplexobj(v):z+=v.imag*v.imag
            rho+=xp.sum(z*f[j:j+t],axis=1)
        if not bool(xp.all(xp.isfinite(rho))):raise ArithmeticError('nonfinite grid density')
        return rho


def _populations(populations,bits,b):
    f=tuple(_iv(x,bits) for x in populations)
    if len(f)!=b or any(x.lo<0 for x in f):raise ValueError('nonnegative populations required')
    return f


def _weight_columns(C,f):
    return Matrix([[x*(ComplexBall(w,Interval.point(0,C.bits)) if C.is_complex else w)
                    for x,w in zip(row,f)] for row in C.rows],bits=C.bits)


def interval_density_matrix_dev(C:Matrix,populations,*,max_entries=65536):
    """Independent interval replay P=C diag(f) C^H. No numeric candidate reliance."""
    if not isinstance(C,Matrix):raise TypeError('interval Matrix required')
    if max(C.nrows*C.ncols,C.nrows**2)>_capint(max_entries):raise MemoryError('interval density matrix entry cap')
    return _weight_columns(C,_populations(populations,C.bits,C.ncols)) @ C.conjugate_transpose()


def _square_mod(z):
    return z.real**2+z.imag**2 if isinstance(z,ComplexBall) else z**2


def interval_grid_density_dev(C:Matrix,populations,*,max_entries=65536):
    if not isinstance(C,Matrix):raise TypeError('interval Matrix required')
    if C.nrows*C.ncols>_capint(max_entries):raise MemoryError('interval grid entry cap')
    f=_populations(populations,C.bits,C.ncols)
    return tuple(sum((w*_square_mod(z) for z,w in zip(row,f)),Interval.point(0,C.bits)) for row in C.rows)


@dataclass(frozen=True, slots=True)
class ElectronCountDEVResult:
    electron_count: Interval
    imaginary_trace: Interval
    max_metric_component_error: Q
    status: str = 'DEV_ELECTRON_COUNT_PENDING'
    verification_certified: bool = False


def verify_electron_count_dev(C:Matrix,S:Matrix,populations,*,max_entries=65536):
    """Compute G=C^H S C; N=Tr(diag(f)G). S Hermitian SPD is caller assumption.
    Does not establish basis completeness, actual orthonormality or eigenstate identity.
    """
    if not isinstance(C,Matrix) or not isinstance(S,Matrix):raise TypeError('interval matrices required')
    n,b=C.shape
    if S.shape!=(n,n) or S.bits!=C.bits or S.is_complex!=C.is_complex:raise ValueError('compatible overlap required')
    if max(n*n,n*b,b*b)>_capint(max_entries):raise MemoryError('overlap metric entry cap')
    f=_populations(populations,C.bits,b);G=C.conjugate_transpose()@(S@C)
    z=Interval.point(0,C.bits);re=im=z;err=Q(0)
    for i in range(b):
        for j in range(b):
            v=G[i,j];vr=v.real if C.is_complex else v;vi=v.imag if C.is_complex else z
            err=max(err,(vr-int(i==j)).magnitude,vi.magnitude)
            if i==j:re+=f[i]*vr;im+=f[i]*vi
    return ElectronCountDEVResult(re,im,err)


def gaussian_s_integrals_dev(alpha,beta,A,B,*,bits=128,normalized=True):
    """Overlap and kinetic (-1/2 Laplacian) of two real 3D s Gaussians.
    Atomic units; alpha,beta positive interval exponents, Cartesian centers.
    No contracted/angular-momentum/Coulomb integrals. Reuse certified pi,exp,sqrt.
    """
    a,b=_iv(alpha,bits),_iv(beta,bits);A=tuple(_iv(x,bits) for x in A);B=tuple(_iv(x,bits) for x in B)
    if a.lo<=0 or b.lo<=0 or len(A)!=3 or len(B)!=3:raise ValueError('positive exponents and 3D centers required')
    p=a+b;mu=a*b/p;R2=sum(((x-y)**2 for x,y in zip(A,B)),Interval.point(0,bits))
    # For extreme decay use the same analytic tail bound as occupation routine.
    decay=mu*R2
    def negexp(t):
        return Interval(0,1,bits) if t>=bits+4 else (-Interval.point(t,bits)).exp()
    d=Interval.bounds(negexp(decay.upper).lower,negexp(decay.lower).upper,bits)
    factor=2*(a*b).sqrt()/p if normalized else pi_interval(bits)/p
    overlap=factor*factor.sqrt()*d
    kinetic=mu*(3-2*mu*R2)*overlap
    return overlap,kinetic
