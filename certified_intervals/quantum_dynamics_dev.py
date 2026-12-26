"""Finite-dimensional quantum dynamics; source-only DEV, no production dispatch.
All energies and hbar/time must use consistent units. Orthogonal basis only.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from operator import index
from .core import Interval
from .complex import ComplexBall
from .linalg import Matrix
from .spectral import _require_exact_hermitian, _as_cb_scalar, _norm2_upper, _dot_conj
from .native_lapack_dev import NativeLAPACKDEV
from .native_fft_dev import NativeFFTPlanDEV
from .quantum_primitives_dev import density_matrix_dev, interval_density_matrix_dev, _array_inputs


def _positive(x):
    q=Fraction(x)
    if q<=0: raise ValueError('positive scalar required')
    return q


def _cap(x):
    n=index(x)
    if n<=0: raise ValueError('positive cap required')
    return n


def _numeric(xp,x,dtype,*,real=False):
    a=xp.asarray(x)
    if a.dtype.kind not in ('biuf' if real else 'biufc'): raise TypeError('numeric input required')
    a=xp.asarray(a,dtype=dtype)
    if not bool(xp.all(xp.isfinite(a)).item()): raise ValueError('nonfinite input')
    return a


class CrankNicolsonDEV:
    """Autonomous dense Hermitian H, cached LU, CPU or CuPy GPU candidate.
    Fixed signed step, orthonormal basis; no normalization correction. Reuses
    SciPy/CuPy LU or explicit Stage62 native CPU LU. Cap is principal payload,
    not process RSS; external workspace and original inputs excluded.
    """
    status='DEV_QUANTUM_CN_PENDING'
    verification_certified=False
    def __init__(self,H,*,step,hbar=1,backend='cpu',gpu_device=None,lapack=None,max_payload_bytes=256*1024**2):
        self.xp,self.ctx=_array_inputs(H,(),backend,gpu_device,None)
        if backend=='cpu' and gpu_device is not None: raise ValueError('GPU device requires GPU backend')
        if lapack is not None and (backend!='cpu' or not isinstance(lapack,NativeLAPACKDEV)): raise TypeError('native CPU LAPACK instance required')
        h=float(step);hb=float(hbar)
        if not isfinite(h) or not isfinite(hb) or hb<=0 or h==0: raise ValueError('finite nonzero step, positive hbar required')
        self.a=h/(2*hb)
        if not isfinite(self.a) or self.a==0: raise ValueError('unrepresentable scaled step')
        self.cap=_cap(max_payload_bytes);xp=self.xp
        with self.ctx:
            raw=xp.asarray(H)
            if raw.ndim!=2 or raw.shape[0]!=raw.shape[1] or not raw.shape[0]: raise ValueError('square Hamiltonian required')
            self.n=raw.shape[0]
            if 16*(6*self.n**2+8*self.n)>self.cap: raise MemoryError('CN principal payload cap')
            self.H=_numeric(xp,raw,xp.complex128).copy()
            if not bool(xp.array_equal(self.H,self.H.conj().T)): raise ValueError('exact Hermitian symmetry required')
            A=1j*self.a*self.H;A[xp.arange(self.n),xp.arange(self.n)]+=1
            if not bool(xp.all(xp.isfinite(A)).item()): raise ArithmeticError('nonfinite CN matrix')
            if lapack is not None:
                self.factor=lapack.lu(A);self.solve=lapack.lu_solve
            else:
                if backend=='cpu': from scipy.linalg import lu_factor,lu_solve
                else: from cupyx.scipy.linalg import lu_factor,lu_solve
                self.factor=lu_factor(A);self.solve=lu_solve
    def step(self,psi):
        xp=self.xp
        with self.ctx:
            x=_numeric(xp,psi,xp.complex128)
            if x.shape!=(self.n,): raise ValueError('single state vector required')
            y=self.solve(self.factor,x-1j*self.a*(self.H@x))
            if not bool(xp.all(xp.isfinite(y)).item()): raise ArithmeticError('nonfinite CN update')
            return y


@dataclass(frozen=True,slots=True)
class QuantumStepProofDEVResult:
    residual_norm_upper: Fraction
    discrete_error_upper: Fraction
    time_error_upper: Fraction
    total_error_upper: Fraction
    hamiltonian_norm_upper: Fraction
    enclosure: tuple[ComplexBall,...]
    status: str='DEV_QUANTUM_STEP_PROOF_PENDING'
    verification_certified: bool=False


def _vec(values,bits,n):
    # Convert only standard scalars or interval types; normalize NumPy FP64
    # inputs without silently narrowing longdouble/complex256.
    v=[]
    for x in values:
        if hasattr(x,'dtype') and hasattr(x,'item'):
            if x.dtype.kind not in 'biufc' or (x.dtype.kind=='f' and x.dtype.itemsize>8) or (x.dtype.kind=='c' and x.dtype.itemsize>16): raise TypeError('unsupported numeric precision')
            x=x.item()
        v.append(_as_cb_scalar(x,bits))
    if len(v)!=n: raise ValueError('state dimension mismatch')
    return tuple(v)


def _complex_matrix(H):
    if H.is_complex: return H
    z=Interval.point(0,H.bits)
    return Matrix([[ComplexBall(x,z) for x in row] for row in H.rows],bits=H.bits,complex_=True)


def verify_quantum_cn_step_dev(H:Matrix,initial,candidate,*,step,hbar=1,max_entries=65536):
    """Enclose exact finite-dimensional TDSE endpoint, not continuum physics.
    H must be an exact point Hermitian matrix. Input/candidate may be boxes;
    bound holds for every pair of selected vectors. Signed real step allowed.
    The residual gives an absolute 2-norm error via sigma_min(I+i*aH)>=1.
    A separate Cayley-vs-exponential bound uses the spectral theorem.
    """
    if not isinstance(H,Matrix) or H.nrows!=H.ncols: raise ValueError('square interval Matrix required')
    n=H.nrows;b=H.bits
    if n*n>_cap(max_entries): raise MemoryError('quantum proof entry cap')
    _require_exact_hermitian(H);H=_complex_matrix(H)
    h=Fraction(step);hb=_positive(hbar);a=h/(2*hb)
    x=_vec(initial,b,n);y=_vec(candidate,b,n)
    X=Matrix([[z] for z in x],bits=b,complex_=True);Y=Matrix([[z] for z in y],bits=b,complex_=True)
    R=X-Y-(H@(X+Y))*ComplexBall.point(0,a,b)
    err=_norm2_upper([R[i,0] for i in range(n)],b)
    hn=H.norm_inf_upper();xn=_norm2_upper(x,b)
    te=min(Fraction(2),(abs(h)*hn/hb)**3/12)*xn
    total=err+te
    # Absolute vector 2-norm bound implies each rectangular component bound.
    out=tuple(ComplexBall.bounds(z.real.lower-total,z.real.upper+total,z.imag.lower-total,z.imag.upper+total,b) for z in y)
    return QuantumStepProofDEVResult(err,err,te,total,hn,out)


class SplitOperatorQuantumDEV:
    """1D periodic collocation T+V, real static V, Strang splitting candidate.
    Kinetic symbol hbar^2 k^2/(2m), unitary FFT pair. Optional Stage63 CPU
    native plan, otherwise NumPy/CuPy FFT. No splitting or spatial proof.
    State uses discrete Euclidean normalization (physical integral dx*norm²).
    """
    status='DEV_QUANTUM_SPLIT_PENDING'
    verification_certified=False
    def __init__(self,potential,*,dx,step,mass=1,hbar=1,backend='cpu',gpu_device=None,fft_plan=None,max_points=1_000_000):
        self.xp,self.ctx=_array_inputs(potential,(),backend,gpu_device,None);xp=self.xp
        if backend=='cpu' and gpu_device is not None: raise ValueError('GPU device requires GPU backend')
        dx,m,hb,h=map(float,(dx,mass,hbar,step))
        if not all(map(isfinite,(dx,m,hb,h))) or min(dx,m,hb)<=0 or h==0: raise ValueError('positive dx/m/hbar and finite nonzero step required')
        with self.ctx:
            raw=xp.asarray(potential)
            if raw.ndim!=1 or not raw.size: raise ValueError('nonempty 1D potential required')
            self.n=raw.size
            if self.n>_cap(max_points): raise MemoryError('split-operator point cap')
            V=_numeric(xp,raw,xp.float64,real=True)
            k=2*xp.pi*xp.fft.fftfreq(self.n,d=dx)
            # Check phases before exponentiation; signed h permits reversal.
            vp=-h*V/(2*hb);tp=-(h*hb/(2*m))*k*k
            if not bool(xp.all(xp.isfinite(vp)).item()) or not bool(xp.all(xp.isfinite(tp)).item()): raise ArithmeticError('nonfinite phase')
            self.v=xp.exp(1j*vp);self.t=xp.exp(1j*tp)
        if fft_plan is not None and (backend!='cpu' or not isinstance(fft_plan,NativeFFTPlanDEV) or fft_plan.shape!=(self.n,) or fft_plan.axes!=(0,) or fft_plan.norm=='none'): raise ValueError('compatible normalized Stage63 CPU FFT plan required')
        self.plan=fft_plan
    def step(self,psi):
        xp=self.xp
        with self.ctx:
            x=_numeric(xp,psi,xp.complex128)
            if x.shape!=(self.n,): raise ValueError('single periodic state vector required')
            z=self.v*x
            if self.plan is None: y=self.v*xp.fft.ifft(self.t*xp.fft.fft(z))
            else: y=self.v*self.plan.execute(self.t*self.plan.execute(z),inverse=True)
            if not bool(xp.all(xp.isfinite(y)).item()): raise ArithmeticError('nonfinite split update')
            return y


@dataclass(frozen=True,slots=True)
class QuantumObservableDEVResult:
    norm_squared: Interval
    expectation: Interval
    status: str='DEV_QUANTUM_OBSERVABLE_PENDING'
    verification_certified: bool=False


def quantum_expectation_dev(operator:Matrix,state,*,max_entries=65536):
    """Normalized Rayleigh expectation for an exact point Hermitian operator.
    Nonzero state must be proved from its enclosure, not merely assumed.
    """
    if not isinstance(operator,Matrix) or operator.nrows!=operator.ncols: raise ValueError('square Matrix required')
    n=operator.nrows;b=operator.bits
    if n*n>_cap(max_entries): raise MemoryError('observable entry cap')
    _require_exact_hermitian(operator);A=_complex_matrix(operator);x=_vec(state,b,n)
    norm=sum((z.abs_square() for z in x),Interval.point(0,b))
    if norm.lo<=0: raise ArithmeticError('cannot establish nonzero state')
    y=A@Matrix([[z] for z in x],bits=b,complex_=True)
    val=_dot_conj(x,[y[i,0] for i in range(n)],b)
    if not val.imag.contains(0): raise ArithmeticError('Hermitian expectation inconsistency')
    return QuantumObservableDEVResult(norm,val.real/norm)


def pauli_matrices_dev(*,bits=128):
    """Exact sigma_x, sigma_y, sigma_z in the standard spin basis."""
    return tuple(Matrix(a,bits=bits,complex_=True) for a in ([[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]))


def reduced_density_pure_dev(coefficients,*,backend='cpu',gpu_device=None,blas=None,**kwargs):
    """Pure bipartite amplitudes C[a,b]; trace over b via Stage69 Gram.
    No normalization enforced: trace is sum |C|². Positivity is structural.
    """
    xp,ctx=_array_inputs(coefficients,(),backend,gpu_device,blas)
    with ctx:
        c=xp.asarray(coefficients)
        if c.ndim!=2 or min(c.shape)<=0: raise ValueError('bipartite amplitude matrix required')
        return density_matrix_dev(c,xp.ones(c.shape[1],dtype=xp.float64),backend=backend,gpu_device=gpu_device,blas=blas,**kwargs)


def interval_reduced_density_pure_dev(C:Matrix,*,max_entries=65536):
    """Outward Gram enclosure for pure bipartite state; not every matrix in
    the rectangular enclosure is PSD, but every represented Gram state is.
    """
    if not isinstance(C,Matrix): raise TypeError('Matrix required')
    return interval_density_matrix_dev(C,[1]*C.ncols,max_entries=max_entries)
