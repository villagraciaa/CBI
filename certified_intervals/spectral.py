"""Certified spectral enclosures for dense complex ball matrices."""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction

from .core import Interval
from .complex import ComplexBall
from .linalg import Matrix


def _cb(value,bits):
    if isinstance(value,ComplexBall):
        if value.bits!=bits: raise ValueError("precision mismatch")
        return value
    if isinstance(value,tuple) and len(value)==2: return ComplexBall.point(value[0],value[1],bits)
    if isinstance(value,complex): return ComplexBall.point(value.real,value.imag,bits)
    return ComplexBall.point(value,0,bits)


@dataclass(frozen=True, slots=True)
class EigenvalueDisk:
    center: ComplexBall
    radius: Fraction

    def rectangle(self):
        r=self.radius; z=self.center
        return ComplexBall(
            Interval.bounds(z.real.lower-r,z.real.upper+r,z.bits),
            Interval.bounds(z.imag.lower-r,z.imag.upper+r,z.bits),
        )


@dataclass(frozen=True, slots=True)
class GlobalEigenvalueEnclosure:
    disks: tuple[EigenvalueDisk,...]
    residual_norm: Fraction
    inverse_defect_norm: Fraction
    radius: Fraction


def certify_global_eigenvalue_enclosure(A:Matrix,eigenvalues,R:Matrix,Y:Matrix)->GlobalEigenvalueEnclosure:
    """Miyajima-style global eigenvalue enclosure.

    If ||Y R-I||_inf < 1, every eigenvalue of A lies within
      eps = ||Y(A R-R D)||_inf / (1-||Y R-I||_inf)
    of at least one supplied approximate eigenvalue.  R and Y are approximate
    right-eigenvector and inverse-eigenvector matrices, represented as exact or
    narrow ComplexBall matrices.
    """
    if not isinstance(A,Matrix) or not A.is_complex or A.nrows!=A.ncols:
        raise ValueError("A must be a square complex Matrix")
    n=A.nrows; bits=A.bits
    if not isinstance(R,Matrix) or not isinstance(Y,Matrix) or R.shape!=(n,n) or Y.shape!=(n,n):
        raise ValueError("R and Y must be n by n matrices")
    if not R.is_complex or not Y.is_complex or R.bits!=bits or Y.bits!=bits:
        raise ValueError("R and Y must be same-precision complex matrices")
    vals=tuple(_cb(v,bits) for v in eigenvalues)
    if len(vals)!=n: raise ValueError("need n approximate eigenvalues")
    zero=ComplexBall.point(0,0,bits)
    D=Matrix([[vals[i] if i==j else zero for j in range(n)] for i in range(n)],bits=bits,complex_=True)
    I=Matrix.identity(n,bits=bits,complex_=True)
    defect=Y@R-I
    delta=defect.norm_inf_upper()
    if delta>=1: raise ArithmeticError("cannot certify: ||Y R-I||_inf is not <1")
    residual=Y@(A@R-R@D)
    eta=residual.norm_inf_upper()
    eps=eta/(1-delta)
    return GlobalEigenvalueEnclosure(tuple(EigenvalueDisk(v,eps) for v in vals),eta,delta,eps)


__all__=['EigenvalueDisk','GlobalEigenvalueEnclosure','certify_global_eigenvalue_enclosure']

@dataclass(frozen=True, slots=True)
class HermitianEigenpairCertificate:
    rayleigh: Interval
    eigenvalue_enclosure: Interval
    residual_norm_upper: Fraction
    vector_norm_lower: Fraction
    angle_sin_upper: Fraction | None = None


@dataclass(frozen=True, slots=True)
class HermitianSubspaceCertificate:
    projected_matrix: Matrix
    residual_frobenius_upper: Fraction
    spectral_gap_lower: Fraction
    sin_theta_upper: Fraction


def _is_point_scalar(x):
    if isinstance(x, ComplexBall):
        return x.real.lower == x.real.upper and x.imag.lower == x.imag.upper
    return x.lower == x.upper


def _as_cb_scalar(x, bits):
    if isinstance(x, ComplexBall):
        if x.bits != bits: raise ValueError('precision mismatch')
        return x
    if isinstance(x, Interval):
        if x.bits != bits: raise ValueError('precision mismatch')
        return ComplexBall(x, Interval.point(0,bits))
    return _cb(x,bits)


def _require_exact_hermitian(A: Matrix):
    if not isinstance(A,Matrix) or A.nrows != A.ncols:
        raise ValueError('A must be a square Matrix')
    n=A.nrows; bits=A.bits
    for i in range(n):
        for j in range(n):
            a=_as_cb_scalar(A[i,j],bits); b=_as_cb_scalar(A[j,i],bits).conjugate()
            if not _is_point_scalar(a):
                raise ValueError('Hermitian residual certificate currently requires point matrix entries')
            if (a.real.lower != b.real.lower or a.real.upper != b.real.upper or
                a.imag.lower != b.imag.lower or a.imag.upper != b.imag.upper):
                raise ValueError('matrix is not exactly Hermitian')


def _vector_cb(vector,bits):
    v=[_as_cb_scalar(x,bits) for x in vector]
    if not v: raise ValueError('vector must be nonempty')
    if any(not _is_point_scalar(x) for x in v):
        raise ValueError('current Hermitian residual certificate requires a point vector')
    return v


def _dot_conj(u,v,bits):
    if len(u)!=len(v): raise ValueError('vector length mismatch')
    s=ComplexBall.point(0,0,bits)
    for a,b in zip(u,v): s=s+a.conjugate()*b
    return s


def _norm2_upper(v,bits):
    s=Interval.point(0,bits)
    for x in v: s=s+x.abs_square()
    return s.sqrt().upper


def _norm2_lower(v,bits):
    s=Interval.point(0,bits)
    for x in v: s=s+x.abs_square()
    return s.sqrt().lower


def certify_hermitian_eigenpair(A: Matrix, vector, *, separation_lower=None) -> HermitianEigenpairCertificate:
    """Residual-based certificate for an approximate eigenpair of a point Hermitian matrix.

    With Rayleigh quotient ``mu`` and residual ``r=A v-mu v``, the Hermitian
    residual theorem guarantees an eigenvalue lambda satisfying

        |lambda-mu| <= ||r||_2 / ||v||_2.

    If ``separation_lower`` is supplied, it must be an independently certified
    lower bound for the distance from ``mu`` to the unwanted spectrum.  The
    Davis-Kahan residual bound then gives ``sin(theta) <= ||r||/(||v||*gap)``.
    """
    _require_exact_hermitian(A)
    bits=A.bits; n=A.nrows
    v=_vector_cb(vector,bits)
    if len(v)!=n: raise ValueError('vector length mismatch')
    vv=_dot_conj(v,v,bits)
    if not vv.imag.contains(0) or vv.real.lower<=0:
        raise ArithmeticError('vector norm is not certifiably positive real')
    Av=A@v
    mu=_dot_conj(v,Av,bits)/vv
    if not mu.imag.contains(0):
        raise ArithmeticError('Rayleigh quotient is not certifiably real')
    mu_real=mu.real
    muv=[x*ComplexBall(mu_real,Interval.point(0,bits)) for x in v]
    residual=[a-b for a,b in zip(Av,muv)]
    rnorm=_norm2_upper(residual,bits)
    vnorm=_norm2_lower(v,bits)
    if vnorm<=0: raise ArithmeticError('vector norm lower bound is zero')
    rho=rnorm/vnorm
    enclosure=Interval.bounds(mu_real.lower-rho,mu_real.upper+rho,bits)
    angle=None
    if separation_lower is not None:
        gap=Fraction(separation_lower)
        if gap<=0: raise ValueError('separation_lower must be positive')
        angle=min(Fraction(1),rho/gap)
    return HermitianEigenpairCertificate(mu_real,enclosure,rnorm,vnorm,angle)


def certify_hermitian_invariant_subspace(A: Matrix, Q: Matrix, *, spectral_gap_lower) -> HermitianSubspaceCertificate:
    """Residual/Davis-Kahan certificate for a trial invariant subspace.

    ``Q`` must be a point matrix with exactly orthonormal columns.  Let
    ``B=Q^* A Q`` and ``R=AQ-QB``.  A user-supplied independently certified gap
    separating the Ritz cluster from the unwanted spectrum yields

        ||sin Theta||_2 <= ||R||_2 / gap <= ||R||_F / gap.

    The Frobenius residual is bounded rigorously using interval arithmetic.
    """
    _require_exact_hermitian(A)
    if not isinstance(Q,Matrix) or Q.nrows!=A.nrows or Q.bits!=A.bits:
        raise ValueError('Q has incompatible dimensions or precision')
    bits=A.bits
    # Promote real Q to complex if necessary so all products have one representation.
    if not Q.is_complex:
        Q=Matrix([[ComplexBall(Q[i,j],Interval.point(0,bits)) for j in range(Q.ncols)] for i in range(Q.nrows)],bits=bits,complex_=True)
    if any(not _is_point_scalar(Q[i,j]) for i in range(Q.nrows) for j in range(Q.ncols)):
        raise ValueError('Q must contain point entries')
    Ac=A if A.is_complex else Matrix([[ComplexBall(A[i,j],Interval.point(0,bits)) for j in range(A.ncols)] for i in range(A.nrows)],bits=bits,complex_=True)
    Qt=Q.conjugate_transpose(); gram=Qt@Q
    for i in range(Q.ncols):
        for j in range(Q.ncols):
            target=Fraction(1 if i==j else 0)
            g=gram[i,j]
            if not (g.real.lower==g.real.upper==target and g.imag.lower==g.imag.upper==0):
                raise ValueError('Q columns are not exactly orthonormal')
    B=Qt@Ac@Q
    R=Ac@Q-Q@B
    s=Interval.point(0,bits)
    for i in range(R.nrows):
        for j in range(R.ncols): s=s+R[i,j].abs_square()
    frob=s.sqrt().upper
    gap=Fraction(spectral_gap_lower)
    if gap<=0: raise ValueError('spectral_gap_lower must be positive')
    return HermitianSubspaceCertificate(B,frob,gap,min(Fraction(1),frob/gap))


__all__.extend([
    'HermitianEigenpairCertificate','HermitianSubspaceCertificate',
    'certify_hermitian_eigenpair','certify_hermitian_invariant_subspace',
])
