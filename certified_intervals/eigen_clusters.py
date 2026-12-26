"""Heuristic QR candidates plus rigorous simultaneous spectral certification.

The architecture mirrors the separation used by mature ball-arithmetic systems:
approximation is allowed to use ordinary complex floating point, but every
accepted spectral statement is recomputed with exact Gaussian-rational and
interval arithmetic.

`approx_eig_qr` is only a candidate generator.  `certify_simple_spectrum_similarity`
uses an exact dyadic similarity transform and pairwise-disjoint Gershgorin disks
to prove one eigenvalue in every disk, uniformly for interval-valued matrices.
`certify_simultaneous_simple_eigenpairs` then applies the independent Krawczyk
eigenpair solver to each disk/candidate and combines the certified right basis.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import sqrt

from .complex import ComplexBall
from .core import Interval
from .linalg import Matrix
from ._exact_complex import gmat_inverse
from .nonnormal import (
    _complex_matrix, _matrix_midpoint_g, _gmat_to_point, _point_g_matrix,
    certify_nonnormal_eigenpair,
)


def _midpoint_complex(x):
    if isinstance(x,ComplexBall):
        return complex(float(x.real.midpoint),float(x.imag.midpoint))
    if isinstance(x,Interval):
        return complex(float(x.midpoint),0.0)
    return complex(x)


def _matmul_float(A,B):
    m=len(A); p=len(B); n=len(B[0])
    return [[sum(A[i][k]*B[k][j] for k in range(p)) for j in range(n)] for i in range(m)]


def _eye_float(n):
    return [[1+0j if i==j else 0j for j in range(n)] for i in range(n)]


def _qr_mgs(A):
    """Modified Gram-Schmidt QR for heuristic use only."""
    n=len(A); m=len(A[0])
    Q=[[0j for _ in range(m)] for _ in range(n)]
    R=[[0j for _ in range(m)] for _ in range(m)]
    for j in range(m):
        v=[A[i][j] for i in range(n)]
        for k in range(j):
            r=sum(Q[i][k].conjugate()*v[i] for i in range(n))
            R[k][j]=r
            for i in range(n): v[i]-=r*Q[i][k]
        norm=sqrt(sum((abs(v[i])**2 for i in range(n))))
        if norm==0 or not (norm>0):
            raise ArithmeticError('heuristic QR encountered dependent columns')
        R[j][j]=norm
        for i in range(n): Q[i][j]=v[i]/norm
    return Q,R


def _backsub_schur_vector(T,j,lam,tiny=1e-14):
    n=len(T); y=[0j]*n; y[j]=1+0j
    for i in range(j-1,-1,-1):
        rhs=-sum(T[i][k]*y[k] for k in range(i+1,j+1))
        den=T[i][i]-lam
        if abs(den)<=tiny*(1+abs(lam)):
            # Heuristic only. A poor candidate will later fail certification.
            den=complex(tiny*(1+abs(lam)),tiny*(i+1))
        y[i]=rhs/den
    return y


@dataclass(frozen=True, slots=True)
class ApproxEigenResult:
    eigenvalues: tuple[complex,...]
    right_vectors: tuple[tuple[complex,...],...]
    converged: bool
    iterations: int
    residual_subdiagonal: float


def approx_eig_qr(A, *, tol=1e-12, maxiter=2000):
    """Standard-library shifted QR candidate generator.  NOT a certificate."""
    if not isinstance(A,Matrix) or A.nrows!=A.ncols:
        raise ValueError('A must be a square Matrix')
    n=A.nrows
    H=[[_midpoint_complex(A[i,j]) for j in range(n)] for i in range(n)]
    Qacc=_eye_float(n)
    converged=False; residual=float('inf'); it=0
    scale=max(1.0,max(abs(x) for row in H for x in row))
    for it in range(1,maxiter+1):
        residual=sum(abs(H[i][j]) for i in range(1,n) for j in range(min(i,n)) if j==i-1)
        if residual<=tol*scale:
            converged=True; break
        mu=H[-1][-1]
        B=[[H[i][j]-(mu if i==j else 0) for j in range(n)] for i in range(n)]
        try:
            Q,R=_qr_mgs(B)
        except ArithmeticError:
            # Exceptional shift fallback.
            mu += complex(tol*scale,tol*scale)
            B=[[H[i][j]-(mu if i==j else 0) for j in range(n)] for i in range(n)]
            Q,R=_qr_mgs(B)
        H=_matmul_float(R,Q)
        for i in range(n): H[i][i]+=mu
        Qacc=_matmul_float(Qacc,Q)
    vals=[H[i][i] for i in range(n)]
    vec_cols=[]
    for j,lam in enumerate(vals):
        y=_backsub_schur_vector(H,j,lam)
        x=[sum(Qacc[i][k]*y[k] for k in range(n)) for i in range(n)]
        norm=max((abs(v) for v in x),default=0.0)
        if norm==0: x=[1+0j if i==j else 0j for i in range(n)]
        else: x=[v/norm for v in x]
        vec_cols.append(tuple(x))
    # right_vectors is a tuple of eigenvector columns
    return ApproxEigenResult(tuple(vals),tuple(vec_cols),converged,it,residual)


@dataclass(frozen=True, slots=True)
class SimilarityEigenDisk:
    center: ComplexBall
    radius: Fraction
    index: int

    def contains(self,re,im=0):
        z=ComplexBall.point(re,im,self.center.bits)
        return (z-self.center).abs().lower <= self.radius if self.center.real.lower==self.center.real.upper and self.center.imag.lower==self.center.imag.upper else (
            z.real.lower >= self.center.real.lower-self.radius and z.real.upper <= self.center.real.upper+self.radius and
            z.imag.lower >= self.center.imag.lower-self.radius and z.imag.upper <= self.center.imag.upper+self.radius
        )


@dataclass(frozen=True, slots=True)
class SimpleSpectrumCertificate:
    transform: Matrix
    inverse_transform: Matrix
    transformed_matrix: Matrix
    disks: tuple[SimilarityEigenDisk,...]
    pairwise_disjoint: bool
    matrix_family_is_inexact: bool
    work_bits: int


@dataclass(frozen=True, slots=True)
class SimultaneousEigenpairCertificate:
    spectrum: SimpleSpectrumCertificate
    eigenpairs: tuple
    right_basis: Matrix
    left_basis: Matrix | None
    certified_diagonalizable: bool


def _point_transform(T0,bits,n):
    Traw=_complex_matrix(T0,bits)
    if Traw.shape!=(n,n):
        raise ValueError('T0 must be n by n')
    Tg=_matrix_midpoint_g(Traw)
    T=_gmat_to_point(Tg,bits)
    Tg=_point_g_matrix(T)
    try:
        Yg=gmat_inverse(Tg)
    except ZeroDivisionError as exc:
        raise ArithmeticError('candidate transform is exactly singular') from exc
    Y=_gmat_to_point(Yg,bits)
    return T,Y


def certify_simple_spectrum_similarity(A,T0,*,guard_bits=32):
    """Certify n simple eigenvalues by an exact similarity + Gershgorin split.

    The theorem is applied uniformly to every matrix represented by interval A.
    Pairwise-disjoint enlarged disks imply that each disk contains exactly one
    eigenvalue for each represented matrix.
    """
    if not isinstance(A,Matrix) or A.nrows!=A.ncols:
        raise ValueError('A must be a square Matrix')
    n=A.nrows; bits=min(1_000_000,A.bits+max(16,int(guard_bits)))
    Ac=_complex_matrix(A,bits); T,Y=_point_transform(T0,bits,n)
    D=Y@Ac@T
    disks=[]
    for i in range(n):
        r=Fraction(0)
        for j in range(n):
            if i!=j: r+=D[i,j].abs().upper
        disks.append(SimilarityEigenDisk(D[i,i],r,i))
    for i in range(n):
        for j in range(i):
            sep=(disks[i].center-disks[j].center).abs().lower
            if sep <= disks[i].radius+disks[j].radius:
                raise ArithmeticError('similarity Gershgorin disks are not pairwise disjoint')
    inexact=any(
        Ac[i,j].real.lower!=Ac[i,j].real.upper or Ac[i,j].imag.lower!=Ac[i,j].imag.upper
        for i in range(n) for j in range(n)
    )
    return SimpleSpectrumCertificate(T,Y,D,tuple(disks),True,inexact,bits)


def _largest_component_row(col):
    best=0; val=-1.0
    for i,z in enumerate(col):
        a=abs(z) if isinstance(z,complex) else abs(complex(z))
        if a>val: best=i; val=a
    return best


def certify_simultaneous_simple_eigenpairs(A,T0,*,eigenvalues0=None,initial_radius=Fraction(1,1024),max_tries=14,guard_bits=32):
    """Certify all simple eigenpairs after a simultaneous spectrum split."""
    spec=certify_simple_spectrum_similarity(A,T0,guard_bits=guard_bits)
    n=A.nrows
    # Heuristic columns are read from T0. Convert midpoint values to Python complex
    # only for initialization; Krawczyk recomputes every accepted proof rigorously.
    Tc=_complex_matrix(T0,A.bits)
    cols=[]
    for j in range(n):
        cols.append([complex(float(Tc[i,j].real.midpoint),float(Tc[i,j].imag.midpoint)) for i in range(n)])
    if eigenvalues0 is None:
        eigenvalues0=[complex(float(spec.disks[j].center.real.midpoint),float(spec.disks[j].center.imag.midpoint)) for j in range(n)]
    if len(eigenvalues0)!=n: raise ValueError('eigenvalues0 length mismatch')
    pairs=[]
    for j in range(n):
        row=_largest_component_row(cols[j])
        pairs.append(certify_nonnormal_eigenpair(
            A,cols[j],eigenvalues0[j],normalization_row=row,
            initial_radius=initial_radius,max_tries=max_tries,guard_bits=guard_bits,
        ))
    bits=pairs[0].basis.bits
    R=Matrix([[pairs[j].basis[i,0] for j in range(n)] for i in range(n)],bits=bits,complex_=True)
    try:
        L=R.inverse()
    except ZeroDivisionError:
        L=None
    return SimultaneousEigenpairCertificate(spec,tuple(pairs),R,L,L is not None)


def certify_spectrum_auto(A,*,tol=1e-12,maxiter=2000,initial_radius=Fraction(1,1024),max_tries=14,guard_bits=32):
    """Heuristic QR followed by rigorous simultaneous simple-spectrum certification."""
    ap=approx_eig_qr(A,tol=tol,maxiter=maxiter)
    n=A.nrows
    T=[[ap.right_vectors[j][i] for j in range(n)] for i in range(n)]
    cert=certify_simultaneous_simple_eigenpairs(
        A,T,eigenvalues0=ap.eigenvalues,initial_radius=initial_radius,
        max_tries=max_tries,guard_bits=guard_bits,
    )
    return ap,cert


__all__=[
    'ApproxEigenResult','SimilarityEigenDisk','SimpleSpectrumCertificate','SimultaneousEigenpairCertificate',
    'approx_eig_qr','certify_simple_spectrum_similarity','certify_simultaneous_simple_eigenpairs','certify_spectrum_auto',
]
