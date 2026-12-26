"""Rump-style clustered eigenvalue certification and implicit Hessenberg QR.

This module deliberately separates *candidate generation* from *proof*.

``approx_eig_implicit_qr`` is a standard-library complex floating-point
candidate generator.  It reduces the midpoint matrix to Hessenberg form and
then performs an implicit single-shift QR iteration by chasing a 2x2 unitary
bulge through the active Hessenberg block.  No statement returned by this
routine is rigorous.

``certify_eigencluster_rump`` implements the fixed-point enclosure described in
Rump's verified eigenvalue method.  For an approximate n x k invariant basis
X~ and scalar cluster center lambda~, select k normalization rows V and let P
be the projector that zeros those rows.  With

    B = (A-lambda~ I) P - X~ V^T,

and a point preconditioner R approximating B^{-1}, the correction Y obeys

    g(Y) = -R(A-lambda~ I)X~
           + (I-RB)Y
           + R(PY)(V^T Y).

If an interval matrix Ybox satisfies g(Ybox) strictly inside Ybox, Rump's fixed
point theorem proves the existence of k eigenvalues (counted with
multiplicity), an invariant basis X = X~ + P Y, and restriction
J = lambda~ I + V^T Y inside the returned enclosures.

All accepted fixed-point inclusions are evaluated with this package's complex
interval arithmetic.  The preconditioner is the exact Gaussian-rational
inverse of the midpoint B, so floating-point candidate quality can only cause
failure, never an invalid certificate.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import sqrt

from .complex import ComplexBall
from .core import Interval
from .linalg import Matrix
from ._exact_complex import g, gadd, gsub, gneg, gmat_inverse
from .nonnormal import (
    _complex_matrix, _matrix_midpoint_g, _gmat_to_point, _point_g_matrix,
    _normalise_centers, _nearest_dyadic,
)
from .eigen_clusters import _midpoint_complex


# ---------------------------------------------------------------------------
# Floating candidate generation: Hessenberg + implicit bulge-chasing QR
# ---------------------------------------------------------------------------

def _eye(n):
    return [[1+0j if i == j else 0j for j in range(n)] for i in range(n)]


def _householder_hessenberg(A):
    """Floating unitary similarity Q* A Q = H with upper-Hessenberg H."""
    n = len(A)
    H = [row[:] for row in A]
    Q = _eye(n)
    for k in range(n - 2):
        x = [H[i][k] for i in range(k + 1, n)]
        nx = sqrt(sum(abs(v) ** 2 for v in x))
        if nx == 0:
            continue
        phase = x[0] / abs(x[0]) if x[0] != 0 else 1 + 0j
        v = x[:]
        v[0] += phase * nx
        nv = sqrt(sum(abs(z) ** 2 for z in v))
        if nv == 0:
            continue
        v = [z / nv for z in v]
        for j in range(k, n):
            dot = sum(v[t].conjugate() * H[k + 1 + t][j] for t in range(len(v)))
            for t in range(len(v)):
                H[k + 1 + t][j] -= 2 * v[t] * dot
        for i in range(n):
            dot = sum(H[i][k + 1 + t] * v[t] for t in range(len(v)))
            for t in range(len(v)):
                H[i][k + 1 + t] -= 2 * dot * v[t].conjugate()
        for i in range(n):
            dot = sum(Q[i][k + 1 + t] * v[t] for t in range(len(v)))
            for t in range(len(v)):
                Q[i][k + 1 + t] -= 2 * dot * v[t].conjugate()
        for i in range(k + 2, n):
            if abs(H[i][k]) <= 1e-14 * (1 + nx):
                H[i][k] = 0j
    return H, Q


def _wilkinson_shift(a, b, c, d):
    tr = (a + d) / 2
    disc = ((a - d) / 2) ** 2 + b * c
    root = disc ** 0.5
    l1, l2 = tr + root, tr - root
    return l1 if abs(l1 - d) <= abs(l2 - d) else l2


def _unitary_pair(a: complex, b: complex):
    """Return a 2x2 unitary Q with Q* [a,b]^T = [r,0]^T."""
    r = sqrt(abs(a) ** 2 + abs(b) ** 2)
    if r == 0:
        return (1+0j, 0j, 0j, 1+0j)
    # Columns q1, q2 form an orthonormal basis, q1 parallel to [a,b].
    q00 = a / r
    q10 = b / r
    q01 = -b.conjugate() / r
    q11 = a.conjugate() / r
    return q00, q01, q10, q11


def _apply_pair_similarity(H, Qacc, k, q, n):
    """Apply embedded Q* H Q at adjacent indices k,k+1 and accumulate Q."""
    q00, q01, q10, q11 = q
    # Left multiplication by Q*.
    for j in range(n):
        x, y = H[k][j], H[k + 1][j]
        H[k][j] = q00.conjugate() * x + q10.conjugate() * y
        H[k + 1][j] = q01.conjugate() * x + q11.conjugate() * y
    # Right multiplication by Q.
    for i in range(n):
        x, y = H[i][k], H[i][k + 1]
        H[i][k] = x * q00 + y * q10
        H[i][k + 1] = x * q01 + y * q11
    # Qacc <- Qacc Q.
    for i in range(n):
        x, y = Qacc[i][k], Qacc[i][k + 1]
        Qacc[i][k] = x * q00 + y * q10
        Qacc[i][k + 1] = x * q01 + y * q11


def _implicit_single_shift_step(H, Qacc, lo, hi, mu):
    """One implicit single-shift Hessenberg QR step on indices lo..hi."""
    n = len(H)
    if hi <= lo:
        return
    a = H[lo][lo] - mu
    b = H[lo + 1][lo]
    for k in range(lo, hi):
        if k > lo:
            a = H[k][k - 1]
            b = H[k + 1][k - 1]
        q = _unitary_pair(a, b)
        _apply_pair_similarity(H, Qacc, k, q, n)
        if k > lo:
            H[k + 1][k - 1] = 0j
        # Remove tiny numerical fill below the Hessenberg band.
        for i in range(k + 2, n):
            if i > k + 1 and abs(H[i][k - 1 if k > lo else lo - 1 if lo else 0]) < 1e-30:
                pass


def _backsub(T, j, lam, tiny=1e-14):
    n = len(T)
    y = [0j] * n
    y[j] = 1 + 0j
    for i in range(j - 1, -1, -1):
        rhs = -sum(T[i][k] * y[k] for k in range(i + 1, j + 1))
        den = T[i][i] - lam
        if abs(den) <= tiny * (1 + abs(lam)):
            den = complex(tiny * (1 + abs(lam)), tiny * (i + 1))
        y[i] = rhs / den
    return y


@dataclass(frozen=True, slots=True)
class ImplicitQRApproximation:
    eigenvalues: tuple[complex, ...]
    right_vectors: tuple[tuple[complex, ...], ...]
    schur_vectors: tuple[tuple[complex, ...], ...]
    converged: bool
    iterations: int
    residual_subdiagonal: float


def approx_eig_implicit_qr(A: Matrix, *, tol=1e-12, maxiter=None):
    """Heuristic Householder-Hessenberg implicit bulge-chasing QR.

    This function never certifies eigenvalues.  Its results are suitable only as
    input to one of the rigorous certification routines below or elsewhere in
    the package.
    """
    if not isinstance(A, Matrix) or A.nrows != A.ncols:
        raise ValueError('A must be square Matrix')
    n = A.nrows
    if n == 0:
        return ImplicitQRApproximation((), (), (), True, 0, 0.0)
    M = [[_midpoint_complex(A[i, j]) for j in range(n)] for i in range(n)]
    H, Qacc = _householder_hessenberg(M)
    if maxiter is None:
        maxiter = max(100, 20 * n + 50)
    scale = max(1.0, max(abs(z) for row in H for z in row))
    m = n - 1
    it = 0
    while m > 0 and it < maxiter:
        # Bottom deflation.
        if abs(H[m][m - 1]) <= tol * (abs(H[m - 1][m - 1]) + abs(H[m][m]) + scale * 1e-16):
            H[m][m - 1] = 0j
            m -= 1
            continue
        # Find the top of the active trailing block.
        lo = 0
        for i in range(m - 1, 0, -1):
            if abs(H[i][i - 1]) <= tol * (abs(H[i - 1][i - 1]) + abs(H[i][i]) + scale * 1e-16):
                H[i][i - 1] = 0j
                lo = i
                break
        mu = _wilkinson_shift(H[m - 1][m - 1], H[m - 1][m], H[m][m - 1], H[m][m])
        _implicit_single_shift_step(H, Qacc, lo, m, mu)
        it += 1

    converged = (m == 0)
    vals = [H[i][i] for i in range(n)]
    cols = []
    for j, lam in enumerate(vals):
        y = _backsub(H, j, lam)
        x = [sum(Qacc[i][k] * y[k] for k in range(n)) for i in range(n)]
        sc = max((abs(v) for v in x), default=0.0)
        x = [v / sc for v in x] if sc else [1+0j if i == j else 0j for i in range(n)]
        cols.append(tuple(x))
    schur_cols = tuple(tuple(Qacc[i][j] for i in range(n)) for j in range(n))
    residual = sum(abs(H[i][i - 1]) for i in range(1, n))
    return ImplicitQRApproximation(tuple(vals), tuple(cols), schur_cols, converged, it, residual)


# ---------------------------------------------------------------------------
# Rump-style fixed point cluster certification
# ---------------------------------------------------------------------------

def _point_scalar(value, bits):
    if isinstance(value, ComplexBall):
        re, im = value.real.midpoint, value.imag.midpoint
    elif isinstance(value, complex):
        re, im = Fraction(value.real), Fraction(value.imag)
    elif isinstance(value, tuple) and len(value) == 2:
        re, im = Fraction(value[0]), Fraction(value[1])
    else:
        re, im = Fraction(value), Fraction(0)
    re, im = _nearest_dyadic(re, bits), _nearest_dyadic(im, bits)
    return ComplexBall.point(re, im, bits)


def _matrix_sub_lambda(A: Matrix, lam: ComplexBall):
    n = A.nrows
    return Matrix([[A[i, j] - (lam if i == j else 0) for j in range(n)] for i in range(n)], bits=A.bits, complex_=True)


def _project_rows_zero(Y: Matrix, rows):
    rows = set(rows)
    z = ComplexBall.point(0, 0, Y.bits)
    return Matrix([[z if i in rows else Y[i, j] for j in range(Y.ncols)] for i in range(Y.nrows)], bits=Y.bits, complex_=True)


def _selected_rows(Y: Matrix, rows):
    return Matrix([[Y[r, j] for j in range(Y.ncols)] for r in rows], bits=Y.bits, complex_=True)


def _x_vt(X: Matrix, rows, n):
    z = ComplexBall.point(0, 0, X.bits)
    pos = {int(r): a for a, r in enumerate(rows)}
    return Matrix([[X[i, pos[j]] if j in pos else z for j in range(n)] for i in range(n)], bits=X.bits, complex_=True)


def _right_project_zero_columns(M: Matrix, rows):
    rows = set(rows)
    z = ComplexBall.point(0, 0, M.bits)
    return Matrix([[z if j in rows else M[i, j] for j in range(M.ncols)] for i in range(M.nrows)], bits=M.bits, complex_=True)


def _strict_inside(a: ComplexBall, b: ComplexBall):
    return (b.real.lower < a.real.lower and a.real.upper < b.real.upper and
            b.imag.lower < a.imag.lower and a.imag.upper < b.imag.upper)


def _matrix_strict_inside(A: Matrix, B: Matrix):
    return A.shape == B.shape and all(_strict_inside(A[i, j], B[i, j]) for i in range(A.nrows) for j in range(A.ncols))


def _cb_hull(a: ComplexBall, b: ComplexBall):
    return ComplexBall(a.real.hull(b.real), a.imag.hull(b.imag))


def _matrix_intersection(A: Matrix, B: Matrix):
    rows = []
    for i in range(A.nrows):
        rr = []
        for j in range(A.ncols):
            a, b = A[i, j], B[i, j]
            rl, ru = max(a.real.lower, b.real.lower), min(a.real.upper, b.real.upper)
            il, iu = max(a.imag.lower, b.imag.lower), min(a.imag.upper, b.imag.upper)
            if rl > ru or il > iu:
                raise ArithmeticError('empty Rump enclosure intersection')
            rr.append(ComplexBall.bounds(rl, ru, il, iu, A.bits))
        rows.append(rr)
    return Matrix(rows, bits=A.bits, complex_=True)


def _inflate_matrix(A: Matrix, amount: Fraction):
    return Matrix([[ComplexBall(A[i, j].real.increase(amount), A[i, j].imag.increase(amount))
                    for j in range(A.ncols)] for i in range(A.nrows)], bits=A.bits, complex_=True)


def _matrix_max_abs(A: Matrix):
    return max((A[i, j].abs().upper for i in range(A.nrows) for j in range(A.ncols)), default=Fraction(0))


def _midpoint_exact_B(A0, lamg, Xg, rows):
    n, k = len(A0), len(Xg[0])
    pos = {int(r): a for a, r in enumerate(rows)}
    B = []
    for i in range(n):
        rr = []
        for j in range(n):
            if j in pos:
                rr.append(gneg(Xg[i][pos[j]]))
            else:
                rr.append(gsub(A0[i][j], lamg) if i == j else A0[i][j])
        B.append(rr)
    return B


@dataclass(frozen=True, slots=True)
class RumpClusterCertificate:
    cluster_center: ComplexBall
    cluster_enclosure: ComplexBall
    basis: Matrix
    restriction: Matrix
    normalization_rows: tuple[int, ...]
    correction_box: Matrix
    preconditioner: Matrix
    fixed_point_iterations: int
    strict_fixed_point_inclusion: bool
    at_least_count: int
    matrix_family_is_inexact: bool
    work_bits: int

    @property
    def dimension(self):
        return self.at_least_count


@dataclass(frozen=True, slots=True)
class MultipleSpectrumRumpCertificate:
    clusters: tuple[RumpClusterCertificate, ...]
    multiplicities: tuple[int, ...]
    exact_counts_by_disjointness: bool
    dimension: int
    work_bits: int


def certify_eigencluster_rump(A, lambda_approx, X_approx, *, normalization_rows=None,
                              guard_bits=32, max_steps=None):
    """Rump-style fixed-point certificate for one eigenvalue cluster.

    The returned cluster enclosure contains at least ``k = X_approx.ncols``
    eigenvalues counted with multiplicity.  If multiple returned clusters are
    later shown pairwise disjoint and their counts sum to ``n``, the counts are
    exact by degree/dimension accounting.
    """
    if not isinstance(A, Matrix) or A.nrows != A.ncols:
        raise ValueError('A must be a square Matrix')
    n = A.nrows
    bits = min(1_000_000, A.bits + max(16, int(guard_bits)))
    Ac = _complex_matrix(A, bits)
    Xraw = _complex_matrix(X_approx, bits)
    if Xraw.nrows != n or not (1 <= Xraw.ncols <= n):
        raise ValueError('X_approx must be n by k with 1 <= k <= n')
    k = Xraw.ncols
    lam = _point_scalar(lambda_approx, bits)
    Jraw = Matrix([[lam if i == j else ComplexBall.point(0, 0, bits) for j in range(k)] for i in range(k)], bits=bits, complex_=True)

    xg, _jg, rows = _normalise_centers(Xraw, Jraw, normalization_rows)
    Xc = _gmat_to_point(xg, bits)
    xg = _point_g_matrix(Xc)
    A0 = _matrix_midpoint_g(Ac)
    lamg = (lam.real.lower, lam.imag.lower)

    B0 = _midpoint_exact_B(A0, lamg, xg, rows)
    try:
        Rg = gmat_inverse(B0)
    except ZeroDivisionError as exc:
        raise ArithmeticError('Rump midpoint preconditioner matrix is singular') from exc
    R = _gmat_to_point(Rg, bits)

    M = _matrix_sub_lambda(Ac, lam)
    B = _right_project_zero_columns(M, rows) - _x_vt(Xc, rows, n)
    I = Matrix.identity(n, bits=bits, complex_=True)
    C = -(R @ M @ Xc)
    E = I - R @ B

    def gmap(Y):
        PY = _project_rows_zero(Y, rows)
        VTY = _selected_rows(Y, rows)
        return C + E @ Y + R @ (PY @ VTY)

    # Rump/INTLAB-style epsilon inflation.  We deliberately use an adaptive
    # geometric family of boxes around g(0); the theorem depends only on the
    # final strict inclusion, not on the particular search schedule.
    ulp = Fraction(1, 1 << bits)
    scale = max(_matrix_max_abs(C), ulp)
    if max_steps is None:
        max_steps = 8 + max(1, bits.bit_length())
    accepted = None
    image = None
    accepted_step = 0
    for j in range(max_steps):
        factor = Fraction(1 << j, 8)
        eps = max(4 * ulp, scale * factor)
        Ybox = _inflate_matrix(C, eps)
        G = gmap(Ybox)
        if _matrix_strict_inside(G, Ybox):
            accepted, image, accepted_step = Ybox, G, j + 1
            break
    if accepted is None:
        raise ArithmeticError('Rump fixed-point inclusion failed')

    tight = _matrix_intersection(accepted, image)
    PY = _project_rows_zero(tight, rows)
    VTY = _selected_rows(tight, rows)
    basis = Xc + PY
    J = Matrix([[(lam if i == j else ComplexBall.point(0, 0, bits)) + VTY[i, j]
                 for j in range(k)] for i in range(k)], bits=bits, complex_=True)

    # Independent residual sanity enclosure.  Existence follows from the fixed
    # point theorem; containing zero here checks the returned boxes are coherent.
    residual = Ac @ basis - basis @ J
    if not all(residual[i, j].contains_zero() for i in range(n) for j in range(k)):
        raise ArithmeticError('Rump result failed residual-zero sanity inclusion')

    # rho(|V^T Y|) <= || |V^T Y| ||_inf gives a rigorous scalar cluster disk.
    rad = max((sum((VTY[i, j].abs().upper for j in range(k)), Fraction(0)) for i in range(k)), default=Fraction(0))
    cluster = ComplexBall(lam.real.increase(rad), lam.imag.increase(rad))
    inexact = any(
        Ac[i, j].real.lower != Ac[i, j].real.upper or Ac[i, j].imag.lower != Ac[i, j].imag.upper
        for i in range(n) for j in range(n)
    )
    return RumpClusterCertificate(lam, cluster, basis, J, tuple(rows), tight, R,
                                  accepted_step, True, k, inexact, bits)


def _clusters_disjoint(clusters):
    for i in range(len(clusters)):
        for j in range(i):
            if (clusters[i].cluster_enclosure - clusters[j].cluster_enclosure).abs().lower <= 0:
                return False
    return True


def certify_multiple_spectrum_rump(A, eigenvalues_approx, right_vectors_approx, groups, *, guard_bits=32):
    """Certify a user-specified grouping of approximate eigenvalues by Rump.

    ``groups`` is an iterable of index iterables into ``eigenvalues_approx`` and
    ``right_vectors_approx``.  Each group is certified independently.  If the
    resulting cluster enclosures are pairwise disjoint and the multiplicities
    sum to n, every cluster count is exact.
    """
    if not isinstance(A, Matrix) or A.nrows != A.ncols:
        raise ValueError('A must be a square Matrix')
    n = A.nrows
    vals = list(eigenvalues_approx)
    vecs = [tuple(v) for v in right_vectors_approx]
    if len(vals) != n or len(vecs) != n or any(len(v) != n for v in vecs):
        raise ValueError('approximate eigenvalue/vector dimensions mismatch')
    groups = [tuple(int(i) for i in g_) for g_ in groups]
    flat = [i for g_ in groups for i in g_]
    if sorted(flat) != list(range(n)):
        raise ValueError('groups must partition all eigenvalue indices exactly once')
    certs = []
    for ind in groups:
        k = len(ind)
        if k == 0:
            raise ValueError('empty eigenvalue cluster group')
        lam = sum((vals[i] for i in ind), 0j) / k
        X = [[vecs[j][i] for j in ind] for i in range(n)]
        certs.append(certify_eigencluster_rump(A, lam, X, guard_bits=guard_bits))
    exact = _clusters_disjoint(certs) and sum(c.at_least_count for c in certs) == n
    if not exact:
        raise ArithmeticError('Rump cluster enclosures do not give an exact disjoint spectrum partition')
    bits = max(c.work_bits for c in certs)
    return MultipleSpectrumRumpCertificate(tuple(certs), tuple(c.at_least_count for c in certs), True, n, bits)


def group_approximate_eigenvalues(eigenvalues, *, relative_threshold=1e-8):
    """Heuristic connected grouping of approximate eigenvalues.  NOT a proof."""
    vals = list(eigenvalues)
    n = len(vals)
    scale = max(1.0, max((abs(z) for z in vals), default=1.0))
    thr = abs(float(relative_threshold)) * scale
    unseen = set(range(n))
    out = []
    while unseen:
        s = unseen.pop()
        comp = {s}
        stack = [s]
        while stack:
            i = stack.pop()
            hits = [j for j in list(unseen) if abs(vals[i] - vals[j]) <= thr]
            for j in hits:
                unseen.remove(j)
                comp.add(j)
                stack.append(j)
        out.append(tuple(sorted(comp)))
    return tuple(out)


def certify_multiple_spectrum_rump_auto(A, *, relative_threshold=1e-8, tol=1e-12,
                                        maxiter=None, guard_bits=32):
    """Implicit-QR candidates followed by automatic Rump cluster certification.

    Approximate eigenvalues are grouped only heuristically.  Every accepted
    group is then re-certified from scratch by ``certify_eigencluster_rump``;
    pairwise disjoint certified cluster enclosures and total multiplicity n are
    required before success is returned.
    """
    ap = approx_eig_implicit_qr(A, tol=tol, maxiter=maxiter)
    groups = group_approximate_eigenvalues(ap.eigenvalues, relative_threshold=relative_threshold)
    cert = certify_multiple_spectrum_rump(A, ap.eigenvalues, ap.right_vectors, groups,
                                          guard_bits=guard_bits)
    return ap, groups, cert


__all__ = [
    'ImplicitQRApproximation', 'approx_eig_implicit_qr',
    'RumpClusterCertificate', 'MultipleSpectrumRumpCertificate',
    'certify_eigencluster_rump', 'certify_multiple_spectrum_rump',
    'group_approximate_eigenvalues', 'certify_multiple_spectrum_rump_auto',
]
