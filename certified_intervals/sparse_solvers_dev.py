"""Development-only sparse/structured solvers. No returned result is certified.

CSR proof uses exact integer residual and weighted row dominance; the optional
candidate solver is untrusted. No dense inverse or dense matrix is constructed.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from operator import index
from .core import Interval


@dataclass(frozen=True, slots=True)
class SparseSolverDEVResult:
    enclosure: tuple[Interval, ...] | None
    status: str
    method: str
    residual_upper: Fraction | None = None
    bound: Fraction | None = None
    verification_certified: bool = False
    family_invertible: bool = False
    unique: bool = False


def _iv(x, bits):
    if isinstance(x, Interval):
        if x.bits != bits:
            raise ValueError('mixed interval precision')
        return x
    return Interval.point(x, bits)


def _vec(xs, n, bits):
    out = tuple(_iv(x, bits) for x in xs)
    if len(out) != n:
        raise ValueError('vector length mismatch')
    return out


def _mag(a):
    return max(abs(a.lo), abs(a.hi))


def _mig(a):
    return 0 if a.lo <= 0 <= a.hi else min(abs(a.lo), abs(a.hi))


@dataclass(frozen=True, slots=True)
class RealIntervalCSR:
    """Square real interval CSR, strictly sorted unique column indices per row."""
    indptr: tuple[int, ...]
    indices: tuple[int, ...]
    data: tuple[Interval, ...]
    bits: int = 128

    def __post_init__(self):
        bits = index(self.bits)
        Interval.point(0, bits)  # validate CBI precision
        p = tuple(index(i) for i in self.indptr)
        j = tuple(index(i) for i in self.indices)
        a = tuple(_iv(x, bits) for x in self.data)
        n = len(p)-1
        if n < 1 or p[0] != 0 or p[-1] != len(j) or len(j) != len(a):
            raise ValueError('invalid CSR shape')
        for i in range(n):
            if not 0 <= p[i] <= p[i+1] <= len(j):
                raise ValueError('invalid CSR row pointers')
            prev = -1
            for k in range(p[i], p[i+1]):
                if not prev < j[k] < n:
                    raise ValueError('CSR columns must be sorted, unique and in range')
                prev = j[k]
        object.__setattr__(self, 'indptr', p)
        object.__setattr__(self, 'indices', j)
        object.__setattr__(self, 'data', a)
        object.__setattr__(self, 'bits', bits)

    @property
    def n(self):
        return len(self.indptr)-1

    def row(self, i):
        return range(self.indptr[i], self.indptr[i+1])


def _weights(weights, n):
    w = (1,)*n if weights is None else tuple(index(x) for x in weights)
    if len(w) != n or any(x <= 0 for x in w):
        raise ValueError('weights must be positive integers of length n')
    return w


def _midpoint_raw(a):
    return (a.lo+a.hi)//2


def _point_candidate(candidate, n, bits):
    # Select a single exact dyadic point, even if input conversion rounds.
    v = _vec(candidate, n, bits)
    return tuple(_midpoint_raw(a) for a in v)


def _scipy_candidate(A, b, method, rtol, maxiter, restart):
    """Optional FP64 midpoint candidate, never a proof. O(nnz+n*restart)."""
    import numpy as np
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import cg, bicgstab, gmres
    values = np.fromiter((float(a.midpoint) for a in A.data), dtype=np.float64, count=len(A.data))
    rhs = np.fromiter((float(a.midpoint) for a in b), dtype=np.float64, count=A.n)
    if not np.isfinite(values).all() or not np.isfinite(rhs).all():
        raise ArithmeticError('nonfinite FP64 midpoint; supply a dyadic candidate')
    mat = csr_matrix((values, A.indices, A.indptr), shape=(A.n,A.n))
    diag = mat.diagonal()
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        inv = 1.0/diag
    # CG preconditioner must be positive; caller must establish SPD for CG.
    M = diags(inv) if np.isfinite(inv).all() and (method != 'cg' or (diag > 0).all()) else None
    options = dict(rtol=rtol, atol=0.0, maxiter=maxiter, M=M)
    if method == 'cg':
        x, info = cg(mat, rhs, **options)
    elif method == 'bicgstab':
        x, info = bicgstab(mat, rhs, **options)
    elif method == 'gmres':
        x, info = gmres(mat, rhs, restart=restart, callback_type='legacy', **options)
    else:
        raise ValueError('unknown candidate method')
    # Even an unconverged finite candidate is valid for independent proof.
    if not np.isfinite(x).all():
        raise ArithmeticError(f'nonfinite candidate, solver info={info}')
    return tuple(float(t) for t in x)


def solve_sparse_linear_dev(A: RealIntervalCSR, rhs, *, candidate=None,
                            method='bicgstab', weights=None, rtol=1e-12,
                            maxiter=1000, restart=24):
    """Weighted row-dominance enclosure, not certified until DEV tests pass.

    method: bicgstab, cg (SPD midpoint only), gmres, diagonal, or zero.
    Optional SciPy >=1.14 for iterative candidates. A supplied candidate bypasses
    SciPy. Strict weighted diagonal dominance is necessary for this proof route,
    not for nonsingularity in general. Failed proof returns no enclosure.
    """
    if not isinstance(A, RealIntervalCSR):
        raise TypeError('A must be RealIntervalCSR')
    if method not in ('bicgstab','cg','gmres','diagonal','zero'):
        raise ValueError('unknown candidate method')
    if not isfinite(rtol) or not 0 < rtol < 1 or index(maxiter)<1 or index(restart)<1:
        raise ValueError('invalid iteration settings')
    n, bits = A.n, A.bits
    S = 1 << bits
    b, w = _vec(rhs, n, bits), _weights(weights, n)
    margins, diagonal = [], []
    for i in range(n):
        d, off = None, 0
        for k in A.row(i):
            j, a = A.indices[k], A.data[k]
            if j == i:
                d = a
            else:
                off += _mag(a)*w[j]
        m = (0 if d is None else _mig(d)*w[i])-off
        if m <= 0:
            return SparseSolverDEVResult(None, 'DEV_PROOF_INCONCLUSIVE', 'weighted_csr_dominance')
        margins.append(m)
        diagonal.append(d)
    if candidate is None:
        if method == 'zero':
            candidate = (0,)*n
        elif method == 'diagonal':
            candidate = tuple(b[i].midpoint/diagonal[i].midpoint for i in range(n))
        else:
            candidate = _scipy_candidate(A,b,method,rtol,index(maxiter),min(n,index(restart)))
    x = _point_candidate(candidate,n,bits)
    radius = Fraction(0)
    residual_max = 0
    for i in range(n):
        # Accumulate exact endpoint products on S**2 grid; no per-product rounding.
        lo = hi = 0
        for k in A.row(i):
            a, v = A.data[k], x[A.indices[k]]
            l, h = a.lo*v, a.hi*v
            lo += min(l,h)
            hi += max(l,h)
        r = max(abs(b[i].lo*S-hi), abs(b[i].hi*S-lo))
        residual_max = max(residual_max,r)
        radius = max(radius,Fraction(r,S*margins[i]))
    # |error_i| <= w_i*radius. Outward conversion only once per component.
    out = tuple(Interval.bounds(Fraction(v,S)-wi*radius,Fraction(v,S)+wi*radius,bits)
                for v,wi in zip(x,w))
    return SparseSolverDEVResult(out,'DEV_CPU_PROOF_PENDING','weighted_csr_dominance',
                                 Fraction(residual_max,S*S),radius)


def solve_tridiagonal_dev(lower, diagonal, upper, rhs, *, bits=128):
    """Interval Thomas elimination. O(n) arithmetic/storage, no pivoting.

    A zero-containing pivot gives an inconclusive result, never division by
    zero or an unverified fallback. All interval arithmetic uses CBI.
    """
    d = tuple(_iv(a,bits) for a in diagonal)
    n = len(d)
    if n < 1:
        raise ValueError('empty tridiagonal system')
    l,u,b = _vec(lower,n-1,bits),_vec(upper,n-1,bits),_vec(rhs,n,bits)
    c, y = [], []
    pivot = d[0]
    for i in range(n):
        if _mig(pivot) == 0:
            return SparseSolverDEVResult(None,'DEV_PROOF_INCONCLUSIVE','interval_thomas')
        yi = (b[i] if i == 0 else b[i]-l[i-1]*y[-1])/pivot
        y.append(yi)
        if i+1 < n:
            ci = u[i]/pivot
            c.append(ci)
            pivot = d[i+1]-l[i]*ci
    for i in range(n-2,-1,-1):
        y[i] = y[i]-c[i]*y[i+1]
    return SparseSolverDEVResult(tuple(y),'DEV_CPU_PROOF_PENDING','interval_thomas')


def solve_sparse_nonlinear_dev(func, jacobian, box, *, weights=None):
    """One sparse diagonal Krawczyk image, no pruning or uniqueness claim.

    func must provide inclusion values; jacobian(box) must return an inclusion
    CSR Jacobian with all potentially nonzero entries. C1 on an open set
    containing box is required for a future proof. Returns image only.
    """
    X = tuple(box)
    if not X or not all(isinstance(a,Interval) and a.bits == X[0].bits for a in X):
        raise ValueError('box must contain same-precision real intervals')
    bits, n = X[0].bits, len(X)
    w = _weights(weights,n)
    x = tuple(Interval(_midpoint_raw(a),_midpoint_raw(a),bits) for a in X)
    F = _vec(func(x),n,bits)
    J = jacobian(X)
    if not isinstance(J,RealIntervalCSR) or J.n != n or J.bits != bits:
        raise ValueError('Jacobian shape/precision mismatch')
    delta = tuple(a-b for a,b in zip(X,x))
    image = []
    gamma = Fraction(0)
    one = Interval.point(1,bits)
    for i in range(n):
        diag = next((J.data[k] for k in J.row(i) if J.indices[k] == i),None)
        if diag is None or _mig(diag) == 0:
            return SparseSolverDEVResult(None,'DEV_PROOF_INCONCLUSIVE','diagonal_sparse_krawczyk')
        raw = _midpoint_raw(Interval.point(1/diag.midpoint,bits))
        if raw == 0:
            return SparseSolverDEVResult(None,'DEV_PROOF_INCONCLUSIVE','diagonal_sparse_krawczyk')
        Y = Interval(raw,raw,bits)
        value = x[i]-Y*F[i]
        row = 0
        for k in J.row(i):
            j = J.indices[k]
            c = (one if j == i else Interval.point(0,bits))-Y*J.data[k]
            value += c*delta[j]
            row += _mag(c)*w[j]
        gamma = max(gamma,Fraction(row,(1<<bits)*w[i]))
        image.append(value)
    return SparseSolverDEVResult(tuple(image),'DEV_CPU_PROOF_PENDING','diagonal_sparse_krawczyk',bound=gamma)
