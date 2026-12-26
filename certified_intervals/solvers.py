"""High-level verified linear and nonlinear solvers.

Scientific contract
-------------------
Candidate generation may use ordinary floating-point CPU or GPU linear algebra.
No candidate result is trusted.  Acceptance is controlled solely by outward-
rounded CBI interval arithmetic.

For linear systems, with a dyadic point preconditioner R,

    C = I - R A,      gamma = ||C||_inf.

If gamma < 1, every A represented by the interval matrix is nonsingular.  For a
point candidate x0 and residual r = b - A x0,

    e = R r,          ||d||_inf <= ||e||_inf / (1-gamma),

so x0 + d encloses the solution of every represented system.

For nonlinear systems the Krawczyk map is

    K(X) = x0 - Y F(x0) + (I - Y J(X))(X - x0).

K(X) strictly inside X certifies a unique root in X under the standard C1
hypotheses and an inclusion Jacobian J(X).  Disjoint K(X) and X certifies no
root in X.  Unresolved boxes may be contracted and bisected.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, log2

from .core import Interval
from .linalg import Matrix, _new_matrix
from .solver_backends import (
    SolverBackendInfo,
    candidate_inverse_and_solution,
    detect_solver_capabilities,
    choose_verification_backend,
    mpi_comm_or_none,
)


def _abs_upper(x: Interval) -> Fraction:
    return max(abs(x.lower), abs(x.upper))


def _zero(bits: int) -> Interval:
    return Interval.point(0, bits)


def _one(bits: int) -> Interval:
    return Interval.point(1, bits)


def _matrix_rhs(A: Matrix, rhs):
    n = A.nrows
    vector = not isinstance(rhs, Matrix)
    if vector:
        vals = list(rhs)
        if len(vals) != n:
            raise ValueError('right-hand vector length mismatch')
        B = Matrix([[v] for v in vals], bits=A.bits)
    else:
        B = rhs
        if B.nrows != n or B.bits != A.bits or B.is_complex != A.is_complex:
            raise ValueError('right-hand matrix mismatch')
    return B, vector


def _midpoint_numeric_matrix(A: Matrix):
    if A.is_complex:
        raise NotImplementedError('Stage 38 high-level verified solver currently supports real matrices')
    return [[float(x.midpoint) for x in row] for row in A.rows]


def _point_matrix(values, bits: int) -> Matrix:
    return Matrix([[Interval.point(v, bits) for v in row] for row in values], bits=bits)


def _matrix_from_rows(rows, bits: int) -> Matrix:
    return Matrix(rows, bits=bits)


def _linear_verify_cpu(A: Matrix, B: Matrix, R: Matrix, X0: Matrix):
    n = A.nrows
    I = Matrix.identity(n, bits=A.bits)
    C = I - (R @ A)
    gamma = C.norm_inf_upper()
    residual = B - (A @ X0)
    E = R @ residual
    etas = []
    for j in range(B.ncols):
        etas.append(max((_abs_upper(E[i, j]) for i in range(n)), default=Fraction(0)))
    residual_norms = []
    for j in range(B.ncols):
        residual_norms.append(max((_abs_upper(residual[i, j]) for i in range(n)), default=Fraction(0)))
    return gamma, tuple(etas), tuple(residual_norms)


def _dot_interval(a, b, bits):
    s = _zero(bits)
    for x, y in zip(a, b):
        s = s + x * y
    return s


def _linear_verify_gpu_dev(A: Matrix, B: Matrix, R: Matrix, X0: Matrix):
    """Development exact-CUDA verification path.

    The arithmetic is designed to be rigorous, but this implementation is not
    accepted as a certified backend until the Stage 39+ real-GPU campaign is
    completed.  Callers must label any result accordingly.
    """
    from .gpu_exact import encode_interval_matrix_256, gpu_interval_gemm_256_encoded

    EA = encode_interval_matrix_256(A)
    ER = encode_interval_matrix_256(R)
    EX = encode_interval_matrix_256(X0)
    AX = gpu_interval_gemm_256_encoded(EA, EX, output_bits=A.bits)
    residual = B - AX
    Eres = encode_interval_matrix_256(residual)
    RA = gpu_interval_gemm_256_encoded(ER, EA, output_bits=A.bits)
    C = Matrix.identity(A.nrows, bits=A.bits) - RA
    E = gpu_interval_gemm_256_encoded(ER, Eres, output_bits=A.bits)
    gamma = C.norm_inf_upper()
    etas = []
    residual_norms = []
    for j in range(B.ncols):
        etas.append(max((_abs_upper(E[i, j]) for i in range(A.nrows)), default=Fraction(0)))
        residual_norms.append(max((_abs_upper(residual[i, j]) for i in range(A.nrows)), default=Fraction(0)))
    return gamma, tuple(etas), tuple(residual_norms)


def _linear_verify_mpi_gpu_dev(A: Matrix, B: Matrix, R: Matrix, X0: Matrix, comm):
    """Development hybrid MPI+exact-CUDA row verification.

    Each rank computes a deterministic output-row slice with the exact CUDA
    interval GEMM kernel, then exact Interval rows and Fraction norm bounds are
    gathered through mpi4py.  GPU assignment is controlled externally by the
    launcher (for example CUDA_VISIBLE_DEVICES per rank).
    """
    from .gpu_exact import gpu_interval_gemm_256

    n = A.nrows
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    # Contiguous row blocks reduce device launch and host-transfer overhead.
    q, r = divmod(n, size)
    rs = rank * q + min(rank, r)
    re = rs + q + (1 if rank < r else 0)

    local_ax = gpu_interval_gemm_256(A, X0, row_start=rs, row_end=re) if re > rs else None
    chunks = comm.allgather((rs, re, local_ax.rows if local_ax is not None else []))
    ax_rows = [[_zero(A.bits) for _ in range(B.ncols)] for _ in range(n)]
    for a, b, rows in chunks:
        for off, row in enumerate(rows):
            ax_rows[a + off] = list(row)
    AX = Matrix(ax_rows, bits=A.bits)
    residual = B - AX

    local_ra = gpu_interval_gemm_256(R, A, row_start=rs, row_end=re) if re > rs else None
    ra_chunks = comm.allgather((rs, re, local_ra.rows if local_ra is not None else []))
    ra_rows = [[_zero(A.bits) for _ in range(n)] for _ in range(n)]
    for a, b, rows in ra_chunks:
        for off, row in enumerate(rows):
            ra_rows[a + off] = list(row)
    RA = Matrix(ra_rows, bits=A.bits)
    C = Matrix.identity(n, bits=A.bits) - RA

    local_e = gpu_interval_gemm_256(R, residual, row_start=rs, row_end=re) if re > rs else None
    e_chunks = comm.allgather((rs, re, local_e.rows if local_e is not None else []))
    e_rows = [[_zero(A.bits) for _ in range(B.ncols)] for _ in range(n)]
    for a, b, rows in e_chunks:
        for off, row in enumerate(rows):
            e_rows[a + off] = list(row)
    E = Matrix(e_rows, bits=A.bits)

    local_gamma = max((sum((_abs_upper(C[i, j]) for j in range(n)), Fraction(0))
                       for i in range(rs, re)), default=Fraction(0))
    local_eta = tuple(max((_abs_upper(E[i, j]) for i in range(rs, re)), default=Fraction(0))
                      for j in range(B.ncols))
    local_rnorm = tuple(max((_abs_upper(residual[i, j]) for i in range(rs, re)), default=Fraction(0))
                        for j in range(B.ncols))
    gammas = comm.allgather(local_gamma)
    eta_chunks = comm.allgather(local_eta)
    rn_chunks = comm.allgather(local_rnorm)
    gamma = max(gammas, default=Fraction(0))
    etas = tuple(max(chunk[j] for chunk in eta_chunks) for j in range(B.ncols))
    residual_norms = tuple(max(chunk[j] for chunk in rn_chunks) for j in range(B.ncols))
    return gamma, etas, residual_norms


def _linear_verify_mpi(A: Matrix, B: Matrix, R: Matrix, X0: Matrix, comm):
    """Distributed exact row verification.

    Every rank owns a deterministic subset of output rows.  Residual rows are
    all-gathered as exact Interval objects.  Norm reductions use Python exact
    Fraction values gathered from all ranks, avoiding floating MPI reductions.
    """
    n = A.nrows
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    local_idx = list(range(rank, n, size))
    bits = A.bits

    # Residual rows b_i - A_i X0 are independent and distribute naturally.
    local_res = []
    for i in local_idx:
        row = []
        for j in range(B.ncols):
            col = [X0[k, j] for k in range(n)]
            row.append(B[i, j] - _dot_interval(A.rows[i], col, bits))
        local_res.append((i, row))
    chunks = comm.allgather(local_res)
    residual_rows = [[_zero(bits) for _ in range(B.ncols)] for _ in range(n)]
    for chunk in chunks:
        for i, row in chunk:
            residual_rows[i] = row

    local_gamma = Fraction(0)
    local_eta = [Fraction(0) for _ in range(B.ncols)]
    local_rnorm = [Fraction(0) for _ in range(B.ncols)]
    for i in local_idx:
        # Row i of C = I - R A.
        row_sum = Fraction(0)
        for j in range(n):
            colA = [A[k, j] for k in range(n)]
            rij = _dot_interval(R.rows[i], colA, bits)
            cij = (_one(bits) if i == j else _zero(bits)) - rij
            row_sum += _abs_upper(cij)
        if row_sum > local_gamma:
            local_gamma = row_sum
        # Row i of E = R residual.
        for j in range(B.ncols):
            colr = [residual_rows[k][j] for k in range(n)]
            eij = _dot_interval(R.rows[i], colr, bits)
            local_eta[j] = max(local_eta[j], _abs_upper(eij))
            local_rnorm[j] = max(local_rnorm[j], _abs_upper(residual_rows[i][j]))

    gammas = comm.allgather(local_gamma)
    eta_chunks = comm.allgather(tuple(local_eta))
    rn_chunks = comm.allgather(tuple(local_rnorm))
    gamma = max(gammas, default=Fraction(0))
    etas = tuple(max(chunk[j] for chunk in eta_chunks) for j in range(B.ncols))
    residual_norms = tuple(max(chunk[j] for chunk in rn_chunks) for j in range(B.ncols))
    return gamma, etas, residual_norms


@dataclass(frozen=True, slots=True)
class CertifiedLinearSolution:
    enclosure: tuple[Interval, ...] | Matrix
    status: str
    family_invertible: bool
    gamma: Fraction
    radii: tuple[Fraction, ...]
    residual_norm_upper: tuple[Fraction, ...]
    proof_method: str
    backend: SolverBackendInfo


@dataclass(frozen=True, slots=True)
class CertifiedNonlinearSolution:
    enclosure: tuple[Interval, ...] | None
    status: str
    unique: bool
    iterations: int
    subdivisions: int
    proof_method: str
    backend: SolverBackendInfo
    message: str


def recommended_precision_bits(decimal_digits: int, condition_bound=1, guard_digits: int = 8) -> int:
    """Conservative binary precision budget from a decimal target.

    The condition bound is a user-supplied or externally certified upper bound.
    This function is a planning policy, not itself a conditioning certificate.
    """
    D = int(decimal_digits)
    G = int(guard_digits)
    if D < 1 or G < 0:
        raise ValueError('decimal_digits must be positive and guard_digits nonnegative')
    k = float(condition_bound)
    if not k >= 1:
        raise ValueError('condition_bound must be >= 1')
    import math
    return int(ceil((D + math.log10(k) + G) * log2(10)))


def solve_linear_verified(A: Matrix, rhs, *, backend='auto', use_mpi='auto',
                          proof_backend='auto', return_certificate=True):
    """Fast verified solve for a real interval linear system.

    ``backend`` controls proof-free candidate generation. ``proof_backend``
    controls verification:

    * ``auto``: certified multi-rank MPI exact verification when available,
      otherwise certified CPU exact verification;
    * ``cpu`` / ``mpi``: force an established certified proof path;
    * ``gpu_dev``: exercise the new exact integer CUDA proof implementation.
      This path is deliberately marked development-only until real-GPU
      certification is completed.

    GPU candidate generation remains safe in every mode because candidates are
    never trusted without an independent verification path.
    """
    if not isinstance(A, Matrix) or A.nrows != A.ncols:
        raise ValueError('A must be a square Matrix')
    if A.is_complex:
        raise NotImplementedError('Stage 39 high-level solver currently supports real matrices')
    B, vector = _matrix_rhs(A, rhs)
    n = A.nrows
    Amid = _midpoint_numeric_matrix(A)
    Bmid = _midpoint_numeric_matrix(B)

    caps = detect_solver_capabilities()
    comm = mpi_comm_or_none(use_mpi)
    mpi_size = int(comm.Get_size()) if comm is not None else 1
    proof = choose_verification_backend(proof_backend, A.bits, caps, mpi_size=mpi_size)

    if proof == 'mpi_exact' and comm is not None and comm.Get_size() > 1:
        rank = int(comm.Get_rank())
        if rank == 0:
            Rf, Xf, info = candidate_inverse_and_solution(Amid, Bmid, backend=backend)
            payload = (Rf, Xf, info)
        else:
            payload = None
        Rf, Xf, info = comm.bcast(payload, root=0)
        info = SolverBackendInfo(
            requested=info.requested,
            candidate_backend=info.candidate_backend,
            verification_backend='mpi_exact',
            mpi_size=int(comm.Get_size()),
            mpi_rank=int(comm.Get_rank()),
            gpu_name=info.gpu_name,
            verification_certified=True,
        )
    elif proof == 'gpu_exact_dev' and comm is not None and comm.Get_size() > 1:
        rank = int(comm.Get_rank())
        if rank == 0:
            Rf, Xf, info = candidate_inverse_and_solution(Amid, Bmid, backend=backend)
            payload = (Rf, Xf, info)
        else:
            payload = None
        Rf, Xf, info = comm.bcast(payload, root=0)
        info = SolverBackendInfo(
            requested=info.requested,
            candidate_backend=info.candidate_backend,
            verification_backend='mpi_gpu_exact_dev',
            mpi_size=int(comm.Get_size()),
            mpi_rank=int(comm.Get_rank()),
            gpu_name=info.gpu_name,
            verification_certified=False,
            verification_note='exact CUDA proof kernel coded but real-GPU certification deferred',
        )
    else:
        Rf, Xf, info = candidate_inverse_and_solution(Amid, Bmid, backend=backend)
        if proof == 'gpu_exact_dev':
            info = SolverBackendInfo(
                requested=info.requested,
                candidate_backend=info.candidate_backend,
                verification_backend='gpu_exact_dev',
                mpi_size=mpi_size,
                mpi_rank=(int(comm.Get_rank()) if comm is not None else 0),
                gpu_name=info.gpu_name,
                verification_certified=False,
                verification_note='exact CUDA proof kernel coded but real-GPU certification deferred',
            )
        else:
            info = SolverBackendInfo(
                requested=info.requested,
                candidate_backend=info.candidate_backend,
                verification_backend='cpu_exact',
                mpi_size=mpi_size,
                mpi_rank=(int(comm.Get_rank()) if comm is not None else 0),
                gpu_name=info.gpu_name,
                verification_certified=True,
            )

    R = _point_matrix(Rf, A.bits)
    X0 = _point_matrix(Xf, A.bits)
    if proof == 'mpi_exact' and comm is not None and comm.Get_size() > 1:
        gamma, etas, residual_norms = _linear_verify_mpi(A, B, R, X0, comm)
    elif proof == 'gpu_exact_dev' and comm is not None and comm.Get_size() > 1:
        gamma, etas, residual_norms = _linear_verify_mpi_gpu_dev(A, B, R, X0, comm)
    elif proof == 'gpu_exact_dev':
        gamma, etas, residual_norms = _linear_verify_gpu_dev(A, B, R, X0)
    else:
        gamma, etas, residual_norms = _linear_verify_cpu(A, B, R, X0)
    if not gamma < 1:
        raise ArithmeticError('verified linear solve failed: ||I-RA||_inf >= 1')
    denom = Fraction(1) - gamma
    radii = tuple(eta / denom for eta in etas)
    rows = []
    for i in range(n):
        row = []
        for j in range(B.ncols):
            x = X0[i, j]
            r = radii[j]
            row.append(Interval.bounds(x.lower - r, x.upper + r, A.bits))
        rows.append(row)
    X = _matrix_from_rows(rows, A.bits)
    enclosure = tuple(X[i, 0] for i in range(n)) if vector else X
    certified = bool(info.verification_certified)
    result = CertifiedLinearSolution(
        enclosure=enclosure,
        status='CERTIFIED' if certified else 'DEV_GPU_PROOF_PENDING',
        family_invertible=certified,
        gamma=gamma,
        radii=radii,
        residual_norm_upper=residual_norms,
        proof_method=('preconditioned_neumann_residual' if certified
                      else 'preconditioned_neumann_residual_gpu_exact_dev'),
        backend=info,
    )
    return result if return_certificate else enclosure


def _box_intersection(a, b):
    out = []
    for x, y in zip(a, b):
        z = x.intersect(y)
        if z is None:
            return None
        out.append(z)
    return tuple(out)


def _strictly_inside(inner, outer):
    return all(o.strictly_contains_interval(i) for i, o in zip(inner, outer))


def _box_same(a, b):
    return all(x.lo == y.lo and x.hi == y.hi and x.bits == y.bits for x, y in zip(a, b))


def _widest_index(box):
    return max(range(len(box)), key=lambda i: box[i].width)


def _krawczyk_image(func, jacobian, box, *, backend='auto', use_mpi='auto', proof_backend='auto'):
    n = len(box)
    bits = box[0].bits
    x0 = tuple(Interval.point(x.midpoint, bits) for x in box)
    f0 = tuple(func(x0))
    if len(f0) != n or not all(isinstance(y, Interval) and y.bits == bits for y in f0):
        raise TypeError('func must return n Intervals at matching precision')
    JX = jacobian(box)
    if not isinstance(JX, Matrix) or JX.shape != (n, n) or JX.bits != bits or JX.is_complex:
        raise TypeError('jacobian must return an n x n real Matrix at matching precision')
    Jmid = [[float(JX[i, j].midpoint) for j in range(n)] for i in range(n)]
    I_num = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    caps = detect_solver_capabilities()
    comm = mpi_comm_or_none(use_mpi)
    mpi_size = int(comm.Get_size()) if comm is not None else 1
    proof = choose_verification_backend(proof_backend, bits, caps, mpi_size=mpi_size)

    if comm is not None and comm.Get_size() > 1 and proof in {'mpi_exact', 'gpu_exact_dev'}:
        if comm.Get_rank() == 0:
            Yf, _, info = candidate_inverse_and_solution(Jmid, I_num, backend=backend)
            payload = (Yf, info)
        else:
            payload = None
        Yf, info = comm.bcast(payload, root=0)
    else:
        Yf, _, info = candidate_inverse_and_solution(Jmid, I_num, backend=backend)

    if proof == 'gpu_exact_dev':
        info = SolverBackendInfo(
            info.requested, info.candidate_backend,
            'mpi_gpu_exact_dev' if comm is not None and comm.Get_size() > 1 else 'gpu_exact_dev',
            mpi_size, int(comm.Get_rank()) if comm is not None else 0, info.gpu_name,
            False, 'exact CUDA Krawczyk matrix products coded but real-GPU certification deferred',
        )
    elif proof == 'mpi_exact' and comm is not None and comm.Get_size() > 1:
        info = SolverBackendInfo(info.requested, info.candidate_backend, 'mpi_exact',
                                 mpi_size, int(comm.Get_rank()), info.gpu_name, True, None)
    else:
        info = SolverBackendInfo(info.requested, info.candidate_backend, 'cpu_exact',
                                 mpi_size, int(comm.Get_rank()) if comm is not None else 0, info.gpu_name, True, None)

    Y = _point_matrix(Yf, bits)
    yf0 = Y @ f0
    center = [x0[i] - yf0[i] for i in range(n)]
    delta = [box[i] - x0[i] for i in range(n)]

    if proof == 'gpu_exact_dev':
        from .gpu_exact import gpu_interval_gemm_256
        if comm is not None and comm.Get_size() > 1:
            rank = int(comm.Get_rank()); size = int(comm.Get_size())
            q, r = divmod(n, size)
            rs = rank*q + min(rank, r)
            re = rs + q + (1 if rank < r else 0)
            local_yj = gpu_interval_gemm_256(Y, JX, row_start=rs, row_end=re) if re > rs else None
            chunks = comm.allgather((rs, local_yj.rows if local_yj is not None else []))
            yj_rows = [[_zero(bits) for _ in range(n)] for _ in range(n)]
            for a, rows in chunks:
                for off, row in enumerate(rows):
                    yj_rows[a+off] = list(row)
            YJ = Matrix(yj_rows, bits=bits)
            C = Matrix.identity(n, bits=bits) - YJ
            D = Matrix([[d] for d in delta], bits=bits)
            local_cd = gpu_interval_gemm_256(C, D, row_start=rs, row_end=re) if re > rs else None
            cd_chunks = comm.allgather((rs, local_cd.rows if local_cd is not None else []))
            image = [None]*n
            for a, rows in cd_chunks:
                for off, row in enumerate(rows):
                    image[a+off] = center[a+off] + row[0]
            image = tuple(image)
        else:
            YJ = gpu_interval_gemm_256(Y, JX)
            C = Matrix.identity(n, bits=bits) - YJ
            D = Matrix([[d] for d in delta], bits=bits)
            cd = gpu_interval_gemm_256(C, D)
            image = tuple(center[i] + cd[i, 0] for i in range(n))
        return image, info

    if comm is not None and comm.Get_size() > 1 and proof == 'mpi_exact':
        rank = int(comm.Get_rank()); size = int(comm.Get_size())
        local = []
        for i in range(rank, n, size):
            cdelta = _zero(bits)
            for j in range(n):
                yj = _zero(bits)
                for k in range(n):
                    yj = yj + Y[i, k] * JX[k, j]
                cij = (_one(bits) if i == j else _zero(bits)) - yj
                cdelta = cdelta + cij * delta[j]
            local.append((i, center[i] + cdelta))
        chunks = comm.allgather(local)
        image = [None] * n
        for chunk in chunks:
            for i, val in chunk:
                image[i] = val
        image = tuple(image)
    else:
        C = Matrix.identity(n, bits=bits) - (Y @ JX)
        cd = C @ delta
        image = tuple(center[i] + cd[i] for i in range(n))
    return image, info


def solve_nonlinear_verified(func, jacobian, box, *, backend='auto', use_mpi='auto',
                             proof_backend='auto', max_iterations=12, max_subdivisions=64):
    """Verified multidimensional root solver using Krawczyk contraction.

    ``func`` must be an interval inclusion function and ``jacobian`` must return
    an interval matrix enclosing every Jacobian on the supplied box.
    """
    current = tuple(box)
    if not current or not all(isinstance(x, Interval) for x in current):
        raise TypeError('box must be a nonempty sequence of Intervals')
    bits = current[0].bits
    if any(x.bits != bits for x in current):
        raise ValueError('all box intervals must have matching precision')
    subdivisions = 0
    last_info = None
    # Depth-first deterministic queue.  For this initial API a unique proof is
    # returned immediately; multiple unresolved branches return UNRESOLVED.
    queue = [(current, 0)]
    survivors = []
    total_iters = 0
    while queue:
        X, depth = queue.pop()
        local = X
        resolved = False
        for _ in range(max_iterations):
            total_iters += 1
            K, info = _krawczyk_image(func, jacobian, local, backend=backend, use_mpi=use_mpi,
                                      proof_backend=proof_backend)
            last_info = info
            if not info.verification_certified:
                return CertifiedNonlinearSolution(
                    enclosure=K,
                    status='DEV_GPU_PROOF_PENDING',
                    unique=False,
                    iterations=total_iters,
                    subdivisions=subdivisions,
                    proof_method='krawczyk_gpu_exact_dev',
                    backend=info,
                    message='development exact-GPU Krawczyk image computed; certification deferred',
                )
            inter = _box_intersection(local, K)
            if inter is None:
                resolved = True
                break
            if _strictly_inside(K, local):
                return CertifiedNonlinearSolution(
                    enclosure=K,
                    status='UNIQUE',
                    unique=True,
                    iterations=total_iters,
                    subdivisions=subdivisions,
                    proof_method='krawczyk',
                    backend=info,
                    message='Krawczyk image strictly contained in box',
                )
            if _box_same(inter, local):
                break
            local = inter
        if resolved:
            continue
        if subdivisions < max_subdivisions:
            idx = _widest_index(local)
            a, b = local[idx].bisect()
            left = list(local); right = list(local)
            left[idx] = a; right[idx] = b
            # Right pushed first so left is processed first deterministically.
            queue.append((tuple(right), depth + 1))
            queue.append((tuple(left), depth + 1))
            subdivisions += 1
        else:
            survivors.append(local)
            break
    if not survivors and not queue:
        caps = detect_solver_capabilities()
        if last_info is None:
            last_info = SolverBackendInfo(str(backend), 'none', 'cpu_exact', caps.mpi_size, caps.mpi_rank, caps.gpu_name)
        return CertifiedNonlinearSolution(
            enclosure=None,
            status='EMPTY',
            unique=False,
            iterations=total_iters,
            subdivisions=subdivisions,
            proof_method='krawczyk',
            backend=last_info,
            message='all explored boxes excluded by disjoint Krawczyk images',
        )
    return CertifiedNonlinearSolution(
        enclosure=survivors[0] if survivors else (queue[0][0] if queue else current),
        status='UNRESOLVED',
        unique=False,
        iterations=total_iters,
        subdivisions=subdivisions,
        proof_method='krawczyk',
        backend=last_info,
        message='subdivision or contraction limit reached without proof',
    )
