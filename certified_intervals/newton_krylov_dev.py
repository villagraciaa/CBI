"""Opt-in matrix-free damped Newton candidate with MPI/CUDA row callbacks.

All ranks must enter together; only root supplies x0. Callbacks are local,
not collective. GPU callbacks operate on CuPy arrays. No result is certified.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite, sqrt
from operator import index
from .core import Interval
from .sparse_solvers_dev import SparseSolverDEVResult, _point_candidate, _iv, solve_sparse_nonlinear_dev


@dataclass(frozen=True, slots=True)
class NewtonKrylovDEVResult:
    candidate: tuple[float, ...]
    status: str
    converged: bool
    iterations: int
    evaluations: int
    residual_norm: float
    restart: int
    proof: SparseSolverDEVResult | None = None
    proof_box: tuple[Interval, ...] | None = None
    verification_certified: bool = False
    unique: bool = False


class _EvaluationLimit(Exception):
    pass


def solve_newton_krylov_dev(residual_rows, x0=None, *, jvp_rows=None, comm=None,
                            candidate_backend='cpu', gpu_device=None,
                            rtol=1e-10, atol=1e-12, maxiter=50,
                            restart=24, krylov_cycles=4, max_basis_bytes=64*1024**2,
                            max_evaluations=10000, max_backtracks=16,
                            armijo=1e-4, preconditioner=None,
                            interval_func=None, interval_jacobian=None,
                            proof_radius=None, bits=128, weights=None):
    """Solve F(x)=0 approximately, then optionally form a pending interval image.

    residual_rows(x,start,stop) and optional jvp_rows(x,v,start,stop) return
    exactly the requested contiguous rows. Inputs are backend FP64 arrays,
    read-only by contract. Root-only preconditioner(v) is a fixed linear
    approximate inverse within each solve (NumPy vector in/out). Root-only
    interval callbacks follow solve_sparse_nonlinear_dev's inclusion contract.
    max_basis_bytes limits the nominal (restart+1)*n*8 Arnoldi basis only;
    SciPy overhead, vectors, callback storage and GPU pools are not included.
    MPI is host-staged and collective process failures are not recoverable.
    """
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    # Prepare each rank before entering the service protocol. All Python setup
    # failures are propagated before any peer enters the command loop.
    setup_error = None
    try:
        import numpy as np
        if candidate_backend == 'cpu':
            xp, tohost = np, np.asarray
        elif candidate_backend == 'gpu':
            import cupy as xp
            count = xp.cuda.runtime.getDeviceCount()
            device = (0 if count == 1 else None) if gpu_device is None else index(gpu_device)
            if device is None or not 0 <= device < count:
                raise ValueError('select a local GPU explicitly unless exactly one is visible')
            xp.cuda.Device(device).use()
            tohost = xp.asnumpy
        else:
            raise ValueError('candidate_backend must be cpu or gpu')
        if not callable(residual_rows) or (jvp_rows is not None and not callable(jvp_rows)):
            raise TypeError('local callbacks must be callable')
        if rank == 0:
            from scipy.sparse.linalg import LinearOperator, gmres
            x = np.asarray(x0)
            if np.iscomplexobj(x): raise ValueError('real x0 required')
            x = np.array(x, dtype=np.float64, copy=True)
            if x.ndim != 1 or not x.size or not np.isfinite(x).all():
                raise ValueError('x0 must be a nonempty finite real vector')
            n = x.size
            maxiter, restart, krylov_cycles, max_basis_bytes, max_evaluations, max_backtracks = map(index, (maxiter,restart,krylov_cycles,max_basis_bytes,max_evaluations,max_backtracks))
            if min(maxiter,restart,krylov_cycles,max_basis_bytes,max_evaluations) < 1 or max_backtracks < 0:
                raise ValueError('invalid iteration, basis or evaluation cap')
            if not (isfinite(rtol) and 0 <= rtol < 1 and isfinite(atol) and atol >= 0 and (rtol or atol)):
                raise ValueError('invalid tolerance')
            if not isfinite(armijo) or not 0 < armijo < 1:
                raise ValueError('invalid Armijo coefficient')
            restart = min(restart, n, max_basis_bytes//(8*n)-1)
            if restart < 1: raise MemoryError('basis budget cannot hold two FP64 vectors')
            if preconditioner is not None and not callable(preconditioner):
                raise TypeError('preconditioner must be callable')
            proof_args = (interval_func, interval_jacobian, proof_radius)
            if any(a is not None for a in proof_args):
                if not callable(interval_func) or not callable(interval_jacobian) or proof_radius is None:
                    raise ValueError('proof requires both interval callbacks and a positive radius')
                rad = _iv(proof_radius, index(bits))
                if rad.lo <= 0: raise ValueError('proof radius must be strictly positive on the grid')
    except Exception as exc:
        setup_error = f'rank {rank}: {type(exc).__name__}: {exc}'
    if comm is not None:
        errors = comm.allgather(setup_error)
    else:
        errors = [setup_error]
    if any(errors): raise RuntimeError('; '.join(e for e in errors if e))
    if comm is not None:
        configs = comm.allgather((candidate_backend, jvp_rows is not None))
        if any(c != configs[0] for c in configs):
            raise ValueError('all ranks must agree on backend and JVP availability')
        n = comm.bcast(n if rank == 0 else None, root=0)
    start, stop = n*rank//size, n*(rank+1)//size

    def local(command):
        try:
            kind, base, direction = command
            if start == stop:
                return None, np.empty(0, dtype=np.float64)
            # Copy protects candidate state from accidental callback mutation.
            a = xp.array(base, dtype=xp.float64, copy=True)
            if kind == 'f': result = residual_rows(a, start, stop)
            else: result = jvp_rows(a, xp.array(direction, dtype=xp.float64, copy=True), start, stop)
            result = tohost(xp.asarray(result))
            if np.iscomplexobj(result): raise ValueError('real callback output required')
            result = np.array(result, dtype=np.float64, copy=True, order='C')
            if result.shape != (stop-start,) or not np.isfinite(result).all():
                raise ArithmeticError('invalid/nonfinite callback rows')
            return None, result
        except Exception as exc:
            return f'rank {rank}: {type(exc).__name__}: {exc}', None

    if rank != 0:
        # Only root holds the Krylov basis; all peers service row requests.
        while True:
            command = comm.bcast(None, root=0)
            if command is None: return None
            comm.gather(local(command), root=0)

    evaluations = 0
    def evaluate(kind, base, direction=None):
        nonlocal evaluations
        if evaluations >= max_evaluations: raise _EvaluationLimit
        evaluations += 1
        command = (kind, base, direction)
        if comm is not None:
            comm.bcast(command, root=0)
            parts = comm.gather(local(command), root=0)
        else: parts = [local(command)]
        errors = [e for e, _ in parts if e is not None]
        if errors: raise RuntimeError('; '.join(errors))
        return np.concatenate([v for _,v in parts])

    def norm(v):
        # Scaled Euclidean norm prevents avoidable overflow/underflow.
        scale = float(np.max(np.abs(v)))
        if scale == 0: return 0.0
        if not isfinite(scale): return float('inf')
        return scale*float(np.linalg.norm(v/scale))

    converged = False; iterations = 0; fnorm = float('inf')
    status = 'DEV_NEWTON_ITERATION_LIMIT'
    try:
        f = evaluate('f', x); fnorm = norm(f)
        if not isfinite(fnorm): raise ArithmeticError('residual norm overflow')
        initial = fnorm
        threshold = max(atol, rtol*initial)
        eps = sqrt(np.finfo(np.float64).eps)
        M = None
        if preconditioner is not None:
            def apply(v):
                z = np.asarray(preconditioner(v.copy()))
                if np.iscomplexobj(z): raise ValueError('real preconditioner required')
                z = np.asarray(z,dtype=np.float64)
                if z.shape != (n,) or not np.isfinite(z).all(): raise ArithmeticError('invalid preconditioner output')
                return z
            M = LinearOperator((n,n), matvec=apply, dtype=np.float64)
        for k in range(maxiter+1):
            if fnorm <= threshold:
                converged=True; status='DEV_NEWTON_CANDIDATE_CONVERGED'; break
            if k == maxiter: break
            # Analytic JVP preferred. FD is heuristic, not exactly linear;
            # its truncation and rounding error never enters interval proof.
            scale = max(1.0, norm(x))
            if not isfinite(scale): raise ArithmeticError('candidate norm overflow')
            def matvec(v):
                v = np.asarray(v,dtype=np.float64).reshape(n)
                vn = norm(v)
                if vn == 0: return np.zeros(n,dtype=np.float64)
                if not isfinite(vn): raise ArithmeticError('nonfinite Krylov direction')
                if jvp_rows is not None: return evaluate('j',x,v)
                # normalize before perturbing to avoid h overflow for tiny v.
                delta = eps*scale
                trial = x + delta*(v/vn)
                if not np.isfinite(trial).all() or np.array_equal(trial,x):
                    raise ArithmeticError('unrepresentable finite-difference perturbation')
                value = ((evaluate('f',trial)-f)/delta)*vn
                if not np.isfinite(value).all(): raise ArithmeticError('nonfinite finite-difference JVP')
                return value
            operator = LinearOperator((n,n),matvec=matvec,dtype=np.float64)
            # Inexact Newton forcing, conservative cap for early iterations.
            eta = min(0.5,max(1e-8,0.5*sqrt(fnorm/initial)))
            step, info = gmres(operator,-f,M=M,restart=restart,maxiter=krylov_cycles,rtol=eta,atol=0.0)
            if not np.isfinite(step).all() or norm(step)==0:
                status='DEV_KRYLOV_STAGNATION'; break
            # Even a truncated Krylov solution is acceptable only if actual
            # nonlinear residual decreases; gmres info is not a proof.
            accepted=False
            for backtrack in range(max_backtracks+1):
                alpha=2.0**(-backtrack)
                trial=x+alpha*step
                if not np.isfinite(trial).all() or np.array_equal(trial,x): continue
                ft=evaluate('f',trial); nt=norm(ft)
                if isfinite(nt) and nt < fnorm and nt <= (1-armijo*alpha)*fnorm:
                    x,f,fnorm=trial,ft,nt; iterations+=1; accepted=True; break
            if not accepted:
                status='DEV_LINE_SEARCH_STAGNATION'; break
    except _EvaluationLimit:
        status='DEV_EVALUATION_LIMIT'
    finally:
        # Workers must be released even if root-side SciPy or a callback fails.
        if comm is not None: comm.bcast(None,root=0)
    proof=None; box=None
    if proof_radius is not None:
        raw=_point_candidate(tuple(map(float,x)),n,bits)
        box=tuple(Interval(a-rad.hi,a+rad.hi,bits) for a in raw)
        proof=solve_sparse_nonlinear_dev(interval_func,interval_jacobian,box,weights=weights)
    return NewtonKrylovDEVResult(tuple(map(float,x)),status,converged,iterations,evaluations,fnorm,restart,proof,box)
