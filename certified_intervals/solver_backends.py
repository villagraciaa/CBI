"""Optional acceleration backends for certified solvers.

The backends in this module are deliberately proof-free candidate generators.
All final certificates are constructed with CBI interval arithmetic.  GPU or
NumPy floating-point results may therefore improve speed without becoming part
of the proof obligation.

MPI is different: when mpi4py is available under a multi-rank launch, solver
verification can distribute exact interval row work across ranks.  The
resulting norm bounds are reduced as Python exact rationals, not floating-point
reductions.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os


@dataclass(frozen=True, slots=True)
class SolverCapabilities:
    numpy_available: bool
    cupy_available: bool
    gpu_available: bool
    gpu_name: str | None
    gpu_library: str | None
    torch_available: bool
    mpi_available: bool
    mpi_size: int
    mpi_rank: int


@lru_cache(maxsize=1)
def detect_solver_capabilities() -> SolverCapabilities:
    np_ok = False
    cp_ok = False
    torch_ok = False
    torch_gpu_ok = False
    gpu_ok = False
    gpu_name = None
    gpu_library = None
    mpi_ok = False
    mpi_size = 1
    mpi_rank = 0
    try:
        import numpy  # noqa: F401
        np_ok = True
    except Exception:
        pass
    # Avoid importing heavy GPU libraries on CPU-only hosts.  A CUDA runtime
    # advertises itself through device nodes or CUDA_VISIBLE_DEVICES in the
    # environments we support (Colab, SLURM, local NVIDIA).  Explicit GPU
    # requests still fail closed if no backend is found.
    cuda_hint = (
        os.path.exists('/dev/nvidiactl') or os.path.exists('/dev/nvidia0')
        or os.path.exists('/proc/driver/nvidia/version')
        or bool(os.environ.get('NVIDIA_VISIBLE_DEVICES'))
        or bool(os.environ.get('CUDA_VISIBLE_DEVICES'))
    )
    if cuda_hint:
        try:
            import cupy as cp
            cp_ok = True
            try:
                count = int(cp.cuda.runtime.getDeviceCount())
                gpu_ok = count > 0
                if gpu_ok:
                    props = cp.cuda.runtime.getDeviceProperties(0)
                    name = props.get('name', b'')
                    if isinstance(name, bytes):
                        name = name.decode(errors='replace')
                    gpu_name = str(name) or None
                    gpu_library = 'cupy'
            except Exception:
                gpu_ok = False
                gpu_name = None
        except Exception:
            pass
        try:
            import torch
            torch_ok = True
            torch_gpu_ok = bool(torch.cuda.is_available())
            if torch_gpu_ok and not gpu_ok:
                gpu_ok = True
                gpu_name = str(torch.cuda.get_device_name(0))
                gpu_library = 'torch'
        except Exception:
            pass
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        mpi_ok = True
        mpi_size = int(comm.Get_size())
        mpi_rank = int(comm.Get_rank())
    except Exception:
        pass
    return SolverCapabilities(
        numpy_available=np_ok,
        cupy_available=cp_ok,
        gpu_available=gpu_ok,
        gpu_name=gpu_name,
        gpu_library=gpu_library,
        torch_available=torch_ok,
        mpi_available=mpi_ok,
        mpi_size=mpi_size,
        mpi_rank=mpi_rank,
    )


@dataclass(frozen=True, slots=True)
class SolverBackendInfo:
    requested: str
    candidate_backend: str
    verification_backend: str
    mpi_size: int
    mpi_rank: int
    gpu_name: str | None
    verification_certified: bool = True
    verification_note: str | None = None


def _numeric_inverse_python(A):
    from .linalg import _numeric_inverse
    return _numeric_inverse(A)


def _numeric_matmul_python(A, B):
    from .linalg import _numeric_matmul
    return _numeric_matmul(A, B)


def _candidate_numpy(A, B):
    import numpy as np
    a = np.asarray(A, dtype=np.float64)
    b = np.asarray(B, dtype=np.float64)
    # Solve and inverse-preconditioner generation are deliberately candidate-only.
    # Use solve(A,I) rather than an explicit inverse kernel for better numerical
    # behavior; exact interval verification still owns acceptance.
    eye = np.eye(a.shape[0], dtype=np.float64)
    x = np.linalg.solve(a, b)
    r = np.linalg.solve(a, eye)
    return r.tolist(), x.tolist()


def _candidate_cupy(A, B):
    import cupy as cp
    a = cp.asarray(A, dtype=cp.float64)
    b = cp.asarray(B, dtype=cp.float64)
    eye = cp.eye(a.shape[0], dtype=cp.float64)
    x = cp.linalg.solve(a, b)
    r = cp.linalg.solve(a, eye)
    cp.cuda.get_current_stream().synchronize()
    return cp.asnumpy(r).tolist(), cp.asnumpy(x).tolist()


def _candidate_torch(A, B):
    import torch
    dev = torch.device('cuda')
    a = torch.tensor(A, dtype=torch.float64, device=dev)
    b = torch.tensor(B, dtype=torch.float64, device=dev)
    eye = torch.eye(a.shape[0], dtype=torch.float64, device=dev)
    x = torch.linalg.solve(a, b)
    r = torch.linalg.solve(a, eye)
    torch.cuda.synchronize()
    return r.cpu().tolist(), x.cpu().tolist()


def choose_candidate_backend(requested: str, n: int, caps: SolverCapabilities) -> str:
    req = str(requested).lower()
    if req not in {'auto', 'cpu', 'numpy', 'gpu', 'python'}:
        raise ValueError("backend must be one of 'auto', 'cpu', 'numpy', 'gpu', 'python'")
    if req == 'gpu':
        if not caps.gpu_available:
            raise RuntimeError('GPU backend requested but no usable CUDA backend is available')
        return 'cupy_gpu' if caps.gpu_library == 'cupy' else 'torch_gpu'
    if req == 'numpy':
        if not caps.numpy_available:
            raise RuntimeError('NumPy backend requested but NumPy is unavailable')
        return 'numpy_cpu'
    if req == 'python':
        return 'python_cpu'
    if req == 'cpu':
        return 'numpy_cpu' if caps.numpy_available else 'python_cpu'
    # Auto.  GPU launch overhead dominates tiny systems, while larger dense
    # midpoint solves benefit from device BLAS when available.
    if caps.gpu_available and n >= 32:
        return 'cupy_gpu' if caps.gpu_library == 'cupy' else 'torch_gpu'
    if caps.numpy_available:
        return 'numpy_cpu'
    return 'python_cpu'


def candidate_inverse_and_solution(A, B, *, backend='auto'):
    """Return proof-free floating candidate inverse and solution.

    Parameters are ordinary numeric matrices.  B is two-dimensional, with one
    or more right-hand sides.  The caller must certify every returned candidate
    using interval arithmetic before accepting a solution.
    """
    caps = detect_solver_capabilities()
    chosen = choose_candidate_backend(backend, len(A), caps)
    if chosen == 'cupy_gpu':
        R, X = _candidate_cupy(A, B)
    elif chosen == 'torch_gpu':
        R, X = _candidate_torch(A, B)
    elif chosen == 'numpy_cpu':
        R, X = _candidate_numpy(A, B)
    else:
        R = _numeric_inverse_python(A)
        X = _numeric_matmul_python(R, B)
    verification = 'mpi_exact' if caps.mpi_available and caps.mpi_size > 1 else 'cpu_exact'
    info = SolverBackendInfo(
        requested=str(backend),
        candidate_backend=chosen,
        verification_backend=verification,
        mpi_size=caps.mpi_size,
        mpi_rank=caps.mpi_rank,
        gpu_name=caps.gpu_name,
    )
    return R, X, info



def choose_verification_backend(requested, bits: int, caps: SolverCapabilities, *, mpi_size: int | None = None) -> str:
    """Select rigorous verification backend without auto-enabling untested GPU proof code.

    ``gpu_dev`` is intentionally explicit.  Until the exact CUDA GEMM campaign
    is certified, ``auto`` selects multi-rank MPI exact verification when
    available and otherwise the established CPU exact path.
    """
    req = str(requested).lower()
    if req not in {'auto', 'cpu', 'mpi', 'gpu_dev'}:
        raise ValueError("proof_backend must be one of 'auto', 'cpu', 'mpi', 'gpu_dev'")
    size = caps.mpi_size if mpi_size is None else int(mpi_size)
    if req == 'gpu_dev':
        if int(bits) > 256:
            raise ValueError('development exact-GPU proof backend currently requires precision <= 256 bits')
        if not caps.cupy_available or not caps.gpu_available:
            raise RuntimeError('development exact-GPU proof backend requires CuPy and a usable CUDA device')
        return 'gpu_exact_dev'
    if req == 'mpi':
        if not caps.mpi_available:
            raise RuntimeError('MPI proof backend requested but mpi4py is unavailable')
        return 'mpi_exact' if size > 1 else 'cpu_exact'
    if req == 'cpu':
        return 'cpu_exact'
    return 'mpi_exact' if caps.mpi_available and size > 1 else 'cpu_exact'

def mpi_comm_or_none(enabled='auto'):
    """Return MPI.COMM_WORLD when exact distributed verification is enabled."""
    if enabled not in {'auto', True, False}:
        raise ValueError("use_mpi must be 'auto', True, or False")
    if enabled is False:
        return None
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        if comm.Get_size() > 1:
            return comm
        if enabled is True:
            # Explicit True on a one-rank MPI runtime is valid but not useful.
            return comm
    except Exception:
        if enabled is True:
            raise RuntimeError('MPI verification requested but mpi4py is unavailable')
    return None
