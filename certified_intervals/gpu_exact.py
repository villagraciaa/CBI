"""Development exact-GPU proof kernels for CBI verified solvers.

This module is intentionally *not* part of the certified proof path yet.
It implements an exact integer CUDA interval-GEMM backend on a 256-bit binary
proof grid, but Stage 39 marks it as development-only until the dedicated GPU
certification campaign is executed.

The public invariant is fail-closed:

* ``auto`` solver verification does not select this backend.
* callers must explicitly request ``proof_backend='gpu_dev'``;
* results that depend on it are labeled as development evidence rather than as
  certified mathematical conclusions.

Mathematical representation
---------------------------
CBI intervals have integer endpoints ``q`` on a 2**-bits grid.  Inputs with
``bits <= 256`` are lifted exactly to the 2**-256 proof grid.  Each matrix then
uses one nonnegative outward scaling shift ``s`` so every encoded endpoint fits
in a signed-magnitude 256-bit payload:

    lower -> floor(q / 2**s)
    upper -> ceil (q / 2**s)

This widens the matrix, never narrows it.  For encoded matrices A and B, the
CUDA kernel forms every interval endpoint product exactly with 256x256 ->
512-bit integer multiplication, outward rescales products to the 2**-256 output
grid, and accumulates dot products in signed 640-bit magnitudes.

The host rejects ``s_A + s_B > 256`` and any 640-bit accumulation overflow.
No floating-point arithmetic is used in the proof kernel itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

from .core import Interval
from .linalg import Matrix

GPU_EXACT_PROOF_GRID_BITS = 256
GPU_EXACT_PROOF_STATUS = 'DEVELOPMENT_UNCERTIFIED'
_MAX_U256 = (1 << 256) - 1
_MASK64 = (1 << 64) - 1


def _ceil_div_pow2(q: int, shift: int) -> int:
    if shift == 0:
        return q
    d = 1 << shift
    return -((-q) // d)


def _to_raw256(q: int, bits: int) -> int:
    if bits > GPU_EXACT_PROOF_GRID_BITS:
        raise ValueError(
            'development exact-GPU proof backend currently requires interval precision <= 256 bits'
        )
    return int(q) << (GPU_EXACT_PROOF_GRID_BITS - bits)


def _choose_outward_shift(raw_lo: list[int], raw_hi: list[int]) -> tuple[int, list[int], list[int]]:
    max_abs = 0
    for q in raw_lo:
        max_abs = max(max_abs, abs(q))
    for q in raw_hi:
        max_abs = max(max_abs, abs(q))
    shift = max(0, max_abs.bit_length() - 256)
    while True:
        if shift:
            d = 1 << shift
            lo = [q // d for q in raw_lo]
            hi = [_ceil_div_pow2(q, shift) for q in raw_hi]
        else:
            lo = list(raw_lo)
            hi = list(raw_hi)
        if all(abs(q) <= _MAX_U256 for q in lo) and all(abs(q) <= _MAX_U256 for q in hi):
            return shift, lo, hi
        shift += 1


def _pack_signed(values, np):
    n = len(values)
    signs = np.empty(n, dtype=np.int8)
    mags = np.empty((n, 4), dtype=np.uint64)
    for i, q0 in enumerate(values):
        q = int(q0)
        if q == 0:
            signs[i] = 0
            m = 0
        elif q > 0:
            signs[i] = 1
            m = q
        else:
            signs[i] = -1
            m = -q
        if m > _MAX_U256:
            raise OverflowError('encoded endpoint exceeds unsigned 256-bit magnitude')
        mags[i, 0] = m & _MASK64
        mags[i, 1] = (m >> 64) & _MASK64
        mags[i, 2] = (m >> 128) & _MASK64
        mags[i, 3] = (m >> 192) & _MASK64
    return signs, mags


def _unpack_signed(sign: int, limbs) -> int:
    m = 0
    # Output limbs are little-endian and currently have ten uint64 words.
    for i in range(len(limbs) - 1, -1, -1):
        m = (m << 64) | int(limbs[i])
    s = int(sign)
    if s == 0 or m == 0:
        return 0
    if s not in (-1, 1):
        raise ArithmeticError('GPU exact kernel returned invalid sign marker')
    return m if s > 0 else -m


@dataclass(slots=True)
class GPUIntervalMatrix256:
    """Device-resident outward enclosure on the 256-bit proof grid."""

    nrows: int
    ncols: int
    source_bits: int
    shift: int
    lo_sign: object
    lo_mag: object
    hi_sign: object
    hi_mag: object
    gpu_name: str | None = None


@lru_cache(maxsize=1)
def _cupy_module_and_kernel():
    try:
        import cupy as cp
    except Exception as exc:  # pragma: no cover - exercised on GPU hosts later
        raise RuntimeError('CuPy is required for the development exact-GPU proof backend') from exc
    try:
        count = int(cp.cuda.runtime.getDeviceCount())
    except Exception as exc:
        raise RuntimeError('CUDA runtime unavailable for development exact-GPU proof backend') from exc
    if count < 1:
        raise RuntimeError('no CUDA device available for development exact-GPU proof backend')
    src = resources.files('certified_intervals').joinpath('gpu/gpu_interval_gemm_256.cu').read_text()
    module = cp.RawModule(
        code=src,
        options=('--std=c++14',),
        name_expressions=('cbi_interval_gemm_256',),
    )
    return cp, module, module.get_function('cbi_interval_gemm_256')


def exact_gpu_dev_available() -> bool:
    """Cheap availability probe without compiling the CUDA source."""
    try:
        import cupy as cp
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def encode_interval_matrix_256(M: Matrix) -> GPUIntervalMatrix256:
    """Upload a real CBI matrix as an outward 256-bit-grid enclosure."""
    if not isinstance(M, Matrix):
        raise TypeError('M must be a Matrix')
    if M.is_complex:
        raise NotImplementedError('development exact-GPU GEMM currently supports real matrices only')
    if M.bits > GPU_EXACT_PROOF_GRID_BITS:
        raise ValueError('development exact-GPU GEMM currently supports precision <= 256 bits')
    cp, _, _ = _cupy_module_and_kernel()
    import numpy as np

    raw_lo = []
    raw_hi = []
    for row in M.rows:
        for x in row:
            raw_lo.append(_to_raw256(x.lo, M.bits))
            raw_hi.append(_to_raw256(x.hi, M.bits))
    shift, enc_lo, enc_hi = _choose_outward_shift(raw_lo, raw_hi)
    lo_sign, lo_mag = _pack_signed(enc_lo, np)
    hi_sign, hi_mag = _pack_signed(enc_hi, np)
    props = cp.cuda.runtime.getDeviceProperties(0)
    name = props.get('name', b'')
    if isinstance(name, bytes):
        name = name.decode(errors='replace')
    return GPUIntervalMatrix256(
        nrows=M.nrows,
        ncols=M.ncols,
        source_bits=M.bits,
        shift=shift,
        lo_sign=cp.asarray(lo_sign),
        lo_mag=cp.asarray(lo_mag.reshape(-1)),
        hi_sign=cp.asarray(hi_sign),
        hi_mag=cp.asarray(hi_mag.reshape(-1)),
        gpu_name=str(name) or None,
    )


def _decode_output_matrix(lo_sign, lo_mag, hi_sign, hi_mag, *, nrows: int, ncols: int, bits: int):
    rows = []
    for i in range(nrows):
        row = []
        for j in range(ncols):
            idx = i * ncols + j
            lo256 = _unpack_signed(int(lo_sign[idx]), lo_mag[idx])
            hi256 = _unpack_signed(int(hi_sign[idx]), hi_mag[idx])
            if lo256 > hi256:
                raise ArithmeticError('GPU exact interval GEMM returned reversed endpoint order')
            x = Interval(lo256, hi256, GPU_EXACT_PROOF_GRID_BITS)
            row.append(x if bits == GPU_EXACT_PROOF_GRID_BITS else x.rescale(bits))
        rows.append(row)
    return Matrix(rows, bits=bits)


def gpu_interval_gemm_256_encoded(
    A: GPUIntervalMatrix256,
    B: GPUIntervalMatrix256,
    *,
    output_bits: int | None = None,
    row_start: int = 0,
    row_end: int | None = None,
):
    """Development exact CUDA interval GEMM for already-uploaded matrices.

    ``row_start``/``row_end`` permit future MPI+GPU hybrid row partitioning.
    The returned Matrix contains only the requested row range.
    """
    if A.ncols != B.nrows:
        raise ValueError('matrix dimension mismatch')
    if A.source_bits != B.source_bits:
        raise ValueError('source precision mismatch')
    if A.shift + B.shift > GPU_EXACT_PROOF_GRID_BITS:
        raise OverflowError(
            'GPU exact GEMM dynamic-range scaling exceeds current proof-grid contract; use CPU/MPI verification'
        )
    if output_bits is None:
        output_bits = A.source_bits
    output_bits = int(output_bits)
    if not 1 <= output_bits <= GPU_EXACT_PROOF_GRID_BITS:
        raise ValueError('output_bits must be between 1 and 256')
    rs = int(row_start)
    re = A.nrows if row_end is None else int(row_end)
    if not 0 <= rs <= re <= A.nrows:
        raise ValueError('invalid row range')
    row_count = re - rs
    cp, _, kernel = _cupy_module_and_kernel()
    import numpy as np
    total = row_count * B.ncols
    if row_count == 0:
        raise ValueError('empty GPU row range is not a matrix product; caller should skip this rank')

    out_lo_sign = cp.empty(total, dtype=cp.int8)
    out_hi_sign = cp.empty(total, dtype=cp.int8)
    out_lo_mag = cp.empty(total * 10, dtype=cp.uint64)
    out_hi_mag = cp.empty(total * 10, dtype=cp.uint64)
    overflow = cp.empty(total, dtype=cp.uint32)
    threads = 128
    blocks = (total + threads - 1) // threads
    kernel(
        (blocks,), (threads,),
        (
            A.lo_sign, A.lo_mag, A.hi_sign, A.hi_mag,
            B.lo_sign, B.lo_mag, B.hi_sign, B.hi_mag,
            np.int32(A.nrows), np.int32(A.ncols), np.int32(B.ncols),
            np.uint32(A.shift), np.uint32(B.shift), np.int32(rs), np.int32(row_count),
            out_lo_sign, out_lo_mag, out_hi_sign, out_hi_mag, overflow,
        ),
    )
    cp.cuda.get_current_stream().synchronize()
    ov = cp.asnumpy(overflow)
    if bool(ov.any()):
        raise OverflowError('development exact-GPU interval GEMM detected 640-bit accumulation overflow')
    ls = cp.asnumpy(out_lo_sign)
    hs = cp.asnumpy(out_hi_sign)
    lm = cp.asnumpy(out_lo_mag).reshape(total, 10)
    hm = cp.asnumpy(out_hi_mag).reshape(total, 10)
    return _decode_output_matrix(
        ls, lm, hs, hm,
        nrows=row_count,
        ncols=B.ncols,
        bits=output_bits,
    )


def gpu_interval_gemm_256(A: Matrix, B: Matrix, *, row_start: int = 0, row_end: int | None = None):
    """Development exact CUDA interval GEMM on real matrices at <=256 bits."""
    if not isinstance(A, Matrix) or not isinstance(B, Matrix):
        raise TypeError('A and B must be Matrix instances')
    if A.bits != B.bits:
        raise ValueError('precision mismatch')
    EA = encode_interval_matrix_256(A)
    EB = encode_interval_matrix_256(B)
    return gpu_interval_gemm_256_encoded(
        EA, EB,
        output_bits=A.bits,
        row_start=row_start,
        row_end=row_end,
    )
