# Certified Binary Intervals (CBI)

**Version 1.1.0 | Python 3.10+ | MIT License**

CBI is a Python library for exact arithmetic, rigorous interval and ball arithmetic, and validated scientific computing. It combines a dependency-free CPU core with optional native, GPU and distributed numerical backends.

## Capabilities

- Fixed-point and dyadic intervals, real and complex balls, and outward-rounded enclosures.
- Polynomial arithmetic, real and complex root isolation, and validated root finding.
- Matrix arithmetic, linear and nonlinear solvers, and spectral enclosures.
- Power series, automatic differentiation, validated integration and interval Newton methods.
- Exact convolution, number-theoretic transforms, FFT and special functions.
- Optional C++/CUDA acceleration and MPI-based distributed computation.

Experimental APIs marked `_dev` are opt-in and retain their individual certification limitations.

## Installation

Install from the source repository:

```sh
python -m pip install git+https://github.com/villagraciaa/CBI.git
```

Alternatively, build a wheel locally:

```sh
git clone https://github.com/villagraciaa/CBI.git
cd CBI
python -m pip install build
python -m build --wheel
python -m pip install dist/certified_binary_intervals-1.1.0-py3-none-any.whl
```

The CPU core has no mandatory third-party runtime dependencies. Optional backends require compatible NumPy/SciPy, mpi4py and MPI, or CuPy and CUDA as applicable. Runtime-compiled C++ and CUDA sources are included; compilers, drivers and MPI runtimes are not bundled.

## Quick start

```python
from certified_intervals import Interval, Ball, DyadicInterval, ComplexBall
from certified_intervals import pi_interval, e_interval
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `certified_intervals/` | Library implementation and numerical contracts |
| `certified_intervals/native/` | Native C++ sources |
| `certified_intervals/gpu/` | CUDA sources |
| `tests/` | Public regression tests |
| `tools/` | Build, API and runtime verification utilities |
| `.github/workflows/` | CPU regression and publication workflows |
| `pyproject.toml` | Package metadata and build configuration |

Historical development tests and benchmark artifacts were removed from the public source tree. The preceding snapshot remains available in [Git history](https://github.com/villagraciaa/CBI/commit/c3a38b831e657d8a99b5d1c4f87663be90d9b625).

## Testing

```sh
python -m pip install pytest numpy scipy
python -m pytest tests -q -rs
```

## Numerical certification and limitations

Version 1.1.0 is derived from frozen DEV152 R11. Historical hardware receipts report 132/132 GPU and 153/153 MPI+GPU tests on a single Tesla T4 with host-staged single-host MPI. These are DEV152 results, not a fresh certification of the cleaned 1.1.0 repository.

Multi-GPU, multi-node GPU and GPUDirect are not certified. Historical 1.0.0 runtime records do not establish the full 1.1.0 Python/platform matrix. Passing regression tests does not prove correctness for arbitrary inputs. Post-cleanup regression qualification and publication remain pending.

See [certification contract](CERTIFICATION.md), [certification report](CERTIFICATION_REPORT.md), [numerical freeze report](NUMERICAL_FREEZE_REPORT.md), [runtime matrix](PYTHON_RUNTIME_MATRIX.md) and [performance notes](PERFORMANCE.md) for historical scope and limitations.

## Citation and license

Please cite CBI using [CITATION.cff](CITATION.cff).

MIT License. Copyright (c) 2026 Al Rey Villagracia. See [LICENSE](LICENSE). DOI and PyPI publication are not asserted here.
