# Certified Binary Intervals (CBI)

**Certified Arithmetic and High-Performance Validated Scientific Computing**

**Version 1.1.0 | Python 3.10+ | Academic and Noncommercial Research License**

CBI is a Python library for exact arithmetic, rigorous interval and ball arithmetic, and validated scientific computing, with optional native, GPU and distributed acceleration.

## Features

- Fixed-point and dyadic arithmetic, real intervals and complex balls.
- Polynomial arithmetic and certified root isolation.
- Validated linear and nonlinear solvers and spectral enclosures.
- Automatic differentiation, numerical integration and interval Newton methods.
- Power series, exact convolution, FFT and special functions.
- Optional C++, CUDA and MPI backends.

## Installation

```bash
python -m pip install git+https://github.com/villagraciaa/CBI.git
```

The CPU core has no mandatory third-party runtime dependencies. Optional backends require compatible NumPy/SciPy, MPI and mpi4py, or CUDA and CuPy, as applicable. Native compilation requires an appropriate compiler.

## Usage

```python
from certified_intervals import Interval, Ball, DyadicInterval, ComplexBall
from certified_intervals import pi_interval, e_interval
```

## Testing

From the repository root:

```bash
python -m pip install pytest numpy scipy
python -m pytest tests -q -rs
```

## Numerical guarantees and limitations

Numerical guarantees are subject to each algorithm's documented assumptions and certification contract. Experimental APIs marked `_dev` are opt-in. 

CBI has successfully completed GPU and MPI+GPU regression testing, with 132/132 and 153/153 passing tests, respectively. These historical results were obtained on a single NVIDIA Tesla T4 with host-staged MPI. Hardware configurations and numerical certification scope are documented in the certification report.

See [certification documentation](CERTIFICATION_REPORT.md) and the [numerical freeze report](NUMERICAL_FREEZE_REPORT.md) for qualification scope and limitations.

## Citation and license

See [CITATION.cff](CITATION.cff) for citation information.

CBI is distributed under the [Academic and Noncommercial Research License 1.0](LICENSE). Academic research, education and other noncommercial use are permitted under its terms. Commercial use requires a separate written license. Copies previously distributed under MIT retain their original permissions. The DOI for the revised release is pending.

Copyright (c) 2026 Al Rey Villagracia.
