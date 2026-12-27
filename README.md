# Certified Binary Intervals (CBI)

**Version 1.0.0 | Python 3.10+ | Scientific computing and rigorous numerics**

CBI is a Python library for exact integer arithmetic, arbitrary-precision binary interval and ball arithmetic, and validated numerical computing. Its fixed-point representation supports outward-rounded enclosures, while optional accelerated kernels provide additional computational paths.

Previous archived release: [Zenodo DOI 10.5281/zenodo.25673492](https://doi.org/10.5281/zenodo.25673492). This DOI is not assigned to the new core release.

## Capabilities

- Real intervals, dyadic arithmetic, real balls and complex rectangular enclosures.
- Polynomial and power-series arithmetic, exact convolution, FFT/NTT methods and matrix operations.
- Elementary and special functions, numerical integration, automatic differentiation and interval Newton methods.
- Polynomial root isolation, root clusters, eigenvalue enclosures and verified linear and nonlinear solvers.
- Optional NumPy/Numba acceleration, native kernels, CUDA and MPI computational backends, including experimental sparse and distributed algorithms.

## Installation

Install from PyPI when published:

```bash
python -m pip install certified-binary-intervals==1.0.0
```

Install from source:

```bash
git clone https://github.com/villagraciaa/CBI.git
cd CBI
python -m pip install .
```

For optional NumPy/Numba acceleration:

```bash
python -m pip install ".[acceleration]"
```

The CPU core has no mandatory third-party runtime dependencies. Individual optional algorithms may require SciPy, mpi4py, CuPy, compatible MPI/CUDA runtimes or native build tools. Installing the base package does not configure those environments.

## Quick start

```python
from certified_intervals import Interval, pi_interval

x = Interval.point(2, 128)
print(x.sqrt())
print(pi_interval(128))
```

Precision is specified in binary bits for these APIs. Use exact integers or rational inputs when exact input representation matters.

## Numerical guarantees and release scope

Mathematical enclosures and proof-producing algorithms are distinct from software qualification. Floating-point candidate generation alone does not establish a rigorous enclosure. Consult each API's assumptions, supported domains and result status. APIs marked DEV remain experimental; full installed-wheel and MPI/GPU/hybrid qualification is not asserted for this release.

This core-only release excludes domain-specific physics, graph/SAT, AI and other application modules. It also excludes the separate qualification campaign, test fixtures, benchmark infrastructure and private receipts. Mathematical verification routines needed by numerical algorithms remain part of the computational library.

## Citation

If you use CBI in research, please cite the software version and record the exact Git commit used.

Villagracia, A. R. (2026). *Certified Binary Intervals (CBI)* (Version 1.0.0) [Computer software]. GitHub. https://github.com/villagraciaa/CBI

The earlier archived release has DOI 10.5281/zenodo.25673492. Cite the actual version used.

```bibtex
@software{villagracia2026cbi,
  author  = {Villagracia, Al Rey},
  title   = {Certified Binary Intervals (CBI)},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/villagraciaa/CBI}
}
```

Machine-readable citation: [CITATION.cff](CITATION.cff). Author: [Al Rey Villagracia](https://orcid.org/0000-0002-9598-0069).

## License

Copyright (c) 2026 Al Rey Villagracia.

Distributed under the [Academic and Noncommercial Research License 1.0](LICENSE). Noncommercial research and educational use are permitted subject to its terms. Commercial use requires separate written permission. Previously granted rights and third-party licenses remain applicable.

For questions, bug reports or licensing inquiries, use the repository's [issue tracker](https://github.com/villagraciaa/CBI/issues).
