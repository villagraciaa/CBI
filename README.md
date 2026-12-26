# Certified Binary Intervals 1.1.0

Python package for exact and interval numerical computing. This distribution is a release-preparation build derived from the frozen DEV152 R11 source. The release version and API manifest are updated, and historical release checks distinguish current version metadata from the immutable 1.0.0 contract. No numerical kernel, CUDA kernel, MPI algorithm or precision/tolerance setting is changed. The source retains opt-in `_dev` APIs and their existing certification semantics; a successful test is not a proof of correctness for arbitrary inputs.

## Install

```sh
python -m pip install certified_binary_intervals-1.1.0-py3-none-any.whl
```

CPU core is dependency-free. Optional numerical and distributed backends require their own dependencies (e.g. NumPy/SciPy, mpi4py and a compatible MPI runtime, CuPy and a compatible CUDA driver/toolkit). The wheel contains runtime-compiled CUDA/C++ sources; it does not bundle CUDA, a GPU driver, MPI or a C++ compiler. Select dependency versions compatible with your platform.

## Provenance and certification scope

DEV152 R11: 132/132 GPU and 153/153 MPI+GPU test receipts on a single Tesla T4 with host-staged single-host MPI. Those receipts identify DEV152, not a fresh hardware campaign for this renamed distribution. The 1.0.0 runtime certification records are historical and do not establish the full 1.1.0 Python/platform matrix. Multi-GPU, multi-node GPU and GPUDirect are not certified. See the accompanying release audit for current CPU/MPI results and outstanding publication gates. MIT license metadata is inherited; copyright/license notice must be confirmed before public redistribution. No PyPI upload is implied.


## License and citation
MIT License. Copyright (c) 2026 Al Rey Villagracia. See LICENSE and CITATION.cff. DOI pending Zenodo publication.
