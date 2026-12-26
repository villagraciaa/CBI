# Certification Report: Certified Binary Intervals 1.0.0rc1

## Release classification

1.0.0rc1 is a release-engineering candidate. Numerical mathematics is frozen from 0.29.0. Production-hardening contracts are inherited from 0.99.0.

## Executed runtime

CPython 3.13.5.

## Results

- regression tests: 238/238 PASS;
- standard certification: 490,151 PASS;
- parity30: 385 standard / 697 full PASS;
- parity31: 56 standard / 92 full PASS;
- full exact: 1,840,735 PASS;
- full dyadic: 304,117 PASS;
- complete full-strength certification: 2,534,547 PASS;
- numerical freeze: 36/36 numerical modules PASS;
- deterministic wheel reconstruction: PASS, two independent builds byte-identical;
- PEP 517 wheel build: PASS;
- clean offline wheel install: PASS;
- installed API/profile/RC resources: PASS;
- installed parity30/parity31: PASS;
- installed standard certification: PASS.

## Deterministic wheel

`certified_binary_intervals-1.0.0rc1-py3-none-any.whl`

- size: 209,435 bytes;
- SHA-256: `aa8e4ee19fad629e060a43889975b9b0f75637d67062742bada91409563af829`.

A separate PEP 517 wheel also built successfully. It is not the canonical deterministic release artifact.

## Runtime compatibility boundary

The package retains intended metadata `Requires-Python >=3.10`. Runtime execution in this environment is verified only on CPython 3.13.5. Attempts to provision CPython 3.10, 3.11, 3.12, and 3.14 failed because outbound DNS is unavailable. Final 1.0.0 is blocked until these intended runtimes are actually executed or final metadata is narrowed.
