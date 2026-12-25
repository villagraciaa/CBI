# Performance State for 0.99.0

0.99.0 makes no numerical performance change relative to frozen 0.29.0.

All arithmetic kernels and numerical dispatch rules are inherited unchanged. Therefore 0.29.0 remains the performance baseline for numerical benchmarking. Stage 12 measures packaging and contract behavior only and does not claim new speed or memory improvements.

The production-hardening requirement is stricter than a benchmark: no hardening change may alter certified numerical output, numerical routing, or numerical peak-memory behavior.
