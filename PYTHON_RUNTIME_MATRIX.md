# Python Runtime Matrix for 1.0.0rc1

## Executed in this environment

- CPython 3.13.5: full regression, standard certification, full historical certification, deterministic wheel install, parity30, and parity31 PASS.

## Intended release-line runtimes not executed here

- CPython 3.10
- CPython 3.11
- CPython 3.12
- CPython 3.14

The package metadata retains `Requires-Python: >=3.10` as the intended 1.0 support floor. Final 1.0.0 is blocked until these intended runtimes are actually executed, or the final metadata is narrowed to the executed runtime set.

## Provisioning evidence

`uv python install 3.10 3.11 3.12 3.14` was attempted on 2026-11-14. All downloads failed because the execution host could not resolve outbound network addresses. This is an environment limitation and is not evidence of package incompatibility.

## Required matrix per interpreter before 1.0.0 final

1. create an isolated virtual environment;
2. install the exact RC/final wheel without dependency downloads;
3. verify package version and public API contract;
4. run parity30 and parity31;
5. run the complete standard certification;
6. run the complete regression suite from the source archive;
7. run the full historical certification phases;
8. record Python implementation/version, wheel SHA-256, phase counts, and exit status.
