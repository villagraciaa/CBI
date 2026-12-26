#!/usr/bin/env python3
"""Local performance benchmark for Certified Binary Intervals 0.16.0.

No benchmark is a correctness gate. All values are workload-specific wall-clock
measurements on the local CPython process.
"""
from __future__ import annotations

from fractions import Fraction
from statistics import median
from time import perf_counter

from certified_intervals import Interval, Matrix, Polynomial
from certified_intervals.adaptive_spectral import certify_simple_spectrum_adaptive
from certified_intervals.production_roots import find_roots_wdk_certified


def bench(fn, repeats: int = 7, number: int = 1) -> float:
    samples = []
    for _ in range(repeats):
        t0 = perf_counter()
        for _ in range(number):
            fn()
        samples.append((perf_counter() - t0) / number)
    return median(samples)


def transcendental(bits: int):
    x = Interval.point(Fraction(1, 3), bits)
    y = Interval.point(Fraction(7, 5), bits)
    n = 30 if bits <= 256 else 5
    r = 5
    return {
        "bits": bits,
        "mul_s": bench(lambda: x * y, repeats=r, number=max(100, n * 20)),
        "sqrt_s": bench(lambda: y.sqrt(), repeats=r, number=max(50, n * 10)),
        "exp_s": bench(lambda: x.exp(), repeats=r, number=n),
        "log_s": bench(lambda: y.log(), repeats=r, number=n),
        "sin_s": bench(lambda: x.sin(), repeats=r, number=n),
    }


def spectral_2x2():
    A = Matrix([[1, 10], [0, 2]], bits=80, complex_=True)
    return bench(
        lambda: certify_simple_spectrum_adaptive(
            A, initial_guard_bits=16, max_guard_bits=128, maxiter=200
        ),
        repeats=7,
        number=3,
    )


def spectral_3x3():
    F = Fraction
    A = Matrix(
        [
            [F(1), F(-1, 2), F(1, 2)],
            [F(3), F(-9, 2), F(5, 2)],
            [F(15), F(-49, 2), F(21, 2)],
        ],
        bits=80,
        complex_=True,
    )
    return bench(
        lambda: certify_simple_spectrum_adaptive(
            A, initial_guard_bits=16, max_guard_bits=160, maxiter=300
        ),
        repeats=5,
        number=2,
    )


def root_degree(n: int):
    p = Polynomial([-1] + [0] * (n - 1) + [1], bits=96, complex_=True)
    repeats = 5 if n <= 16 else 3
    return bench(lambda: find_roots_wdk_certified(p, maxiter=1000), repeats=repeats)


def matrix_8x8():
    F = Fraction
    A = Matrix(
        [[F((i + 1) * (j + 3), 17) for j in range(8)] for i in range(8)],
        bits=128,
        complex_=True,
    )
    B = Matrix(
        [[F((i + 5) - 2 * j, 19) for j in range(8)] for i in range(8)],
        bits=128,
        complex_=True,
    )
    return bench(lambda: A @ B, repeats=7, number=5)


def main():
    print("TRANSCENDENTALS")
    for bits in (53, 128, 256, 1024):
        r = transcendental(bits)
        print(
            f"bits={bits} mul_us={r['mul_s']*1e6:.3f} "
            f"sqrt_us={r['sqrt_s']*1e6:.3f} exp_us={r['exp_s']*1e6:.3f} "
            f"log_us={r['log_s']*1e6:.3f} sin_us={r['sin_s']*1e6:.3f}"
        )
    print(f"spectral_2x2_ms={spectral_2x2()*1e3:.3f}")
    print(f"spectral_3x3_ms={spectral_3x3()*1e3:.3f}")
    for n in (16, 32, 48):
        print(f"roots_degree_{n}_ms={root_degree(n)*1e3:.3f}")
    print(f"matrix_8x8_ms={matrix_8x8()*1e3:.3f}")


if __name__ == "__main__":
    main()
