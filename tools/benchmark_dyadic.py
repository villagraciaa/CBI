#!/usr/bin/env python3
"""Small deterministic benchmark for fixed-grid versus normalized dyadic arithmetic.

This is a performance measurement, not a correctness test.  It intentionally
uses values near 2**E because the fixed-grid representation stores magnitude in
its endpoint integer while the normalized backend stores it in the exponent.
"""
from __future__ import annotations

import argparse
from statistics import median
from time import perf_counter

from certified_intervals import Interval
from certified_intervals.dyadic import Dyadic, DyadicInterval


def best_time(fn, repeat=5):
    times=[]
    for _ in range(repeat):
        t0=perf_counter(); fn(); times.append(perf_counter()-t0)
    return median(times)


def bench(bits=256, exponent=100_000, iterations=200):
    # Same exact positive dyadic value in both representations.
    mantissa=(1 << (bits-1)) + 0x12345
    dexp=exponent-(bits-1)
    d=DyadicInterval(Dyadic(mantissa,dexp), Dyadic(mantissa,dexp), bits)

    # Interval endpoint integer = value * 2**bits.
    shift=dexp+bits
    if shift < 0:
        raise ValueError('benchmark exponent must make the fixed reference integral')
    endpoint=mantissa << shift
    f=Interval(endpoint, endpoint, bits)

    def dyadic_mul():
        z=d
        for _ in range(iterations):
            _=z*z

    def fixed_mul():
        z=f
        for _ in range(iterations):
            _=z*z

    td=best_time(dyadic_mul)
    tf=best_time(fixed_mul)
    return {
        'bits': bits,
        'exponent': exponent,
        'iterations': iterations,
        'dyadic_seconds': td,
        'fixed_seconds': tf,
        'speedup_fixed_over_dyadic': tf/td if td else float('inf'),
        'dyadic_endpoint_bits': d.lo.bit_length,
        'fixed_endpoint_bits': f.lo.bit_length(),
    }


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--bits', type=int, default=256)
    ap.add_argument('--exponent', type=int, default=100_000)
    ap.add_argument('--iterations', type=int, default=200)
    ns=ap.parse_args()
    for k,v in bench(ns.bits, ns.exponent, ns.iterations).items():
        print(f'{k}={v}')

if __name__=='__main__':
    main()
