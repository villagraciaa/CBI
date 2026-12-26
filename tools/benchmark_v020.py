#!/usr/bin/env python3
"""Representative 0.20 middle-product / interval-block / tuning benchmarks."""
from __future__ import annotations
import statistics, time
from fractions import Fraction

from certified_intervals import Series, Matrix, Interval, calibrate_performance, clear_active_profile


def median_ms(fn, repeats=3):
    fn(); vals=[]
    for _ in range(repeats):
        t=time.perf_counter(); fn(); vals.append(time.perf_counter()-t)
    return statistics.median(vals)*1000


def main():
    bits=128
    for n in (128,256,512):
        f=Series([1]+[Fraction((7*k)%17-8,101) for k in range(1,n)],length=n,bits=bits)
        e=Series([0]+[Fraction((3*k)%11-5,211) for k in range(1,n)],length=n,bits=bits)
        print(f'inverse {n}: {median_ms(f.inverse):.3f} ms')
        print(f'exp     {n}: {median_ms(e.exp):.3f} ms')
    n=512
    s=Series([1]+[Fraction((3*k)%11-5,1000) for k in range(1,n)],length=n,bits=bits)
    print(f'sqrt    {n}: {median_ms(s.sqrt):.3f} ms')
    print(f'rsqrt   {n}: {median_ms(s.rsqrt):.3f} ms')
    print(f'log     {n}: {median_ms(s.log):.3f} ms')

    for n in (32,64):
        w=Fraction(1,20)
        A=Matrix([[Interval.bounds(Fraction((i+j)%7+1,3)-w,
                                    Fraction((i+j)%7+1,3)+w,bits)
                   for j in range(n)] for i in range(n)],bits=bits)
        print(f'positive interval GEMM {n}: {median_ms(lambda:A@A,2):.3f} ms')

    clear_active_profile(); t=time.perf_counter()
    p=calibrate_performance(quick=True,repeats=1,activate=False)
    print(f'quick calibration: {(time.perf_counter()-t)*1000:.3f} ms')
    print('series thresholds:',p.series_thresholds)
    print('matrix overrides:',p.matrix_overrides)

if __name__=='__main__':
    main()
