#!/usr/bin/env python3
"""Representative 0.19 Newton-series and recursive-linalg benchmarks."""
from __future__ import annotations
from fractions import Fraction
from time import perf_counter
from statistics import median

from certified_intervals import Series, Matrix
from certified_intervals.fast_matrix import matmul_classical_int, matmul_waksman_int, matmul_int


def ms(fn, reps=3):
    vals=[]
    for _ in range(reps):
        t=perf_counter(); fn(); vals.append((perf_counter()-t)*1000)
    return median(vals)


def main():
    print('series')
    for n in (64,128,256,512):
        f=Series([1]+[Fraction((7*k)%17-8,101) for k in range(1,n)],length=n,bits=128)
        print(f'inverse n={n}: {ms(lambda:f.inverse(),2):.3f} ms')
        g=Series([0]+[Fraction((5*k)%19-9,113) for k in range(1,n)],length=n,bits=128)
        print(f'exp     n={n}: {ms(lambda:g.exp(),2):.3f} ms')
    print('linear solves')
    for n in (12,24,32,48,64):
        A=[[n+5 if i==j else Fraction(((i*3+j*5)%7)-3,20) for j in range(n)] for i in range(n)]
        M=Matrix(A,bits=128); b=[Fraction(i+1,11) for i in range(n)]
        print(f'solve_auto   n={n}: {ms(lambda:M.solve_auto(b),2):.3f} ms')
        print(f'inverse_auto n={n}: {ms(lambda:M.inverse_auto(),2):.3f} ms')
    print('high-bit matrix kernels')
    n=20; base=1<<1022
    A=[[base+((i*17+j*7)%101)-50 for j in range(n)] for i in range(n)]
    B=[[base+((i*11+j*13)%97)-48 for j in range(n)] for i in range(n)]
    c=ms(lambda:matmul_classical_int(A,B),2); w=ms(lambda:matmul_waksman_int(A,B),2)
    print(f'20x20 1024-bit classical: {c:.3f} ms')
    print(f'20x20 1024-bit Waksman:   {w:.3f} ms ({c/w:.2f}x)')
    n=128; base=1<<510
    A=[[base+((i*17+j*7)%101)-50 for j in range(n)] for i in range(n)]
    B=[[base+((i*11+j*13)%97)-48 for j in range(n)] for i in range(n)]
    c=ms(lambda:matmul_classical_int(A,B),1); a=ms(lambda:matmul_int(A,B),1)
    print(f'128x128 512-bit classical: {c:.3f} ms')
    print(f'128x128 512-bit auto:      {a:.3f} ms ({c/a:.2f}x)')


if __name__=='__main__':
    main()
