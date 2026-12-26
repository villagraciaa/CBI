#!/usr/bin/env python3
"""Local dense-workload benchmark for Certified Binary Intervals 0.17.0.

Wall-clock results are workload-specific and are not correctness gates.
"""
from fractions import Fraction
from statistics import median
from time import perf_counter
from certified_intervals import Matrix, Polynomial, Series
from certified_intervals.fft import fft
from certified_intervals.adaptive_spectral import certify_simple_spectrum_adaptive
from certified_intervals.production_roots import find_roots_wdk_certified

def bench(fn,repeats=5,number=1):
    s=[]
    for _ in range(repeats):
        t=perf_counter()
        for _ in range(number): fn()
        s.append((perf_counter()-t)/number)
    return median(s)

def mat(N,complex_values=False):
    if complex_values:
        A=Matrix([[complex((i+1)*(j+3)/17,(i-j)/23) for j in range(N)] for i in range(N)],bits=128,complex_=True)
        B=Matrix([[complex(((i+5)-2*j)/19,(i+2*j)/29) for j in range(N)] for i in range(N)],bits=128,complex_=True)
    else:
        A=Matrix([[Fraction((i+1)*(j+3),17) for j in range(N)] for i in range(N)],bits=128,complex_=True)
        B=Matrix([[Fraction((i+5)-2*j,19) for j in range(N)] for i in range(N)],bits=128,complex_=True)
    return bench(lambda:A@B,3,2 if N<=16 else 1)
def poly(N,complex_values=False):
    if complex_values:
        p=Polynomial([complex(((i%7)-3)/17,(i%3)/31) for i in range(N+1)],bits=128,complex_=True)
        q=Polynomial([complex(((i%5)-2)/19,(i%4)/37) for i in range(N+1)],bits=128,complex_=True)
    else:
        p=Polynomial([Fraction((i%7)-3,17) for i in range(N+1)],bits=128,complex_=True)
        q=Polynomial([Fraction((i%5)-2,19) for i in range(N+1)],bits=128,complex_=True)
    return bench(lambda:p*q,3,2 if N<=64 else 1)
def series128():
    p=Series([Fraction((i%7)-3,17) for i in range(128)],length=128,bits=128,complex_=True)
    q=Series([Fraction((i%5)-2,19) for i in range(128)],length=128,bits=128,complex_=True)
    return bench(lambda:p*q,3,1)
def fft256():
    vals=[complex((i%11)/13,(i%7)/17) for i in range(256)]
    # first call and warm calls
    t=perf_counter(); fft(vals,bits=96); cold=perf_counter()-t
    warm=bench(lambda:fft(vals,bits=96),3,1)
    return cold,warm
def spectral():
    A=Matrix([[1,10],[0,2]],bits=80,complex_=True)
    return bench(lambda:certify_simple_spectrum_adaptive(A,initial_guard_bits=16,max_guard_bits=128,maxiter=200),5,2)
def roots48():
    p=Polynomial([-1]+[0]*47+[1],bits=96,complex_=True)
    return bench(lambda:find_roots_wdk_certified(p,maxiter=1000),3,1)
print('mat16_real_ms',mat(16)*1e3)
print('mat32_real_ms',mat(32)*1e3)
print('mat16_complex_ms',mat(16,True)*1e3)
print('poly128_real_ms',poly(128)*1e3)
print('poly256_real_ms',poly(256)*1e3)
print('poly128_complex_ms',poly(128,True)*1e3)
print('series128_ms',series128()*1e3)
c,w=fft256(); print('fft256_cold_ms',c*1e3); print('fft256_warm_ms',w*1e3)
print('spectral2_ms',spectral()*1e3)
print('roots48_ms',roots48()*1e3)
