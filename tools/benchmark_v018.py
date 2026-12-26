#!/usr/bin/env python3
"""Deterministic local performance probes for the 0.18 asymptotic kernels."""
from fractions import Fraction
import json, random, statistics, time
from certified_intervals import Polynomial, Series, Matrix
from certified_intervals.fast_convolution import (
    convolution_schoolbook, convolution_toom3, convolution_kronecker, convolution_ntt,
)

def med(fn,reps=3):
    ts=[]
    for _ in range(reps):
        t=time.perf_counter(); fn(); ts.append(time.perf_counter()-t)
    return statistics.median(ts)*1000.0

def main():
    bits=128; out={}
    for n in (256,512,1024):
        a=[Fraction((i*37)%101-50,97) for i in range(n)]
        b=[Fraction((i*53)%103-51,89) for i in range(n)]
        p=Polynomial(a,bits=bits); q=Polynomial(b,bits=bits)
        s=Series(a,length=n,bits=bits); t=Series(b,length=n,bits=bits)
        out[f'poly_nondyadic_{n}_ms']=med(lambda:p*q,3 if n<=512 else 1)
        out[f'series_nondyadic_{n}_ms']=med(lambda:s*t,3 if n<=512 else 1)
    for n in (256,512,1024,2048):
        a=[Fraction(((i*37)%101)-50,128) for i in range(n)]
        b=[Fraction(((i*53)%103)-51,256) for i in range(n)]
        p=Polynomial(a,bits=bits); q=Polynomial(b,bits=bits)
        out[f'poly_dyadic_{n}_ms']=med(lambda:p*q,3 if n<=512 else 1)
    for n in (64,128):
        A=Matrix([[Fraction(((i*17+j*13)%23)-11,128) for j in range(n)] for i in range(n)],bits=bits)
        B=Matrix([[Fraction(((i*7+j*29)%31)-15,256) for j in range(n)] for i in range(n)],bits=bits)
        out[f'matrix_dyadic_{n}_ms']=med(lambda:A@B,3 if n==64 else 1)
    rnd=random.Random(18018); n=1024
    a=[rnd.getrandbits(128)-(1<<127) for _ in range(n)]
    b=[rnd.getrandbits(128)-(1<<127) for _ in range(n)]
    out['raw_1024_schoolbook_ms']=med(lambda:convolution_schoolbook(a,b),1)
    out['raw_1024_toom3_ms']=med(lambda:convolution_toom3(a,b),1)
    out['raw_1024_kronecker_ms']=med(lambda:convolution_kronecker(a,b),1)
    # Exact FFT-family path where it has a measured pure-Python crossover.
    n=16384
    a=[rnd.getrandbits(32)-(1<<31) for _ in range(n)]
    b=[rnd.getrandbits(32)-(1<<31) for _ in range(n)]
    out['raw_16384_ntt_ms']=med(lambda:convolution_ntt(a,b),1)
    out['raw_16384_kronecker_ms']=med(lambda:convolution_kronecker(a,b),1)
    print(json.dumps(out,indent=2,sort_keys=True))

if __name__=='__main__': main()
