#!/usr/bin/env python3
"""Representative 0.25 series timing benchmark. Timings are not proof gates."""
from __future__ import annotations
import csv, statistics, sys, time
from fractions import Fraction
from certified_intervals import Series

def median_ms(fn,repeats=3):
    fn(); vals=[]
    for _ in range(repeats):
        t=time.perf_counter(); fn(); vals.append(time.perf_counter()-t)
    return statistics.median(vals)*1000

def main():
    w=csv.writer(sys.stdout); w.writerow(['workload','n','bits','median_ms','repeats'])
    bits=128
    for n in (128,256,512,1024):
        f=Series([1]+[Fraction((7*k)%17-8,101) for k in range(1,n)],length=n,bits=bits)
        e=Series([0]+[Fraction((3*k)%11-5,211) for k in range(1,n)],length=n,bits=bits)
        s=Series([1]+[Fraction((3*k)%11-5,1000) for k in range(1,n)],length=n,bits=bits)
        for name,fn in (('inverse',f.inverse),('exp',e.exp),('sqrt',s.sqrt),('rsqrt',s.rsqrt),('log',s.log),('division',lambda f=f,s=s:f/s)):
            w.writerow([name,n,bits,f'{median_ms(fn):.6f}',3])
if __name__=='__main__': main()
