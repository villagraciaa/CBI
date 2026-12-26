from __future__ import annotations
import csv, statistics, time, gc, sys
from fractions import Fraction
from certified_intervals import Series

def med(fn,reps=3):
    fn(); vals=[]
    for _ in range(reps):
        gc.collect(); t=time.perf_counter(); fn(); vals.append((time.perf_counter()-t)*1000)
    return statistics.median(vals)

def wsum(s): return sum(x.hi-x.lo for x in s.coeffs)
def old_div(B,A): return B*A.inverse()
def old_log(A): return (A.derivative()*A.inverse()).integral(A.coeffs[0].log())

w=csv.writer(sys.stdout)
w.writerow(['workload','n','old_ms','v022_ms','speedup','old_width','v022_width','width_ratio'])
for n in (256,512,1024):
    bits=128
    B=Series([1]+[Fraction((7*k)%17-8,101) for k in range(1,n)],length=n,bits=bits)
    A=Series([1]+[Fraction((3*k)%11-5,1000) for k in range(1,n)],length=n,bits=bits)
    for name,old,new in [('division',lambda B=B,A=A:old_div(B,A),lambda B=B,A=A:B/A),('log',lambda A=A:old_log(A),lambda A=A:A.log())]:
        O=old(); N=new(); om=med(old); nm=med(new); ow=wsum(O); nw=wsum(N)
        w.writerow([name,n,f'{om:.6f}',f'{nm:.6f}',f'{om/nm:.4f}',ow,nw,f'{nw/ow:.6f}' if ow else ''])
