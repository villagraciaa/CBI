"""Local diagnostic only: same exact discrete model and width tolerance."""
from fractions import Fraction as F
from time import perf_counter
from statistics import median
import json,platform
from certified_intervals import implicit_radiative_heat_dev,accelerated_implicit_radiative_heat_dev

def main():
    n=12;T=[2+i%5 for i in range(n)];C=[1+i%3 for i in range(n)];e=[(i,i+1,F(1,2),F(1,100)) for i in range(n-1)];h=F(1,4);opts=dict(edge_count=len(e),tolerance=F(1,10**7),max_rational_bits=4096)
    results={};solutions=[]
    for name,fn in [('bracket',implicit_radiative_heat_dev),('newton',accelerated_implicit_radiative_heat_dev)]:
        fn(T,C,e,h,**opts);times=[]
        for _ in range(3):
            a=perf_counter();z=fn(T,C,e,h,**opts);times.append(perf_counter()-a)
        solutions.append(z);results[name]={'seconds':times,'median_seconds':median(times),'sweeps_or_newton_steps':z.sweeps,'maximum_width':str(z.maximum_width)}
    assert all(a<=d and b>=c for a,b,c,d in zip(solutions[0].lower,solutions[0].upper,solutions[1].lower,solutions[1].upper))
    print(json.dumps({'python':platform.python_version(),'n':n,'temperature':T,'capacity':C,'edges':[(i,j,str(g),str(s)) for i,j,g,s in e],'step':str(h),'tolerance':str(opts['tolerance']),'repetitions':3,'results':results,'ratio':results['bracket']['median_seconds']/results['newton']['median_seconds']},indent=2))
if __name__=='__main__':main()
