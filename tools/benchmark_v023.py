from __future__ import annotations
import csv, gc, random, statistics, sys, time
import certified_intervals.fast_matrix as fm


def make(shape,bits,seed):
    nr,k,nc=shape; r=random.Random(seed); S=1<<(bits-4)
    def one(rows,cols):
        lo=[]; hi=[]
        for _ in range(rows):
            lr=[]; hr=[]
            for _ in range(cols):
                mag=S+r.getrandbits(max(8,bits-6)); width=r.randrange(0,5)
                if r.getrandbits(1): l,h=mag,mag+width
                else: l,h=-(mag+width),-mag
                lr.append(l); hr.append(h)
            lo.append(lr); hi.append(hr)
        return lo,hi
    alo,ahi=one(nr,k); blo,bhi=one(k,nc)
    return alo,ahi,blo,bhi


def median_ms(fn,reps=2):
    vals=[]; out=None
    for _ in range(reps):
        gc.collect(); t=time.perf_counter(); out=fn(); vals.append((time.perf_counter()-t)*1000)
    return statistics.median(vals),out


def tiled_baseline(raw):
    gate=fm._whole_signknown_gemm_profitable
    try:
        fm._whole_signknown_gemm_profitable=lambda *args: False
        return fm.interval_matmul_block_hull_raw(*raw,block=32)
    finally:
        fm._whole_signknown_gemm_profitable=gate

cases=[
    ('accepted',256,(96,96,96)),('accepted',256,(128,128,128)),
    ('accepted',320,(64,64,64)),('accepted',320,(96,96,96)),('accepted',320,(128,128,128)),
    ('accepted',384,(96,96,96)),('accepted',384,(128,128,128)),
    ('rejected',320,(32,32,32)),('rejected',384,(64,64,64)),('rejected',320,(64,96,64)),
]
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['class','bits','nr','k','nc','tiled_ms','auto_ms','speedup','equal','auto_gate'])
for i,(cls,bits,shape) in enumerate(cases):
    raw=make(shape,bits,700000+i)
    tm,T=median_ms(lambda:tiled_baseline(raw))
    am,A=median_ms(lambda:fm.interval_matmul_block_hull_raw(*raw,block=32))
    w.writerow([cls,bits,*shape,f'{tm:.4f}',f'{am:.4f}',f'{tm/am:.4f}',T==A,fm._whole_signknown_gemm_profitable(*raw)])
