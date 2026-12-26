"""Current-host 0.24 calibration benchmark. Timings are not correctness gates."""
import random,time
from statistics import median
from certified_intervals.tuning import calibrate_performance,set_active_profile,clear_active_profile
from certified_intervals.fast_matrix import interval_matmul_block_hull_raw,_whole_signknown_gemm_profitable

def raw(shape,bits,seed):
    nr,inner,nc=shape; rr=random.Random(seed); base=1<<(bits-1)
    def box(r,c):
        lo=[]; hi=[]
        for _ in range(r):
            lr=[]; hr=[]
            for _ in range(c):
                mag=base+rr.randrange(1<<18); w=rr.randrange(4)
                if rr.getrandbits(1): l,h=mag,mag+w
                else: l,h=-(mag+w),-mag
                lr.append(l); hr.append(h)
            lo.append(lr); hi.append(hr)
        return lo,hi
    alo,ahi=box(nr,inner); blo,bhi=box(inner,nc); return alo,ahi,blo,bhi

def paired(x,p,reps=7):
    off=[]; on=[]
    for k in range(reps):
        if k&1:
            set_active_profile(p); t=time.perf_counter(); b=interval_matmul_block_hull_raw(*x); on.append(time.perf_counter()-t)
            clear_active_profile(); t=time.perf_counter(); a=interval_matmul_block_hull_raw(*x); off.append(time.perf_counter()-t)
        else:
            clear_active_profile(); t=time.perf_counter(); a=interval_matmul_block_hull_raw(*x); off.append(time.perf_counter()-t)
            set_active_profile(p); t=time.perf_counter(); b=interval_matmul_block_hull_raw(*x); on.append(time.perf_counter()-t)
        assert a==b
    clear_active_profile(); return median(off),median(on)

clear_active_profile(); p=calibrate_performance(quick=True,repeats=1,activate=False)
print('whole_signknown_overrides',p.interval_matrix_whole_signknown_overrides)
print('matrix_shape_overrides',p.matrix_shape_overrides)
print('metadata',p.metadata)
for shape,bits in [((32,32,32),320),((64,64,64),320),((32,48,32),320),((96,96,96),256)]:
    x=raw(shape,bits,240000+sum(shape)+bits)
    clear_active_profile(); dgate=_whole_signknown_gemm_profitable(*x)
    set_active_profile(p); cgate=_whole_signknown_gemm_profitable(*x); clear_active_profile()
    td,tc=paired(x,p)
    print(bits,shape,'default_gate',dgate,'calibrated_gate',cgate,'default_s',td,'calibrated_s',tc,'speedup',td/tc)
