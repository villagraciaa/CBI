import random
from certified_intervals.fast_matrix import (
    interval_matmul_block_hull_raw,
    interval_matmul_signknown_hull_raw,
    _interval_product_num_bounds,
)


def scalar_hull(alo,ahi,blo,bhi):
    nr=len(alo); inner=len(blo); nc=len(blo[0])
    lo=[[0]*nc for _ in range(nr)]; hi=[[0]*nc for _ in range(nr)]
    for i in range(nr):
        for k in range(inner):
            for j in range(nc):
                l,h=_interval_product_num_bounds(alo[i][k],ahi[i][k],blo[k][j],bhi[k][j])
                lo[i][j]+=l; hi[i][j]+=h
    return lo,hi


def gen(rows,inner,cols,bits,seed):
    rng=random.Random(seed); S=1<<bits
    alo=[];ahi=[]
    for _ in range(rows):
        rl=[];rh=[]
        for _ in range(inner):
            sg=-1 if rng.getrandbits(1) else 1; mag=rng.randint(S//64,S//8); w=rng.randint(0,12)
            if sg>0: rl.append(mag); rh.append(mag+w)
            else: rl.append(-mag-w); rh.append(-mag)
        alo.append(rl);ahi.append(rh)
    blo=[];bhi=[]
    for _ in range(inner):
        rl=[];rh=[]
        for _ in range(cols):
            sg=-1 if rng.getrandbits(1) else 1; mag=rng.randint(S//64,S//8); w=rng.randint(0,12)
            if sg>0: rl.append(mag); rh.append(mag+w)
            else: rl.append(-mag-w); rh.append(-mag)
        blo.append(rl);bhi.append(rh)
    return alo,ahi,blo,bhi


def test_signknown_raw_exact_hull_random_rectangles():
    for bits in (64,128,384):
        for shape in ((3,5,4),(7,6,9),(16,16,16)):
            a=gen(*shape,bits,seed=bits+sum(shape))
            got=interval_matmul_signknown_hull_raw(*a)
            ref=scalar_hull(*a)
            assert got == ref


def test_block_dispatch_signknown_preserves_exact_hull():
    # 384-bit, 32-cube meets the conservative automatic gate.
    a=gen(32,32,32,384,seed=38432)
    got=interval_matmul_block_hull_raw(*a,block=32)
    ref=scalar_hull(*a)
    assert got == ref


def test_crossing_zero_tile_falls_back_exactly():
    a=list(gen(32,32,32,384,seed=991))
    alo,ahi,blo,bhi=a
    alo[3][5]=-(1<<383); ahi[3][5]=(1<<383)
    blo[7][4]=-(1<<382); bhi[7][4]=(1<<382)
    got=interval_matmul_block_hull_raw(alo,ahi,blo,bhi,block=32)
    ref=scalar_hull(alo,ahi,blo,bhi)
    assert got == ref
