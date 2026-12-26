import random
from certified_intervals.fast_matrix import (
    interval_matmul_midrad_raw, _interval_matmul_midrad_raw_legacy,
    complex_interval_matmul_midrad_raw, _complex_interval_matmul_midrad_raw_legacy,
    complex_interval_matmul_signknown_hull_raw, complex_signknown_gemm_profitable,
    _interval_midrad_fused_profitable, _complex_midrad_fused_profitable,
)


def _mat(n,bits,seed,signknown=False):
    r=random.Random(seed); base=1 << max(2,bits-2)
    lo=[]; hi=[]
    for i in range(n):
        lr=[]; hr=[]
        for j in range(n):
            w=r.randrange(0,7)
            if signknown:
                m=base+r.getrandbits(max(2,bits-4))
                if r.getrandbits(1): l,h=m,m+w
                else: l,h=-m-w,-m
            else:
                c=r.getrandbits(max(3,bits-1))-base; l,h=c-w,c+w
            lr.append(l); hr.append(h)
        lo.append(lr); hi.append(hr)
    return lo,hi


def test_real_midrad_fusion_exact_and_gated():
    a=_mat(24,128,1); b=_mat(24,128,2); raw=(*a,*b)
    assert _interval_midrad_fused_profitable(*raw)
    assert interval_matmul_midrad_raw(*raw)==_interval_matmul_midrad_raw_legacy(*raw)


def test_complex_midrad_fusion_exact_and_gated():
    raw=(*_mat(24,256,3),*_mat(24,256,4),*_mat(24,256,5),*_mat(24,256,6))
    assert _complex_midrad_fused_profitable(*raw)
    assert complex_interval_matmul_midrad_raw(*raw)==_complex_interval_matmul_midrad_raw_legacy(*raw)


def test_complex_signknown_gate_unchanged_and_1024_exclusion():
    raw=(*_mat(32,512,7,True),*_mat(32,512,8,True),*_mat(32,512,9,True),*_mat(32,512,10,True))
    assert complex_signknown_gemm_profitable(*raw)
    a=complex_interval_matmul_signknown_hull_raw(*raw)
    assert a==complex_interval_matmul_signknown_hull_raw(*raw)
    raw2=(*_mat(32,1024,11,True),*_mat(32,1024,12,True),*_mat(32,1024,13,True),*_mat(32,1024,14,True))
    assert not complex_signknown_gemm_profitable(*raw2)
