import random

from certified_intervals.tuning import (
    PerformanceProfile, set_active_profile, clear_active_profile,
    calibrate_performance, matrix_override,
)
from certified_intervals.fast_matrix import (
    _whole_signknown_gemm_profitable,
    interval_matmul_block_hull_raw,
    interval_matmul_signknown_hull_raw,
)


def _signknown(shape, bits, seed):
    nr, inner, nc = shape
    rr = random.Random(seed)
    base = 1 << (bits - 1)
    def box(r, c):
        lo=[]; hi=[]
        for i in range(r):
            lr=[]; hr=[]
            for j in range(c):
                mag=base + rr.randrange(1<<18)
                w=rr.randrange(4)
                if rr.getrandbits(1): l,h=mag,mag+w
                else: l,h=-(mag+w),-mag
                lr.append(l); hr.append(h)
            lo.append(lr); hi.append(hr)
        return lo,hi
    alo,ahi=box(nr,inner); blo,bhi=box(inner,nc)
    return alo,ahi,blo,bhi


def test_manual_profile_can_expand_static_gate_without_changing_hull():
    raw=_signknown((32,32,32),320,240001)
    clear_active_profile()
    assert not _whole_signknown_gemm_profitable(*raw)
    p=PerformanceProfile(interval_matrix_whole_signknown_overrides={(32,32,32,320):True})
    set_active_profile(p)
    try:
        assert _whole_signknown_gemm_profitable(*raw)
        got=interval_matmul_block_hull_raw(*raw)
        ref=interval_matmul_signknown_hull_raw(*raw)
        assert got==ref
    finally:
        clear_active_profile()


def test_manual_profile_can_narrow_static_gate():
    raw=_signknown((64,64,64),320,240002)
    clear_active_profile()
    assert _whole_signknown_gemm_profitable(*raw)
    p=PerformanceProfile(interval_matrix_whole_signknown_overrides={(64,64,64,320):False})
    set_active_profile(p)
    try:
        assert not _whole_signknown_gemm_profitable(*raw)
        got=interval_matmul_block_hull_raw(*raw)
        ref=interval_matmul_signknown_hull_raw(*raw)
        assert got==ref
    finally:
        clear_active_profile()


def test_shape_specific_buckets_do_not_alias_rectangles():
    sq=_signknown((32,32,32),320,240003)
    rect=_signknown((32,48,32),320,240004)
    p=PerformanceProfile(interval_matrix_whole_signknown_overrides={(32,32,32,320):True})
    set_active_profile(p)
    try:
        assert _whole_signknown_gemm_profitable(*sq)
        assert not _whole_signknown_gemm_profitable(*rect)
    finally:
        clear_active_profile()


def test_quick_calibration_verifies_interval_matrix_candidates():
    clear_active_profile()
    p=calibrate_performance(quick=True,repeats=1,activate=False)
    assert p.metadata['verified_exact_dispatch'] is True
    assert p.metadata['whole_signknown_verified_cases'] == 2
    assert p.metadata['whole_signknown_recorded_cases'] <= 2
    assert all(isinstance(v,bool) for v in p.interval_matrix_whole_signknown_overrides.values())
    assert clear_active_profile() is None


def test_new_shape_specific_matrix_profile_does_not_alias_64_and_96():
    p=PerformanceProfile(
        matrix_overrides={(64,64,64,256):'strassen'},
        matrix_shape_overrides={(64,64,64,256):'strassen'},
    )
    set_active_profile(p)
    try:
        assert matrix_override(64,64,64,256) == 'strassen'
        assert matrix_override(96,96,96,256) is None
        assert matrix_override(64,96,64,256) is None
    finally:
        clear_active_profile()


def test_legacy_manual_matrix_profile_remains_square_only():
    p=PerformanceProfile(matrix_overrides={(64,64,64,256):'strassen'})
    set_active_profile(p)
    try:
        assert matrix_override(96,96,96,256) == 'strassen'
        assert matrix_override(64,96,64,256) is None
    finally:
        clear_active_profile()
