from certified_intervals.fast_convolution import (
    convolution_range_exact, convolution_window_schoolbook,
    _direct_clipped_window_profitable,
)


def test_direct_clipped_gate_boundaries():
    assert _direct_clipped_window_profitable(512,512,64)
    assert not _direct_clipped_window_profitable(512,512,65)
    assert _direct_clipped_window_profitable(512,1024,128)
    assert not _direct_clipped_window_profitable(512,1024,129)


def test_direct_clipped_rectangular_exact():
    a=[(-1)**i*(i+3)**3 for i in range(257)]
    b=[(-1)**(i+1)*(2*i+5)**2 for i in range(514)]
    total=len(a)+len(b)-1; w=64; lo=(total-w)//2; hi=lo+w
    assert convolution_range_exact(a,b,lo,hi) == convolution_window_schoolbook(a,b,lo,hi)
