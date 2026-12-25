from certified_intervals.certify import _parity_26_audit
from certified_intervals.fast_convolution import convolution_short_mulders, convolution_schoolbook


def test_parity26_compact_audit():
    assert _parity_26_audit(False) > 0


def test_short_product_rectangular_edge_case():
    a=[(-1)**i*(i+3)**3 for i in range(73)]
    b=[(-1)**(i+1)*(2*i+5)**2 for i in range(101)]
    assert convolution_short_mulders(a,b,61) == convolution_schoolbook(a,b,truncate=61)
