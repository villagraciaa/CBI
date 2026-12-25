from certified_intervals.certify import _parity_31_audit

def test_parity31_standard():
    assert _parity_31_audit(False) > 0
