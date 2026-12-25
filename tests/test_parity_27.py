from certified_intervals.certify import _parity_27_audit


def test_parity27_compact_audit():
    assert _parity_27_audit(False) > 0
