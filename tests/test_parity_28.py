from certified_intervals.certify import _parity_28_audit


def test_parity28_compact_audit():
    assert _parity_28_audit(False) > 0
