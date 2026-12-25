from certified_intervals.certify import _parity_25_audit


def test_parity25_compact_audit():
    assert _parity_25_audit(False) > 0
