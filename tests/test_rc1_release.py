import hashlib, json
from pathlib import Path
import certified_intervals as c

def test_rc1_contract_and_numerical_freeze():
    pkg=Path(c.__file__).resolve().parent
    rc=json.loads((pkg/'rc_contract.json').read_text())
    freeze=json.loads((pkg/'numerical_freeze_1_0.json').read_text())
    assert c.__version__ == '1.1.0'
    assert rc['release'] == '1.0.0'
    assert rc['final_release_blocked_until_runtime_matrix'] is False
    assert freeze['module_count'] == 36
    for name, expected in freeze['modules'].items():
        assert hashlib.sha256((pkg/name).read_bytes()).hexdigest() == expected
