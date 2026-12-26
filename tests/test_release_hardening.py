import ast
import json
from pathlib import Path

import pytest
import certified_intervals as c
from certified_intervals import Interval, Matrix, PerformanceProfile
from certified_intervals.fast_convolution import convolution_range_exact


def test_public_api_contract_exact():
    contract_path = Path(c.__file__).with_name('api_contract.json')
    contract = json.loads(contract_path.read_text())
    assert contract['contract_version'] == 1
    assert contract['release_line'] == '1.1'
    assert contract['version'] == c.__version__ == '1.1.0'
    assert contract['profile_schema_version'] == c.PROFILE_SCHEMA_VERSION == 1
    assert len(c.__all__) == len(set(c.__all__))
    assert sorted(c.__all__) == contract['public_exports']
    assert all(hasattr(c, name) for name in c.__all__)


def test_performance_profile_json_round_trip_and_legacy_dict():
    p = PerformanceProfile(
        convolution_overrides={(64, 64, 32): 'karatsuba'},
        matrix_overrides={(64, 64, 64, 256): 'strassen'},
        matrix_shape_overrides={(96, 96, 96, 320): 'classical'},
        series_thresholds={'inverse': 31, 'sqrt': 63},
        interval_matrix_midrad_min_dim=17,
        interval_matrix_midrad_ratio_den=9,
        interval_matrix_whole_signknown_overrides={(32, 32, 32, 320): True},
        metadata={'host': 'test', 'verified_exact_dispatch': True},
    )
    legacy = p.as_dict()
    assert all(isinstance(k, tuple) for k in legacy['convolution_overrides'])
    text = p.to_json(indent=None)
    assert text == p.to_json(indent=None)
    assert PerformanceProfile.from_json(text) == p
    assert PerformanceProfile.from_json(text).as_dict() == legacy


def test_profile_schema_rejects_unknown_or_invalid_data():
    p = PerformanceProfile()
    d = p.to_serializable_dict()
    d['schema_version'] = 999
    with pytest.raises(ValueError, match='unsupported PerformanceProfile schema_version'):
        PerformanceProfile.from_serializable_dict(d)

    d = p.to_serializable_dict(); d['extra'] = 1
    with pytest.raises(ValueError, match='invalid PerformanceProfile fields'):
        PerformanceProfile.from_serializable_dict(d)

    d = p.to_serializable_dict(); d['series_thresholds'] = {'inverse': 0}
    with pytest.raises(ValueError, match='invalid series_thresholds'):
        PerformanceProfile.from_serializable_dict(d)

    with pytest.raises(TypeError, match='profile JSON must be text'):
        PerformanceProfile.from_json(123)


def test_representative_exception_contracts():
    with pytest.raises(ValueError, match='^lower endpoint exceeds upper endpoint$'):
        Interval(2, 1)
    with pytest.raises(ValueError, match='^bits must be an integer from 1 to 1,000,000$'):
        Interval(0, 1, 0)
    with pytest.raises(ValueError, match=r'^precision mismatch; use rescale\(bits\) explicitly$'):
        Interval.point(1, 64) + Interval.point(1, 128)
    with pytest.raises(ZeroDivisionError, match='^interval contains zero$'):
        Interval.bounds(-1, 1).reciprocal()
    with pytest.raises(ValueError, match='^matrix must be nonempty$'):
        Matrix([])
    with pytest.raises(ValueError, match='^matrix rows must have equal length$'):
        Matrix([[1], [2, 3]])
    with pytest.raises(ValueError, match='^incompatible matrix product$'):
        Matrix([[1, 2]]) @ Matrix([[1, 2]])
    with pytest.raises(ValueError, match='^invalid convolution window$'):
        convolution_range_exact([1], [1], -1, 1)
    with pytest.raises(ValueError, match='^invalid convolution window$'):
        convolution_range_exact([1], [1], 0, 2)


def test_python310_static_grammar_gate():
    pkg = Path(c.__file__).resolve().parent
    for path in sorted(pkg.glob('*.py')):
        ast.parse(path.read_text(), filename=str(path), feature_version=(3, 10))
