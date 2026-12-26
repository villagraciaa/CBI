#!/usr/bin/env python3
"""Verify the packaged public API manifest against the import surface."""
from __future__ import annotations
import json
from pathlib import Path
import certified_intervals as c

contract = json.loads(Path(c.__file__).with_name('api_contract.json').read_text())
assert contract['version'] == c.__version__
assert contract['profile_schema_version'] == c.PROFILE_SCHEMA_VERSION
assert len(c.__all__) == len(set(c.__all__))
assert sorted(c.__all__) == contract['public_exports']
for name in c.__all__:
    assert hasattr(c, name), name
print(f'PUBLIC_API_CONTRACT: PASS ({len(c.__all__)} exports)')
