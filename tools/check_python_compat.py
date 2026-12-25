#!/usr/bin/env python3
"""Static source-grammar compatibility gate for the declared Python floor."""
from __future__ import annotations
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
files = sorted((ROOT / 'certified_intervals').glob('*.py'))
for path in files:
    ast.parse(path.read_text(), filename=str(path), feature_version=(3, 10))
print(f'PYTHON_3_10_STATIC_GRAMMAR: PASS ({len(files)} modules)')
