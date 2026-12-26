#!/usr/bin/env python3
from __future__ import annotations
import pathlib, zipfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
VERSION='1.1.0.dev150'
OUT=ROOT/'dist'/f'certified_binary_intervals_pure_python_{VERSION}_development.zip'
EXCLUDE_TOP={'dist','.git','.pytest_cache','__pycache__'}
files=[]
for p in sorted(ROOT.rglob('*')):
    if not p.is_file():
        continue
    rel=p.relative_to(ROOT)
    if any(part in EXCLUDE_TOP for part in rel.parts):
        continue
    if p.suffix in {'.pyc','.pyo'}:
        continue
    files.append((rel.as_posix(),p.read_bytes()))
OUT.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for name,data in files:
        zi=zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0))
        zi.compress_type=zipfile.ZIP_DEFLATED
        zi.external_attr=0o644<<16
        z.writestr(zi,data)
print(OUT)
