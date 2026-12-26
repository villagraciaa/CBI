#!/usr/bin/env python3
"""Build the universal pure-Python wheel without setuptools or network access."""
from __future__ import annotations
import base64, csv, hashlib, io, pathlib, zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
VERSION = "1.1.0.dev150"
DIST = "certified_binary_intervals"
OUT = ROOT / "dist" / f"{DIST}-{VERSION}-py3-none-any.whl"
INFO = f"{DIST}-{VERSION}.dist-info"

files = {}
for pattern in ("*.py", "*.json"):
    for p in sorted((ROOT / "certified_intervals").glob(pattern)):
        files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
for p in sorted((ROOT / "certified_intervals" / "gpu").glob("*.cu")):
    files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
for p in sorted((ROOT / "certified_intervals" / "native").glob("*.cpp")):
    files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
readme = (ROOT / "README.md").read_text()
files[f"{INFO}/METADATA"] = (f"""Metadata-Version: 2.4\nName: certified-binary-intervals\nVersion: {VERSION}\nSummary: Pure-Python certified real, complex, interval and validated numerical computing\nLicense: MIT\nRequires-Python: >=3.10\nKeywords: interval arithmetic,validated numerics,certified numerics,exact arithmetic\nClassifier: Programming Language :: Python :: 3\nClassifier: Programming Language :: Python :: 3 :: Only\nClassifier: Operating System :: OS Independent\nClassifier: Topic :: Scientific/Engineering :: Mathematics\nDescription-Content-Type: text/markdown\n\n{readme}\n""").encode()
files[f"{INFO}/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: certified-binary-intervals deterministic builder\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
files[f"{INFO}/top_level.txt"] = b"certified_intervals\n"

def digest(data):
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
rows = [[name, f"sha256={digest(data)}", str(len(data))] for name, data in files.items()]
record = io.StringIO(); w = csv.writer(record, lineterminator="\n")
for row in rows: w.writerow(row)
w.writerow([f"{INFO}/RECORD", "", ""])
files[f"{INFO}/RECORD"] = record.getvalue().encode()

OUT.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for name, data in files.items():
        zi = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = 0o644 << 16
        z.writestr(zi, data)
print(OUT)
