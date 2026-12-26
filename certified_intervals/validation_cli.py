"""Command-line interface for independent transcendental certificates."""
from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path
import sys

from .validation import (
    exp_certificate,
    log_certificate,
    atanh_certificate,
    certificate_to_json,
    certificate_from_json,
    verify_certificate,
)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Create or verify exact-rational transcendental certificates.")
    sub = p.add_subparsers(dest="command", required=True)

    for name in ("exp", "log", "atanh"):
        q = sub.add_parser(name, help=f"create a {name} certificate")
        q.add_argument("x", help="exact rational input, e.g. 1/3, -2, 0.125")
        q.add_argument("--bits", type=int, default=128)
        q.add_argument("--guard", type=int, default=32)
        q.add_argument("--out", type=Path)

    q = sub.add_parser("verify", help="verify a certificate JSON file")
    q.add_argument("file", type=Path)

    args = p.parse_args(argv)
    if args.command == "verify":
        cert = certificate_from_json(args.file.read_text())
        ok = verify_certificate(cert)
        print("CERTIFICATE: PASS" if ok else "CERTIFICATE: FAIL")
        return 0 if ok else 1

    x = Fraction(args.x)
    if args.command == "exp":
        cert = exp_certificate(x, args.bits, args.guard)
    elif args.command == "log":
        cert = log_certificate(x, args.bits, args.guard)
    else:
        cert = atanh_certificate(x, args.bits, args.guard)

    text = certificate_to_json(cert)
    if args.out:
        args.out.write_text(text + "\n")
        print(args.out)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
