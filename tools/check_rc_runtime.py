#!/usr/bin/env python3
from __future__ import annotations
import json, platform, subprocess, sys
from pathlib import Path

def run(*args):
    cp=subprocess.run([sys.executable,*args],text=True,capture_output=True)
    return {'args':args,'returncode':cp.returncode,'stdout':cp.stdout,'stderr':cp.stderr}

def main():
    import certified_intervals as c
    pkg=Path(c.__file__).resolve().parent
    rc=json.loads((pkg/'rc_contract.json').read_text())
    report={
      'python_version':platform.python_version(),
      'python_implementation':platform.python_implementation(),
      'package_version':c.__version__,
      'rc_contract':rc,
      'parity30':run('-m','certified_intervals.certify','--phase','parity30'),
      'parity31':run('-m','certified_intervals.certify','--phase','parity31'),
    }
    print(json.dumps(report,indent=2,sort_keys=True))
    return 0 if all(report[k]['returncode']==0 for k in ('parity30','parity31')) else 1
if __name__=='__main__':
    raise SystemExit(main())
