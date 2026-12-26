#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, pathlib, subprocess, tempfile

def run(cmd, cwd=None):
    cp=subprocess.run(cmd,cwd=cwd,text=True,capture_output=True)
    return {'cmd':[str(x) for x in cmd],'returncode':cp.returncode,'stdout':cp.stdout,'stderr':cp.stderr}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--wheel',required=True)
    ap.add_argument('--source',required=True)
    ap.add_argument('--python',action='append',required=True,dest='pythons')
    ap.add_argument('--full',action='store_true')
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    wheel=str(pathlib.Path(args.wheel).resolve())
    source=str(pathlib.Path(args.source).resolve())
    reports=[]
    for exe in args.pythons:
        entry={'interpreter':exe}
        with tempfile.TemporaryDirectory(prefix='cbi-rc-matrix-') as td:
            venv=pathlib.Path(td)/'venv'
            r=run([exe,'-m','venv',str(venv)]); entry['venv']=r
            if r['returncode']:
                reports.append(entry); continue
            py=venv/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
            entry['install']=run([str(py),'-m','pip','install','--no-index','--no-deps',wheel])
            if entry['install']['returncode']:
                reports.append(entry); continue
            entry['version']=run([str(py),'-c','import platform,certified_intervals as c; print(platform.python_implementation(), platform.python_version(), c.__version__)'])
            entry['parity30']=run([str(py),'-m','certified_intervals.certify','--phase','parity30'])
            entry['parity31']=run([str(py),'-m','certified_intervals.certify','--phase','parity31'])
            entry['standard']=run([str(py),'-m','certified_intervals.certify'])
            entry['pytest']=run([str(py),'-m','pytest','-q'],cwd=source)
            if args.full:
                entry['full']=run([str(py),'-m','certified_intervals.certify','--full'])
        reports.append(entry)
    out={'wheel':wheel,'source':source,'reports':reports}
    pathlib.Path(args.output).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    ok=True
    for e in reports:
        for k,v in e.items():
            if isinstance(v,dict) and 'returncode' in v and v['returncode']!=0:
                ok=False
    return 0 if ok else 1
if __name__=='__main__':
    raise SystemExit(main())
