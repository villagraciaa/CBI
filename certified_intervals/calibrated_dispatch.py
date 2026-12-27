"""Explicit offline calibration; never benchmark in a production calculation."""
import hashlib,json,os,platform,tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np

def key(a,workers):
    h=hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob('*.py')): h.update(p.read_bytes())
    return json.dumps([platform.platform(),platform.processor(),np.__version__,a.shape,a.dtype.str,workers,os.environ.get('CBI_NUMBA_QL'),h.hexdigest()])

def choose(a,workers):
    path=os.environ.get('CBI_DISPATCH_PROFILE')
    if path:
        try:
            value=json.loads(Path(path).read_text()).get(key(a,workers))
            if value in ('ql','divide_and_conquer'): return value
        except (OSError,ValueError): pass
    return 'ql'

def calibrate(a,workers,path,validator,repeats=5):
    from .hermitian_eigensolver import eigh
    times={}
    for method in ('ql','divide_and_conquer'):
        result=eigh(a,method=method,workers=workers)
        if not validator(result): continue
        samples=[]
        for _ in range(repeats):
            t=perf_counter_ns(); result=eigh(a,method=method,workers=workers); samples.append(perf_counter_ns()-t)
            if not validator(result): break
        else: times[method]=median(samples)
    if not times: raise ArithmeticError('no accepted method')
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    try: data=json.loads(path.read_text())
    except (OSError,ValueError): data={}
    data[key(a,workers)]=min(times,key=times.get)
    fd,tmp=tempfile.mkstemp(dir=path.parent); os.close(fd)
    try: Path(tmp).write_text(json.dumps(data)); os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    return times
