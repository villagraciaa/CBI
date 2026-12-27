"""Opt-in local trusted cache; checksum detects accidental corruption, not tampering."""
import os, tempfile, hashlib, zipfile
from pathlib import Path
import numpy as np

def plan_arrays(m):
    x=np.arange(m,dtype=np.int64); rev=np.zeros_like(x)
    for _ in range(m.bit_length()-1):
        rev=(rev<<1)|(x&1); x>>=1
    return rev,np.exp(-2j*np.pi*np.arange(m//2)/m)

def digest(m,a,b):
    h=hashlib.sha256(f'v2:{m}:{np.__version__}'.encode())
    for x in (a,b): h.update(x.dtype.str.encode()); h.update(x.tobytes())
    return h.hexdigest()

def load_plan(m):
    if m<1 or m&(m-1): raise ValueError('power of two required')
    root=os.environ.get('CBI_FFT_CACHE_DIR')
    if not root or m>32768: return plan_arrays(m)
    path=Path(root)/f'v2-{m}.npz'
    try:
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() and path.stat().st_size<32*m+4096:
            with zipfile.ZipFile(path) as z:
                if sum(i.file_size for i in z.infolist())>32*m+4096: raise ValueError('oversized plan')
            with np.load(path,allow_pickle=False) as z:
                a,b=z['rev'],z['w']
                if a.dtype==np.int64 and b.dtype==np.complex128 and a.shape==(m,) and b.shape==(m//2,) and np.all((a>=0)&(a<m)) and np.isfinite(b).all() and digest(m,a,b)==str(z['checksum'].item()):
                    return a,b
    except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile): pass
    a,b=plan_arrays(m)
    try:
        fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.npz'); os.close(fd)
        try:
            np.savez(tmp,rev=a,w=b,checksum=digest(m,a,b)); os.replace(tmp,path)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    except OSError: pass
    return a,b
