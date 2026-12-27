"""Independent reusable radix-2/Bluestein complex FFT, unnormalized both ways."""
import numpy as np
from .cpu_acceleration import compiled
from .fft_disk_cache import load_plan

class FFTPlan:
    def __init__(self,n):
        self.n=n
        self.m=n if not n&(n-1) else 1<<(2*n-2).bit_length()
        m=self.m
        self.rev,self.w=load_plan(m)
        self.twiddles=tuple(self.w[::m//k] for k in (1<<i for i in range(1,m.bit_length())))
        self.chirp=self.kernel=None
        if m!=n:
            k=np.arange(n,dtype=np.int64)
            self.chirp=np.exp(-1j*np.pi*((k*k)%(2*n))/n)
            b=np.zeros(m,complex); b[:n]=self.chirp.conj(); b[-(n-1):]=self.chirp[1:][::-1].conj()
            self.kernel=self.radix(b)
    def radix(self,x):
        kernel=compiled("radix")
        if kernel is not None:
            return kernel(np.ascontiguousarray(x).reshape(-1,self.m),self.rev,self.w).reshape(x.shape)
        a=x[...,self.rev].copy()
        for w in self.twiddles:
            h=w.size; b=a.reshape(a.shape[:-1]+(-1,2*h))
            u=b[...,:h].copy(); v=b[...,h:]*w
            b[...,:h]=u+v; b[...,h:]=u-v
        return a
    def execute(self,x,inverse=False):
        # Process one row at a time to bound Bluestein workspace.
        out=np.empty_like(x); rows=x.reshape(-1,self.n); dst=out.reshape(-1,self.n)
        for i,row in enumerate(rows):
            r=row.conj() if inverse else row
            if self.chirp is None: y=self.radix(r)
            else:
                a=np.zeros(self.m,complex); a[:self.n]=r*self.chirp
                y=(self.radix((self.radix(a)*self.kernel).conj()).conj()/self.m)[:self.n]*self.chirp
            dst[i]=y.conj() if inverse else y
        return out


from functools import lru_cache

@lru_cache(maxsize=8)
def _cached_plan(n):
    plan=FFTPlan(n)
    for a in (plan.rev,plan.w,*plan.twiddles,plan.chirp,plan.kernel):
        if a is not None: a.flags.writeable=False
    return plan

def shared_plan(n):
    # Bound retained memory: larger plans remain instance-local.
    return _cached_plan(n) if n <= 16384 else FFTPlan(n)
