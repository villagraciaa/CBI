"""Complex rectangular CSR products; exact integer CPU oracle and pending CUDA path.
No automatic routing or certification. Common scale for real/imag components.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from importlib import resources
from operator import index
from .core import Interval
from .complex import ComplexBall
from .sparse_solvers_dev import _mag, _mig, _weights
from .sparse_gpu_proof_dev import _encode, _decode, _root_prepare


def _box(x,bits):
    if isinstance(x,ComplexBall):
        if x.real.bits!=bits: raise ValueError('mixed precision')
        return x
    if isinstance(x,Interval):
        if x.bits!=bits: raise ValueError('mixed precision')
        return ComplexBall(x,Interval.point(0,bits))
    if isinstance(x,complex):
        return ComplexBall.point(Fraction(x.real),Fraction(x.imag),bits)
    return ComplexBall.point(x,0,bits)


@dataclass(frozen=True,slots=True)
class ComplexIntervalCSR:
    indptr: tuple[int,...]
    indices: tuple[int,...]
    data: tuple[ComplexBall,...]
    bits: int=128
    def __post_init__(self):
        b=index(self.bits);Interval.point(0,b)
        p=tuple(map(index,self.indptr));j=tuple(map(index,self.indices));a=tuple(_box(v,b) for v in self.data)
        n=len(p)-1
        if n<1 or p[0]!=0 or p[-1]!=len(j) or len(a)!=len(j): raise ValueError('invalid CSR shape')
        for i in range(n):
            if not 0<=p[i]<=p[i+1]<=len(j): raise ValueError('invalid CSR pointers')
            prev=-1
            for k in range(p[i],p[i+1]):
                if not prev<j[k]<n: raise ValueError('columns must be sorted unique and in range')
                prev=j[k]
        for k,v in zip(('bits','indptr','indices','data'),(b,p,j,a)): object.__setattr__(self,k,v)
    @property
    def n(self): return len(self.indptr)-1


@dataclass(frozen=True,slots=True)
class ComplexSparseProductDEVResult:
    enclosure: tuple[ComplexBall,...]
    batches: int
    peak_device_payload_bytes: int
    status: str
    verification_certified: bool=False


@dataclass(frozen=True,slots=True)
class ComplexSparseLinearDEVResult:
    enclosure: tuple[ComplexBall,...]|None
    bound: Fraction|None
    status: str
    verification_certified: bool=False
    unique: bool=False
    family_invertible: bool=False


def _vec(x,n,b):
    v=tuple(_box(z,b) for z in x)
    if len(v)!=n: raise ValueError('vector length mismatch')
    return v


def _mul(a,b):
    p=(a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi)
    return min(p),max(p)


def _round(l,u,den,b):
    if l>u: raise ArithmeticError('reversed endpoints')
    return Interval(l//den,-((-u)//den),b)


def _cpu(ptr,col,a,x,b):
    out=[];den=1<<b
    for i in range(len(ptr)-1):
        rl=ru=il=iu=0
        for k in range(ptr[i],ptr[i+1]):
            z,w=a[k],x[col[k]]
            l,u=_mul(z.real,w.real);rl+=l;ru+=u
            l,u=_mul(z.imag,w.imag);rl-=u;ru-=l
            l,u=_mul(z.real,w.imag);il+=l;iu+=u
            l,u=_mul(z.imag,w.real);il+=l;iu+=u
        out.append(ComplexBall(_round(rl,ru,den,b),_round(il,iu,den,b)))
    return ComplexSparseProductDEVResult(tuple(out),0,0,'DEV_CPU_PROOF_PENDING')


@lru_cache(maxsize=8)
def _kernel(device):
    import cupy as cp
    with cp.cuda.Device(device):
        base=resources.files('certified_intervals').joinpath('gpu')
        src='\n'.join(base.joinpath(n).read_text() for n in ('gpu_interval_gemm_256.cu','gpu_interval_csr_256.cu','gpu_complex_interval_csr_256.cu'))
        mod=cp.RawModule(code=src,options=('--std=c++14',),name_expressions=('cbi_complex_interval_csr_256',))
        return mod,mod.get_function('cbi_complex_interval_csr_256')


def _batches(ptr,n,budget):
    # x=132n, matrix=132z, column=8z, pointers=8(r+1), outputs=324r, flag=4r
    base=132*n+8; i=0
    while i<len(ptr)-1:
        j=i+1
        if base+140*(ptr[j]-ptr[i])+336>budget: raise MemoryError('single row exceeds complex device payload cap')
        while j<len(ptr)-1 and base+140*(ptr[j+1]-ptr[i])+336*(j+1-i)<=budget: j+=1
        yield i,j,base+140*(ptr[j]-ptr[i])+336*(j-i)
        i=j


def _gpu(ptr,col,a,x,b,device,budget):
    if len(ptr)==1:return ComplexSparseProductDEVResult((),0,0,'DEV_GPU_PROOF_PENDING')
    for _ in _batches(ptr,len(x),budget):pass
    import numpy as np
    import cupy as cp
    out=[];count=peak=0
    with cp.cuda.Device(device):
        sx,ex=_encode([v for z in x for v in (z.real,z.imag)],b,np,cp)
        _,kernel=_kernel(device)
        for i,j,mem in _batches(ptr,len(x),budget):
            start,stop=ptr[i],ptr[j];r=j-i
            sa,ea=_encode([v for z in a[start:stop] for v in (z.real,z.imag)],b,np,cp)
            if sa+sx>256:raise OverflowError('combined scale exceeds CUDA contract')
            den=1<<(512-sa-sx-b)
            p=cp.asarray(np.asarray([v-start for v in ptr[i:j+1]],dtype=np.int64));c=cp.asarray(np.asarray(col[start:stop],dtype=np.int64))
            ls=cp.empty(2*r,dtype=cp.int8);hs=cp.empty_like(ls);lm=cp.empty(20*r,dtype=cp.uint64);hm=cp.empty_like(lm);flags=cp.empty(r,dtype=cp.uint32)
            blocks=(r+127)//128
            if blocks>2147483647:raise OverflowError('CUDA grid dimension')
            kernel((blocks,),(128,),(p,c,*ea,*ex,np.int64(r),ls,lm,hs,hm,flags))
            cp.cuda.get_current_stream().synchronize()
            if cp.asnumpy(flags).any():raise OverflowError('complex sparse accumulation overflow')
            lsh,hsh=cp.asnumpy(ls),cp.asnumpy(hs);lmh,hmh=cp.asnumpy(lm).reshape(-1,10),cp.asnumpy(hm).reshape(-1,10)
            vals=[_round(_decode(lsh[k],lmh[k]),_decode(hsh[k],hmh[k]),den,b) for k in range(2*r)]
            out.extend(ComplexBall(vals[k],vals[k+1]) for k in range(0,2*r,2));count+=1;peak=max(peak,mem)
            del ea,p,c,ls,lm,hs,hm,flags,lsh,hsh,lmh,hmh,vals
    return ComplexSparseProductDEVResult(tuple(out),count,peak,'DEV_GPU_PROOF_PENDING')


def complex_interval_csr_matvec_dev(A=None,x=None,*,backend='cpu',comm=None,gpu_device=0,max_device_payload_bytes=128*1024**2):
    """Collective row distributed product; root inputs and root-only result.
    CPU is unscaled exact oracle; CUDA encloses it when scaling widens inputs.
    Explicit cap excludes pools, CUDA context, kernel local and host memory.
    """
    rank=0 if comm is None else comm.Get_rank();size=1 if comm is None else comm.Get_size()
    def prep():
        if not isinstance(A,ComplexIntervalCSR):raise TypeError('A must be ComplexIntervalCSR')
        if backend not in ('cpu','gpu'):raise ValueError('unknown backend')
        if backend=='gpu' and (A.bits>256 or A.n>=1<<62 or len(A.data)>=1<<62):raise ValueError('GPU precision/index contract')
        v=_vec(x,A.n,A.bits);parts=[]
        for r in range(size):
            i,j=A.n*r//size,A.n*(r+1)//size;l,u=A.indptr[i],A.indptr[j]
            parts.append((tuple(q-l for q in A.indptr[i:j+1]),A.indices[l:u],A.data[l:u]))
        return v,A.bits,backend,parts
    prepared=_root_prepare(comm,prep)
    if comm is None:v,b,mode,parts=prepared;part=parts[0]
    else:
        v,b,mode=comm.bcast(prepared[:3] if rank==0 else None,root=0)
        part=comm.scatter(prepared[3] if rank==0 else None,root=0)
    def run():return _cpu(*part,v,b) if mode=='cpu' else _gpu(*part,v,b,index(gpu_device),index(max_device_payload_bytes))
    if comm is None:return run()
    res=None;error=None
    try:res=run()
    except Exception as exc:error=f'rank {rank}: {type(exc).__name__}: {exc}'
    errors=comm.allgather(error)
    if any(e is not None for e in errors):raise RuntimeError('; '.join(e for e in errors if e is not None))
    gathered=comm.gather(res,root=0)
    if rank!=0:return None
    return ComplexSparseProductDEVResult(tuple(v for r in gathered for v in r.enclosure),sum(r.batches for r in gathered),max(r.peak_device_payload_bytes for r in gathered),'DEV_GPU_PROOF_PENDING' if mode=='gpu' else 'DEV_MPI_CPU_PROOF_PENDING')


def solve_complex_sparse_linear_dev(A=None,rhs=None,*,candidate=None,weights=None,backend='cpu',comm=None,gpu_device=0,max_device_payload_bytes=128*1024**2):
    """Sufficient complex modulus weighted dominance, exact CPU margins.
    Requires explicit dyadic candidate (midpoint of supplied box). Never certified.
    """
    rank=0 if comm is None else comm.Get_rank()
    def prep():
        if not isinstance(A,ComplexIntervalCSR):raise TypeError('A must be ComplexIntervalCSR')
        if backend not in ('cpu','gpu'):raise ValueError('unknown backend')
        b=A.bits;w=_weights(weights,A.n);rhs0=_vec(rhs,A.n,b);x=[];d=[]
        for v in _vec(candidate,A.n,b):
            r=(v.real.lo+v.real.hi)//2;i=(v.imag.lo+v.imag.hi)//2
            x.append(ComplexBall(Interval(r,r,b),Interval(i,i,b)))
        for i in range(A.n):
            diag=off=0
            for k in range(A.indptr[i],A.indptr[i+1]):
                j=A.indices[k];a=A.data[k]
                if i==j:diag=max(_mig(a.real),_mig(a.imag))*w[i]
                else:off+=(_mag(a.real)+_mag(a.imag))*w[j]
            d.append(diag-off)
        return rhs0,tuple(x),w,d
    prepared=_root_prepare(comm,prep)
    ok=all(v>0 for v in prepared[3]) if rank==0 else None
    if comm is not None:ok=comm.bcast(ok,root=0)
    if not ok:return ComplexSparseLinearDEVResult(None,None,'DEV_PROOF_INCONCLUSIVE') if rank==0 else None
    prod=complex_interval_csr_matvec_dev(A,prepared[1] if rank==0 else None,backend=backend,comm=comm,gpu_device=gpu_device,max_device_payload_bytes=max_device_payload_bytes)
    if rank!=0:return None
    rhs0,x,w,d=prepared;b=A.bits;s=1<<b
    radius=max(Fraction(_mag(v.real-p.real)+_mag(v.imag-p.imag),di) for v,p,di in zip(rhs0,prod.enclosure,d))
    out=tuple(ComplexBall(Interval.bounds(Fraction(v.real.lo,s)-wi*radius,Fraction(v.real.hi,s)+wi*radius,b),Interval.bounds(Fraction(v.imag.lo,s)-wi*radius,Fraction(v.imag.hi,s)+wi*radius,b)) for v,wi in zip(x,w))
    return ComplexSparseLinearDEVResult(out,radius,prod.status)
