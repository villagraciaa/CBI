"""Exact-integer sparse CUDA development proofs. No automatic proof routing.

Real square interval CSR, common source precision <=256. Matrix rows are
streamed in budgeted batches; an entire input vector is resident per GPU.
The 640-bit row sum is on the unrounded encoded product grid. Only the host
performs outward conversion to the original precision. MPI distributes rows;
root owns the input/output and performs the final weighted comparison proof.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from importlib import resources
from operator import index
from .core import Interval
from .gpu_exact import (_to_raw256, _choose_outward_shift, _pack_signed,
                        _unpack_signed)
from .sparse_solvers_dev import (RealIntervalCSR, SparseSolverDEVResult, _vec,
                                 _weights, _mag, _mig, _point_candidate)


@dataclass(frozen=True, slots=True)
class GPUIntervalSpMVDEVResult:
    enclosure: tuple[Interval, ...]
    batches: int
    peak_device_payload_bytes: int
    status: str = 'DEV_GPU_PROOF_PENDING'
    verification_certified: bool = False


@lru_cache(maxsize=8)
def _kernel(device):
    import cupy as cp
    with cp.cuda.Device(device):
        base = resources.files('certified_intervals').joinpath('gpu')
        source = (base.joinpath('gpu_interval_gemm_256.cu').read_text()+'\n'+
                  base.joinpath('gpu_interval_csr_256.cu').read_text())
        module = cp.RawModule(code=source, options=('--std=c++14',),
                              name_expressions=('cbi_interval_csr_256',))
        return module, module.get_function('cbi_interval_csr_256')


def _encode(values,bits,np,cp):
    s, lo, hi = _choose_outward_shift([_to_raw256(v.lo,bits) for v in values],
                                      [_to_raw256(v.hi,bits) for v in values])
    ls,lm = _pack_signed(lo,np)
    hs,hm = _pack_signed(hi,np)
    return s, (cp.asarray(ls),cp.asarray(lm.reshape(-1)),
               cp.asarray(hs),cp.asarray(hm.reshape(-1)))


def _decode(sign, limbs):
    s = int(sign)
    nonzero = any(int(q)!=0 for q in limbs)
    if s not in (-1,0,1) or (s==0)==nonzero:
        raise ArithmeticError('noncanonical CUDA sparse sign/magnitude')
    return _unpack_signed(s,limbs)


def _row_batches(ptr, n, budget):
    """Count explicit device arrays only: x 66n; CSR 74z+8; rows 174r."""
    base = 66*n+8
    rows = len(ptr)-1
    if rows and base+174>budget:
        raise MemoryError('device payload cap cannot hold vector and one row')
    i=0
    while i<rows:
        j=i+1
        if base+74*(ptr[j]-ptr[i])+174>budget:
            raise MemoryError('single CSR row exceeds device payload cap')
        while j<rows and base+74*(ptr[j+1]-ptr[i])+174*(j+1-i)<=budget:
            j+=1
        yield i,j,base+74*(ptr[j]-ptr[i])+174*(j-i)
        i=j


def _local_product(ptr,col,data,x,bits,device,budget):
    if len(ptr)==1:
        return GPUIntervalSpMVDEVResult((),0,0)
    # Preflight every row before allocating device data. Streaming second pass.
    for _ in _row_batches(ptr,len(x),budget): pass
    import numpy as np
    import cupy as cp
    output=[]; batches=0; peak=0
    with cp.cuda.Device(device):
        sx, encoded_x = _encode(x,bits,np,cp)
        _, kernel = _kernel(device)
        for i,j,payload in _row_batches(ptr,len(x),budget):
            start,stop=ptr[i],ptr[j]; count=j-i
            sa,encoded_a = _encode(data[start:stop],bits,np,cp)
            if sa+sx>256:
                raise OverflowError('sparse CUDA outward scaling exceeds 256-bit shift contract')
            shift=512-sa-sx-bits
            divisor=1<<shift
            p=cp.asarray(np.asarray([q-start for q in ptr[i:j+1]],dtype=np.int64))
            c=cp.asarray(np.asarray(col[start:stop],dtype=np.int64))
            ls=cp.empty(count,dtype=cp.int8); hs=cp.empty_like(ls)
            lm=cp.empty(count*10,dtype=cp.uint64); hm=cp.empty_like(lm)
            ov=cp.empty(count,dtype=cp.uint32)
            threads=128; blocks=(count+threads-1)//threads
            if blocks>2147483647: raise OverflowError('CUDA grid dimension exceeds contract')
            kernel((blocks,),(threads,), (p,c,*encoded_a,*encoded_x,np.int64(count),ls,lm,hs,hm,ov))
            cp.cuda.get_current_stream().synchronize()
            if bool(cp.asnumpy(ov).any()):
                raise OverflowError('CUDA sparse interval accumulator overflow')
            lsh,hsh=cp.asnumpy(ls),cp.asnumpy(hs)
            lmh,hmh=cp.asnumpy(lm).reshape(count,10),cp.asnumpy(hm).reshape(count,10)
            for r in range(count):
                lo,hi=_decode(lsh[r],lmh[r]),_decode(hsh[r],hmh[r])
                if lo>hi: raise ArithmeticError('reversed CUDA sparse endpoints')
                output.append(Interval(lo//divisor,-((-hi)//divisor),bits))
            batches+=1; peak=max(peak,payload)
            del p,c,encoded_a,ls,lm,hs,hm,ov,lsh,hsh,lmh,hmh
    return GPUIntervalSpMVDEVResult(tuple(output),batches,peak)


def _root_prepare(comm, fn):
    """Broadcast root preparation errors before starting other collectives."""
    if comm is None: return fn()
    value=None; error=None
    if comm.Get_rank()==0:
        try: value=fn()
        except Exception as exc: error=f'{type(exc).__name__}: {exc}'
    error=comm.bcast(error,root=0)
    if error is not None: raise RuntimeError('MPI root input: '+error)
    return value


def gpu_interval_csr_matvec_dev(A=None, x=None, *, comm=None, gpu_device=0,
                                 max_device_payload_bytes=128*1024**2):
    """Exact outward sparse interval product, pending GPU certification.

    In MPI, A and x supplied on rank zero; each rank calls collectively.
    gpu_device is rank-local (one visible GPU per rank recommended). Return
    only on root. Rank-local Python/CUDA exceptions are collected before
    gathering results. Hard process/device failure is not recoverable here.
    The cap bounds explicitly allocated device arrays, not allocator pools,
    compilation workspace, CUDA context or host allocations.
    """
    rank=0 if comm is None else comm.Get_rank()
    size=1 if comm is None else comm.Get_size()
    def prep():
        if not isinstance(A,RealIntervalCSR): raise TypeError('A must be RealIntervalCSR')
        if A.bits>256: raise ValueError('CUDA sparse proof requires bits <=256')
        if A.n>=(1<<63) or len(A.data)>=(1<<63): raise OverflowError('CSR index range')
        vec=_vec(x,A.n,A.bits)
        parts=[]
        # Contiguous row blocks; split by row count, not by nnz.
        for r in range(size):
            i=A.n*r//size; j=A.n*(r+1)//size; start=A.indptr[i]; end=A.indptr[j]
            parts.append((tuple(q-start for q in A.indptr[i:j+1]),A.indices[start:end],A.data[start:end]))
        return (vec,A.bits,parts)
    prepared=_root_prepare(comm,prep)
    if comm is None:
        vec,bits,parts=prepared
        return _local_product(*parts[0],vec,bits,index(gpu_device),index(max_device_payload_bytes))
    vec,bits=comm.bcast(prepared[:2] if rank==0 else None,root=0)
    part=comm.scatter(prepared[2] if rank==0 else None,root=0)
    error=None; local=None
    try:
        local=_local_product(*part,vec,bits,index(gpu_device),index(max_device_payload_bytes))
    except Exception as exc: error=f'rank {rank}: {type(exc).__name__}: {exc}'
    errors=comm.allgather(error)
    if any(e is not None for e in errors):
        raise RuntimeError('MPI sparse CUDA proof failed: '+'; '.join(e for e in errors if e is not None))
    gathered=comm.gather(local,root=0)
    if rank!=0: return None
    return GPUIntervalSpMVDEVResult(tuple(v for r in gathered for v in r.enclosure),
                                   sum(r.batches for r in gathered),
                                   max(r.peak_device_payload_bytes for r in gathered))


def solve_sparse_linear_gpu_dev(A=None,rhs=None,*,candidate=None,weights=None,comm=None,
                                gpu_device=0,max_device_payload_bytes=128*1024**2):
    """Weighted dominance enclosure using exact CUDA residual product.

    Explicit candidate required (CPU/GPU/MPI candidate generation independent).
    Proof margins and final bounds are exact on root CPU. Never returns a
    certified, invertible or unique flag before the GPU oracle campaign.
    """
    rank=0 if comm is None else comm.Get_rank()
    def prep():
        if not isinstance(A,RealIntervalCSR): raise TypeError('A must be RealIntervalCSR')
        if A.bits>256: raise ValueError('CUDA sparse proof requires bits <=256')
        b=_vec(rhs,A.n,A.bits); w=_weights(weights,A.n)
        x=_point_candidate(candidate,A.n,A.bits)
        margins=[]
        for i in range(A.n):
            d=off=0
            for k in A.row(i):
                j,a=A.indices[k],A.data[k]
                if i==j: d=_mig(a)*w[i]
                else: off+=_mag(a)*w[j]
            margins.append(d-off)
        return b,w,x,margins
    prepared=_root_prepare(comm,prep)
    ok=all(q>0 for q in prepared[3]) if rank==0 else None
    if comm is not None: ok=comm.bcast(ok,root=0)
    if not ok:
        return SparseSolverDEVResult(None,'DEV_PROOF_INCONCLUSIVE','gpu_weighted_csr_dominance') if rank==0 else None
    points=tuple(Interval(q,q,A.bits) for q in prepared[2]) if rank==0 else None
    prod=gpu_interval_csr_matvec_dev(A,points,comm=comm,gpu_device=gpu_device,
                                     max_device_payload_bytes=max_device_payload_bytes)
    if rank!=0: return None
    b,w,x,margins=prepared; S=1<<A.bits; radius=Fraction(0); residual=0
    for bi,ai,di in zip(b,prod.enclosure,margins):
        r=max(abs(bi.lo-ai.hi),abs(bi.hi-ai.lo)); residual=max(residual,r)
        radius=max(radius,Fraction(r,di))
    out=tuple(Interval.bounds(Fraction(v,S)-wi*radius,Fraction(v,S)+wi*radius,A.bits)
              for v,wi in zip(x,w))
    return SparseSolverDEVResult(out,'DEV_GPU_PROOF_PENDING','gpu_weighted_csr_dominance',
                                 Fraction(residual,S),radius)
