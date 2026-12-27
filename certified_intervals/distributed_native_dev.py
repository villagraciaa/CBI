"""Opt-in native numerical adapters; no new proof authority or auto dispatch."""
from __future__ import annotations
from dataclasses import dataclass, replace
from operator import index
from math import prod
from .native_blas_dev import NativeBLASDEV
from .native_fft_dev import NativeFFTPlanDEV, _sizes
from .periodic_fft_dev import PeriodicFFTDEV, _parts


@dataclass(frozen=True)
class DistributedNativeGEMMDEVResult:
    local_matrix: object
    global_shape: tuple
    row_range: tuple
    panels: int
    principal_payload_bytes: int
    status: str = 'DEV_DISTRIBUTED_NATIVE_GEMM_PENDING'
    verification_certified: bool = False


def _collective(comm, fn):
    """Synchronize ordinary local Python/backend failures before next collective."""
    error = None
    result = None
    try:
        result = fn()
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    errors = [error] if comm is None else comm.allgather(error)
    if any(e is not None for e in errors):
        raise RuntimeError('distributed native operation: '+str(errors))
    return result


def distributed_native_gemm_dev(A_local, B_local, *, blas, comm=None,
                                panel_rows=128, max_payload_bytes=256*1024**2):
    """C_local = A_local @ B, with A row shards and B inner-dimension row shards.

    All ranks call in the same order. Rank-ordered contiguous row partitions,
    including empty shards, define global A and B. B is broadcast panelwise,
    never assembled globally by this function. Host MPI staging, local native
    GEMM, FP64/complex128 promotion across ranks. Returns device-local C for
    GPU. Cap estimates owned principal numeric buffers, excluding caller inputs,
    MPI/runtime/allocator overhead and temporary finite-check arrays.
    """
    import numpy as np
    rank = 0 if comm is None else comm.Get_rank()
    def validate():
        if not isinstance(blas, NativeBLASDEV):
            raise TypeError('explicit NativeBLASDEV instance required')
        p, cap = index(panel_rows), index(max_payload_bytes)
        if p < 1 or cap < 1:
            raise ValueError('positive panel and payload caps required')
        with blas._context():
            xp = blas.xp
            # Inputs must already reside on the selected backend: no hidden
            # full-matrix transfers/copies outside the panel budget.
            if not isinstance(A_local, xp.ndarray) or not isinstance(B_local, xp.ndarray):
                raise TypeError('backend-local arrays required')
            a, b = A_local, B_local
            if blas.backend == 'gpu' and (a.device.id != blas.device or b.device.id != blas.device):
                raise ValueError('input device mismatch')
            if a.ndim != 2 or b.ndim != 2 or any(x.dtype.kind not in 'biufc' for x in (a,b)):
                raise ValueError('numeric matrix shards required')
            # Check by panels later; even unused empty products need finite inputs.
            if not bool(xp.all(xp.isfinite(a))) or not bool(xp.all(xp.isfinite(b))):
                raise ValueError('nonfinite matrix shard')
            return (tuple(a.shape), tuple(b.shape), a.dtype.kind=='c' or b.dtype.kind=='c', p, cap, blas.backend, blas.cap)
    local = _collective(comm, validate)
    meta = [local] if comm is None else comm.allgather(local)
    k, n = local[0][1], local[1][1]
    if any(v[0][1]!=k or v[1][1]!=n or v[3:6]!=local[3:6] for v in meta):
        raise ValueError('inconsistent distributed GEMM dimensions or controls')
    if sum(v[1][0] for v in meta)!=k or min(k,n)<1 or sum(v[0][0] for v in meta)<1:
        raise ValueError('nonempty compatible global matrices required')
    dtype = np.dtype('complex128' if any(v[2] for v in meta) else 'float64')
    d = dtype.itemsize
    # Two output-sized arrays (accumulator and temporary GEMM result); two
    # local A panel equivalents and four B panel equivalents for host/device
    # staging, conversion and owner copy. Conservative principal estimate.
    # Also respect Stage61's per-result cap and CUDA grid-y limit.
    mmax = max(v[0][0] for v in meta)
    cap = local[4]
    if any(v[0][0]*n*d>v[6] for v in meta):
        raise MemoryError('native BLAS result cap')
    if blas.backend=='gpu' and (mmax>16*65535 or n>16*2147483647):
        raise ValueError('native CUDA GEMM grid limit; repartition rows/columns')
    width = min(local[3], k, (2**31-1)//n, (cap-2*mmax*n*d)//(d*(2*mmax+4*n)))
    if width < 1:
        raise MemoryError('distributed GEMM principal payload cap')
    m = local[0][0]
    def allocate():
        with blas._context():
            return blas.xp.zeros((m,n),dtype=dtype)
    c = _collective(comm, allocate)
    off = count = 0
    for owner, v in enumerate(meta):
        nb = v[1][0]
        for j in range(0,nb,width):
            q = min(width,nb-j)
            def stage():
                with blas._context():
                    if rank==owner:
                        b = B_local[j:j+q,:]
                        if blas.backend=='gpu':
                            b = blas.xp.asnumpy(b)
                        return np.array(b,dtype=dtype,order="C",copy=True)
                    return np.empty((q,n),dtype=dtype)
            host = _collective(comm, stage)
            if comm is not None:
                # Typed buffer collective; no pickle of numeric panels.
                comm.Bcast(host,root=owner)
            def accumulate():
                with blas._context():
                    xp=blas.xp
                    if m:
                        a = xp.ascontiguousarray(A_local[:,off+j:off+j+q],dtype=dtype)
                        b = xp.asarray(host,dtype=dtype,order="C")
                        c[...] += blas.gemm(a,b)
                        if not bool(xp.all(xp.isfinite(c))):
                            raise ArithmeticError('nonfinite accumulated GEMM')
            _collective(comm, accumulate)
            del host
            count+=1
        off+=nb
    lo = sum(v[0][0] for v in meta[:rank])
    payload = d*(2*m*n+(2*m+4*n)*width)
    return DistributedNativeGEMMDEVResult(c,(sum(v[0][0] for v in meta),n),(lo,lo+m),count,payload)


class NativePeriodicFFTDEV(PeriodicFFTDEV):
    """Stage47 periodic solver with opt-in Stage63 CPU plans, same stencil/proof.

    Reuses the inherited decomposition, transpose, inverse symbol, residual and
    PCG implementation. Host CPU plans only; existing GPU solver is unchanged.
    All ranks must construct/close/use in identical order. No automatic routing.
    """
    def __init__(self, shape, *, library=None, weights=None, shift=0, comm=None,
                 max_payload_bytes=256*1024**2):
        self._native_plans=[]
        self._native_closed=False
        self._local_plan=None; self._column_plan=None
        # Preflight before Stage47 allocates the inverse symbol.
        rank=0 if comm is None else comm.Get_rank()
        size=1 if comm is None else comm.Get_size()
        def preflight():
            dims=tuple(index(n) for n in shape)
            if not 1<=len(dims)<=3 or min(dims)<2 or size>min(dims[0],prod(dims[1:])):
                raise ValueError('invalid periodic grid or rank count')
            lo,hi=_parts(dims[0],size)[rank]
            slab=(hi-lo,)+dims[1:]
            lo,hi=_parts(prod(dims[1:]),size)[rank]
            cs=(dims[0],hi-lo)
            cap=index(max_payload_bytes)
            if cap<1:raise ValueError('positive FFT payload cap required')
            axes=tuple(range(1,len(dims)))
            def estimate(shape,axes):
                lengths=set(shape[a] for a in axes)
                return sum(_sizes(n)[0] for n in lengths)+max(_sizes(n)[1] for n in lengths)+64*prod(shape)
            # Both plans persist. Include extra slab/column work arrays and
            # host transpose staging and inherited symbol creation.
            bound=estimate(cs,(0,))+(estimate(slab,axes) if axes else 0)+64*(prod(cs)+prod(slab))
            if bound>cap:raise MemoryError('native periodic FFT principal payload cap')
            return dims, cap, cs, axes, bound
        dims,cap,cs,axes,self.payload_bytes=_collective(comm,preflight)
        super().__init__(dims,weights=weights,shift=shift,backend='cpu',comm=comm)
        def prepare():
            if axes:
                self._local_plan=NativeFFTPlanDEV(self.local_shape,library=library,axes=axes,norm='backward',max_payload_bytes=cap)
                self._native_plans.append(self._local_plan)
            self._column_plan=NativeFFTPlanDEV(cs,library=library,axes=(0,),norm='backward',max_payload_bytes=cap)
            self._native_plans.append(self._column_plan)
        try:
            _collective(self.comm,prepare)
        except Exception:
            self.close();raise
    def close(self):
        for p in self._native_plans:p.close()
        self._native_plans.clear();self._native_closed=True
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def solve(self,*args,**kwargs):
        return replace(super().solve(*args,**kwargs),status='DEV_NATIVE_PERIODIC_FFT_PENDING')
    def solve_reaction(self,*args,**kwargs):
        return replace(super().solve_reaction(*args,**kwargs),status='DEV_NATIVE_PERIODIC_FFT_PENDING')
    def _transpose(self,x,forward):
        # Same Stage47 slab/column decomposition, synchronize packing and
        # unpacking errors before peers enter the next collective.
        if self.comm is None:return x
        np=self.np
        def pack():
            return [np.ascontiguousarray(x[:,l:h] if forward else x[l:h,:])
                    for l,h in (self.columns if forward else self.rows)]
        send=_collective(self.comm,pack)
        recv=self.comm.alltoall(send)
        del send
        return _collective(self.comm,lambda:np.concatenate(recv,axis=0 if forward else 1))
    def _apply(self,b):
        def first():
            if self._native_closed:raise RuntimeError('native periodic FFT closed')
            f=self._local_plan.execute(b) if self._local_plan is not None else b.astype(self.np.complex128)
            return f.reshape(self.local_shape[0],self.cols)
        f=_collective(self.comm,first)
        f=self._transpose(f,True)
        def spectral():
            g=self._column_plan.execute(f)
            g*=self.inverse_symbol
            return self._column_plan.execute(g,inverse=True)
        f=_collective(self.comm,spectral)
        f=self._transpose(f,False)
        def last():
            g=f.reshape(self.local_shape)
            if self._local_plan is not None:g=self._local_plan.execute(g,inverse=True)
            out=g.real.copy()
            if not self.np.all(self.np.isfinite(out)):raise ArithmeticError('nonfinite native periodic output')
            return out
        return _collective(self.comm,last)


@dataclass(frozen=True)
class DistributedNativeGEMMProofDEVResult:
    local_enclosure: object
    max_component_error: object
    panels: int
    status: str = 'DEV_DISTRIBUTED_NATIVE_GEMM_PROOF_PENDING'
    verification_certified: bool = False


def verify_distributed_native_gemm_dev(A_local, B_local, candidate_local, *, comm=None,
                                       panel_rows=32, max_entries=1000000, max_products=10000000):
    """Stream CPU interval products using the frozen Matrix engine.

    Same row layout as candidate, but nonempty homogeneous Matrix shards on
    each rank; exact dyadic or interval inputs. Candidate is a host array of
    finite binary64 (or exact integer/Fraction) scalars. Work caps count
    principal entries/products, not Python object bytes or integer bit costs.
    No floating-point reductions in the proof, no new certification authority.
    """
    from fractions import Fraction
    from math import isfinite
    from .linalg import Matrix, _new_matrix
    from .core import Interval
    from .complex import ComplexBall
    rank=0 if comm is None else comm.Get_rank()
    def validate():
        if not isinstance(A_local,Matrix) or not isinstance(B_local,Matrix):
            raise TypeError('nonempty interval Matrix shards required')
        a,b=A_local,B_local
        if (a.bits,a.is_complex)!=(b.bits,b.is_complex):raise ValueError('incompatible interval types')
        controls=tuple(index(v) for v in (panel_rows,max_entries,max_products))
        if min(controls)<1:raise ValueError('positive proof caps required')
        return a.shape,b.shape,a.bits,a.is_complex,controls
    v=_collective(comm,validate)
    meta=[v] if comm is None else comm.allgather(v)
    k,n=v[0][1],v[1][1]
    if any(x[0][1]!=k or x[1][1]!=n or x[2:]!=v[2:] for x in meta) or sum(x[1][0] for x in meta)!=k:
        raise ValueError('inconsistent proof layout, precision or controls')
    bits,complex_=v[2:4]; p,entries,products=v[4]
    mmax=max(x[0][0] for x in meta);m=v[0][0]
    if mmax*k*n>products:raise MemoryError('proof product cap')
    # Principal interval entries, not an actual RSS bound. Matrix internals
    # can allocate several integer work matrices in addition to these.
    width=min(p,k,(entries-4*mmax*n)//(mmax+2*n))
    if width<1:raise MemoryError('proof entry cap')
    def encode():
        rows=tuple(tuple(row) for row in candidate_local)
        if len(rows)!=m or any(len(row)!=n for row in rows):raise ValueError('candidate shape mismatch')
        def box(x):
            if type(x).__module__.startswith('numpy') and hasattr(x,'item'):x=x.item()
            if type(x) not in (int,float,complex,Fraction):raise TypeError('exact rational or binary64 candidate required')
            if isinstance(x,complex):
                if not complex_ or not isfinite(x.real) or not isfinite(x.imag):raise ValueError('invalid complex candidate')
                return ComplexBall.point(Fraction.from_float(x.real),Fraction.from_float(x.imag),bits)
            if isinstance(x,float):
                if not isfinite(x):raise ValueError('nonfinite candidate')
                x=Fraction.from_float(x)
            return ComplexBall.point(x,0,bits) if complex_ else Interval.point(x,bits)
        return _new_matrix([[box(x) for x in row] for row in rows])
    cand=_collective(comm,encode)
    out=None;off=count=0
    for owner,x in enumerate(meta):
        nb=x[1][0]
        for j in range(0,nb,width):
            q=min(width,nb-j)
            panel=_collective(comm,lambda: _new_matrix(B_local.rows[j:j+q]) if rank==owner else None)
            if comm is not None:panel=comm.bcast(panel,root=owner)
            def add():
                a=_new_matrix([row[off+j:off+j+q] for row in A_local.rows])
                term=a@panel
                return term if out is None else out+term
            out=_collective(comm,add)
            del panel
            count+=1
        off+=nb
    def err():
        e=out-cand
        return Fraction(max(abs(y) for row in e.rows for z in row for t in ((z.real,z.imag) if complex_ else (z,)) for y in (t.lo,t.hi)),1<<bits)
    local=_collective(comm,err)
    global_error=local if comm is None else max(comm.allgather(local))
    return DistributedNativeGEMMProofDEVResult(out,global_error,count)
