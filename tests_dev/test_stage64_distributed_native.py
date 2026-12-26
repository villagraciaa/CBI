"""Deferred certification fixture; execute only after explicit authorization."""
import argparse
import tempfile
from pathlib import Path
import numpy as np
from certified_intervals import (NativeBLASDEV, build_native_blas_dev, build_native_fft_dev,
    NativePeriodicFFTDEV, PeriodicFFTDEV, Matrix, distributed_native_gemm_dev,
    verify_distributed_native_gemm_dev)
from certified_intervals.periodic_fft_dev import _parts


def run(comm, gpu=False):
    rank=0 if comm is None else comm.Get_rank()
    size=1 if comm is None else comm.Get_size()
    with tempfile.TemporaryDirectory() as d:
        if gpu:
            import cupy as cp
            blas=NativeBLASDEV(backend='gpu',gpu_device=rank%cp.cuda.runtime.getDeviceCount())
        else:
            blas=NativeBLASDEV(library=build_native_blas_dev(Path(d)/'libblas.so'))
        rng=np.random.default_rng(64)
        m,k,n=2*size+1,3*size+1,5
        l,h=_parts(m,size)[rank];s,t=_parts(k,size)[rank]
        for complex_ in (False,True):
            a=rng.normal(size=(m,k));b=rng.normal(size=(k,n))
            if complex_:a=a+1j*rng.normal(size=a.shape);b=b+1j*rng.normal(size=b.shape)
            with blas._context():
                al=blas.xp.asarray(a[l:h]);bl=blas.xp.asarray(b[s:t]);
                res=distributed_native_gemm_dev(al,bl,blas=blas,comm=comm,panel_rows=2)
                c=res.local_matrix if not gpu else blas.xp.asnumpy(res.local_matrix)
            np.testing.assert_allclose(c,(a@b)[l:h],rtol=1e-12,atol=1e-12)
            proof=verify_distributed_native_gemm_dev(Matrix(a[l:h].tolist(),bits=128,complex_=complex_),Matrix(b[s:t].tolist(),bits=128,complex_=complex_),c,comm=comm,panel_rows=2)
            assert proof.max_component_error<1e-10 and not proof.verification_certified
            assert res.row_range==(l,h) and res.global_shape==(m,n)
        # All ranks must fail together if one has an invalid shard.
        with blas._context():
            bad=blas.xp.asarray(a[l:h]).copy();bb=blas.xp.asarray(b[s:t]);
            if rank==0:bad[0,0]=float('nan')
            try:distributed_native_gemm_dev(bad,bb,blas=blas,comm=comm)
            except RuntimeError:pass
            else:raise AssertionError('nonfinite shard accepted')
        shape=(2*size+1,max(5,size))
        b=np.arange(np.prod(shape),dtype=float).reshape(shape)
        l,h=_parts(shape[0],size)[rank]
        lib=build_native_fft_dev(Path(d)/'libfft.so')
        for shift in (0,1):
            f=b-b.mean() if shift==0 else b
            old=PeriodicFFTDEV(shape,shift=shift,comm=comm)
            with NativePeriodicFFTDEV(shape,shift=shift,comm=comm,library=lib) as new:
                r=new.solve(f[l:h]);assert r.converged
                np.testing.assert_allclose(r.candidate,old.solve(f[l:h]).candidate,rtol=1e-11,atol=1e-11)
                proof=new.verify(f[l:h],r.candidate);assert not proof.verification_certified
            try:new.apply(f[l:h])
            except RuntimeError:pass
            else:raise AssertionError('closed plan accepted')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mpi',action='store_true');p.add_argument('--gpu',action='store_true');args=p.parse_args()
    comm=None
    if args.mpi:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    run(comm,args.gpu)
