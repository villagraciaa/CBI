"""Deferred fixture. Run only in an authorized certification campaign."""
import argparse,tempfile
from pathlib import Path
import numpy as np
from certified_intervals import NativeBLASDEV,build_native_blas_dev,verify_native_gemm_dev,Matrix

def run(engine):
    rng=np.random.default_rng(61001)
    def host(a):return a if engine.backend=='cpu' else engine.xp.asnumpy(a)
    for complex_ in (False,True):
        def data(shape):
            a=rng.normal(size=shape)
            return a+1j*rng.normal(size=shape) if complex_ else a
        for m,k,n in [(1,1,1),(17,33,19),(33,65,67),(4,0,6),(0,4,3)]:
            a,b,c=data((m,k)),data((k,n)),data((m,n))
            for ta in 'NTC':
                aa=a if ta=='N' else a.T if ta=='T' else a.conj().T
                for tb in 'NTC':
                    bb=b if tb=='N' else b.T if tb=='T' else b.conj().T
                    res=host(engine.gemm(aa,bb,trans_a=ta,trans_b=tb,alpha=.75,beta=-.5,C=c))
                    np.testing.assert_allclose(res,.75*(a@b)-.5*c,rtol=2e-12,atol=2e-12)
            np.testing.assert_array_equal(host(engine.gemm(a,b,alpha=0,beta=1,C=c)),c)
            x=data((k,));y=data((m,));np.testing.assert_allclose(host(engine.gemv(a,x,alpha=.5,beta=2,y=y)),.5*(a@x)+2*y,rtol=2e-12,atol=2e-12)
        x,y=data((1001,)),data((1001,))
        np.testing.assert_allclose(host(engine.axpy(.125,x,y)),.125*x+y,rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(engine.dot(x,y),np.vdot(x,y),rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(engine.dot(x,y,conjugate=False),x@y,rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(engine.nrm2(x),np.linalg.norm(x),rtol=2e-13)
        np.testing.assert_allclose(engine.nrm2(np.array([1e200,1e200])),np.sqrt(2)*1e200,rtol=2e-13)
        a,b=data((3,5)),data((5,2));c=host(engine.gemm(a,b))
        proof=verify_native_gemm_dev(Matrix(a.tolist(),bits=128,complex_=complex_),Matrix(b.tolist(),bits=128,complex_=complex_),c)
        assert not proof.certified and proof.max_abs_error<1e-11
    for fn in (lambda:engine.gemm(np.ones((2,3)),np.ones((2,3))),lambda:engine.nrm2([float('nan')])):
        try:fn()
        except ValueError:pass
        else:raise AssertionError('invalid input accepted')
    old=engine.cap;engine.cap=8
    try:
        try:engine.gemm(np.ones((2,2)),np.ones((2,2)))
        except MemoryError:pass
        else:raise AssertionError('cap not enforced')
    finally:engine.cap=old

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true');p.add_argument('--openmp',action='store_true');args=p.parse_args()
    if args.gpu:run(NativeBLASDEV(backend='gpu'))
    else:
        with tempfile.TemporaryDirectory() as d:
            lib=build_native_blas_dev(Path(d)/'libcbi_blas.so',openmp=args.openmp)
            run(NativeBLASDEV(library=lib))
    print('Stage61 fixture PASS')
