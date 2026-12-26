"""DEFERRED. CPU/MPI/GPU/hybrid candidate and CPU exact proof checks."""
import sys
from fractions import Fraction
import numpy as np
from certified_intervals import (Interval,RealIntervalCSR,solve_hermitian_krylov_dev,
    verify_sparse_hermitian_eigenvalue_dev)

def main():
    comm=None; xp=np; backend='cpu'
    if '--mpi' in sys.argv:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    if '--gpu' in sys.argv:
        import cupy as xp
        backend='gpu'
    rank=0 if comm is None else comm.Get_rank()
    size=1 if comm is None else comm.Get_size()
    n=max(32,4*size); ids=np.array_split(np.arange(n),size)[rank]
    # rank-local diagonal complex Hermitian block, analytically known spectrum
    d=xp.asarray(1.+ids); rng=np.random.default_rng(123+rank)
    x0=xp.asarray(rng.normal(size=(len(ids),2))+1j*rng.normal(size=(len(ids),2)))
    for method in ('lanczos','lobpcg'):
        for which,expected in [('smallest',[1,2]),('largest',[n,n-1])]:
            r=solve_hermitian_krylov_dev(lambda x:d[:,None]*x,x0,k=2,method=method,
                which=which,backend=backend,comm=comm,max_basis=16,maxiter=500,rtol=1e-9)
            assert r.converged and not r.verification_certified
            assert np.allclose(r.values,expected,atol=1e-7,rtol=0)
            g=r.local_vectors.conj().T@r.local_vectors
            if comm is not None: g=comm.allreduce(g)
            assert np.allclose(g,np.eye(2),atol=1e-7)
    if rank==0:
        A=RealIntervalCSR((0,2,4),(0,1,0,1),(2,1,1,2),64)
        for v,e in [([1,1],3),([1j,-1j],1)]:
            p=verify_sparse_hermitian_eigenvalue_dev(A,v,e)
            assert p.residual_radius==0 and p.enclosure.lower==p.enclosure.upper==e
            assert not p.verification_certified and not p.eigenvalue_index_certified
        p=verify_sparse_hermitian_eigenvalue_dev(A,[1,0],2)
        assert p.residual_radius==1 and p.enclosure.lower==1 and p.enclosure.upper==3
        B=RealIntervalCSR((0,2,4),(0,1,0,1),(2,Interval.bounds(0,1,64),Interval.bounds(0,1,64),2),64)
        p=verify_sparse_hermitian_eigenvalue_dev(B,[1,1],Fraction(5,2))
        assert p.enclosure.lower<=2 and p.enclosure.upper>=3
        C=RealIntervalCSR((0,2,3),(0,1,1),(2,1,2),64)
        for mat,vec in [(C,[1,1]),(A,[0,0])]:
            try: verify_sparse_hermitian_eigenvalue_dev(mat,vec,1)
            except ValueError: pass
            else: raise AssertionError('invalid proof accepted')
        print('Stage45 tests passed')

if __name__=='__main__': main()
