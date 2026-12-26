"""Deferred Stage 51 CPU/MPI/GPU/hybrid candidate and exact proof tests."""
import sys
from fractions import Fraction
import numpy as np
from certified_intervals import (Interval, RealIntervalCSR,
    solve_generalized_hermitian_dev, verify_sparse_generalized_eigenvalue_dev)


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
    n=max(24,4*size); ids=np.array_split(np.arange(n),size)[rank]
    s=xp.asarray(1.+ids/n); h=s*xp.asarray(1.+ids)
    rng=np.random.default_rng(987+rank)
    x0=xp.asarray(rng.normal(size=(len(ids),2))+1j*rng.normal(size=(len(ids),2)))
    for method in ('krylov','lobpcg'):
        for which,expected in [('smallest',[1,2]),('largest',[n,n-1])]:
            r=solve_generalized_hermitian_dev(lambda x:h[:,None]*x,lambda x:s[:,None]*x,
                x0,k=2,method=method,which=which,backend=backend,comm=comm,
                max_basis=16,maxiter=500,rtol=1e-9)
            assert r.converged and not r.verification_certified
            assert np.allclose(r.values,expected,atol=1e-7,rtol=0)
            assert r.overlap_orthogonality_error<=1e-8
    if rank==0:
        # Noncommuting dense 2x2 Hermitian pencil, full trial subspace.
        H=xp.asarray([[3.,1j],[-1j,5.]])
        S=xp.asarray([[2.,.25],[.25,1.]])
        r=solve_generalized_hermitian_dev(lambda x:H@x,lambda x:S@x,
            xp.eye(2,dtype=xp.complex128),k=2,max_basis=3,backend=backend)
        from scipy.linalg import eigh
        host=lambda a: np.asarray(a) if xp is np else xp.asnumpy(a)
        assert r.converged and np.allclose(r.values,eigh(host(H),host(S),eigvals_only=True),atol=1e-10)
        h=RealIntervalCSR((0,2,4),(0,1,0,1),(4,2,2,4),64)
        s=RealIntervalCSR((0,2,4),(0,1,0,1),(2,1,1,2),64)
        p=verify_sparse_generalized_eigenvalue_dev(h,s,[1j,-1j],2)
        assert p.overlap_gap_lower==1 and p.residual_radius==0 and p.enclosure.lower==p.enclosure.upper==2
        assert not p.verification_certified and not p.eigenvalue_index_certified
        # H=2S exact, wrong theta=1 gives r=S*x; ||r||/g=3 for x=[1,1].
        p=verify_sparse_generalized_eigenvalue_dev(h,s,[1,1],1)
        assert p.residual_radius==3 and p.enclosure.lower==-2 and p.enclosure.upper==4
        bad=RealIntervalCSR((0,2,4),(0,1,0,1),(1,1,1,1),64)
        assert verify_sparse_generalized_eigenvalue_dev(h,bad,[1,1],2).enclosure is None
        hi=RealIntervalCSR((0,2,4),(0,1,0,1),(Interval.bounds(3,5,64),2,2,Interval.bounds(3,5,64)),64)
        p=verify_sparse_generalized_eigenvalue_dev(hi,s,[1,1],2)
        assert p.enclosure.lower<=1 and p.enclosure.upper>=3
        asymmetric=RealIntervalCSR((0,2,3),(0,1,1),(4,2,4),64)
        for a,v in [(asymmetric,[1,1]),(h,[0,0])]:
            try: verify_sparse_generalized_eigenvalue_dev(a,s,v,2)
            except ValueError: pass
            else: raise AssertionError('expected fail closed')

if __name__=='__main__': main()
