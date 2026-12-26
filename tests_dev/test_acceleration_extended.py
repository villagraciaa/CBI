"""Deferred CPU/GPU/MPI fixtures. Not run during source development."""
import sys
from fractions import Fraction
import numpy as np
from certified_intervals import (RealIntervalCSR,solve_stationary_dev,verify_richardson_contraction_dev,solve_scf_mixing_dev,KerkerPreconditionerDEV)

def main():
    comm=None
    if '--mpi' in sys.argv:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    rank=0 if comm is None else comm.Get_rank(); size=1 if comm is None else comm.Get_size()
    backend='gpu' if '--gpu' in sys.argv else 'cpu'; xp=np
    if backend=='gpu':
        import cupy as xp
    n=max(16,size*2); ids=np.array_split(np.arange(n),size)[rank]; d=np.linspace(1,4,n)[ids]
    for method in ('richardson','chebyshev'):
        r=solve_stationary_dev(lambda x:xp.asarray(d[:,None])*x,d,method=method,omega=.3,spectral_bounds=(1,4),backend=backend,comm=comm)
        assert r.converged and np.max(abs(r.local_vector-1))<1e-8
    for method in ('linear','pulay','anderson'):
        r=solve_scf_mixing_dev(lambda x:.5*x+.5,np.zeros(len(ids)),method=method,backend=backend,comm=comm)
        assert r.converged and np.max(abs(r.local_vector-1))<1e-6
    kerker=KerkerPreconditionerDEV((max(8,size),max(8,size)),backend=backend,comm=comm)
    y=kerker.apply(xp.ones(kerker.fft.local_shape)); assert float(xp.max(abs(y)))<1e-12
    A=RealIntervalCSR((0,2,4),(0,1,0,1),(4,1,1,4))
    p=verify_richardson_contraction_dev(A,(5,5),(0,0),inverse_diagonal=(Fraction(1,4),)*2)
    assert p.enclosure is not None and p.contraction_upper==Fraction(1,4) and not p.verification_certified
    assert all(v.lo<=1<<A.bits<=v.hi for v in p.enclosure)
    assert verify_richardson_contraction_dev(A,(5,5),(0,0)).enclosure is None
if __name__=='__main__': main()
