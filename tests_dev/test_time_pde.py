"""Deferred Stage52 fixtures; not executed during development."""
import argparse
import numpy as np
from scipy.linalg import expm
from fractions import Fraction
from certified_intervals import (Interval,RealIntervalCSR,
    propagate_exponential_dev,propagate_sparse_linear_interval_dev)


def main():
    p=argparse.ArgumentParser();p.add_argument('--mpi',action='store_true');p.add_argument('--gpu',action='store_true');args=p.parse_args()
    comm=None
    if args.mpi:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    rank=0 if comm is None else comm.Get_rank();size=1 if comm is None else comm.Get_size()
    xp=np
    if args.gpu:
        import cupy as xp
        assert xp.cuda.runtime.getDeviceCount()==1, 'one visible GPU per rank'
    # Independent local diagonal diffusion modes, globally distributed vector.
    lam=xp.asarray([-rank-1.,-rank-2.]);x0=xp.asarray([1.,2.]);
    for end in (0.25,-0.25):
        r=propagate_exponential_dev(lambda x:lam[:,None]*x,x0,end,backend='gpu' if args.gpu else 'cpu',comm=comm,max_basis=2*size,max_step=.25)
        expected=np.asarray([np.exp((-rank-1)*end),2*np.exp((-rank-2)*end)])
        ok=r.completed and np.allclose(r.local_vector,expected,rtol=1e-8,atol=1e-10) and not r.verification_certified
        assert ok if comm is None else all(comm.allgather(ok))
    # Real skew oscillator = wave-mode first-order system; exact proof checks.
    A=RealIntervalCSR((0,1,2),(1,0),(1,-1),128)
    initial=(1,0); r=propagate_sparse_linear_interval_dev(A,initial,'0.1',order=18)
    assert r.completed and not r.verification_certified and r.time_reached==Fraction(1,10)
    # Reference via rational alternating series, not rounded FP64 values.
    t=Fraction(1,10)
    from math import factorial
    for iv,offset,sign in zip(r.enclosure,(0,1),(1,-1)):
        a=sign*sum((-1)**k*t**(2*k+offset)/factorial(2*k+offset) for k in range(20))
        b=a+sign*t**(40+offset)/factorial(40+offset)
        assert iv.lower<=min(a,b) and iv.upper>=max(a,b)
    zero=RealIntervalCSR((0,0,0),(),(),128)
    r=propagate_sparse_linear_interval_dev(zero,(Interval.bounds(-1,1),2),'-0.2')
    assert r.completed and r.enclosure[0]==Interval.bounds(-1,1) and r.enclosure[1]==Interval.point(2)
    r=propagate_sparse_linear_interval_dev(A,initial,'10',order=1,initial_step='1',min_step='1',max_step='1',atol='1e-30',rtol='0')
    assert not r.completed and r.time_reached==0
    if comm is None:
        # Nonnormal matrix and complex input. Dense oracle only for fixture.
        M=xp.asarray([[-1.,10.],[0.,-2.]]);x=xp.asarray([1j,1.]);r=propagate_exponential_dev(lambda z:M@z,x,.2,backend='gpu' if args.gpu else 'cpu',max_basis=2)
        assert r.completed and np.allclose(r.local_vector,expm(.2*np.array([[-1.,10.],[0.,-2.]]))@np.array([1j,1.]),rtol=1e-9)

if __name__=='__main__':main()
