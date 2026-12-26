"""DEFERRED: run as script, optionally --mpi and/or --gpu. No tests run at Stage44."""
import sys
from fractions import Fraction
import numpy as np
from certified_intervals import GeometricMultigridDEV, AggregationMultigridDEV, Interval


def manufactured(shape,rank,size):
    block=(shape[0]+1)//size
    coordinates=[np.arange(rank*block+1,min((rank+1)*block,shape[0])+1)]
    coordinates.extend(np.arange(1,n+1) for n in shape[1:])
    axes=np.meshgrid(*coordinates,indexing='ij',sparse=True)
    factors=[v*(n+1-v) for n,v in zip(shape,axes)]
    x=np.ones(tuple(len(v) for v in coordinates),dtype=np.int64)
    for f in factors:x*=f
    b=np.zeros_like(x)
    for j in range(len(shape)):
        t=np.full(x.shape,2,dtype=np.int64)
        for k,f in enumerate(factors):
            if k!=j:t*=f
        b+=t
    return x,b


def main():
    comm=None
    if '--mpi' in sys.argv:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    rank=0 if comm is None else comm.Get_rank();size=1 if comm is None else comm.Get_size()
    backend='gpu' if '--gpu' in sys.argv else 'cpu'
    for shape in [(31,),(31,15),(15,7,7)]:
        if (shape[0]+1)%size or (shape[0]+1)//size<2:continue
        exact,b=manufactured(shape,rank,size)
        for smoother in ['jacobi','chebyshev']:
            mg=GeometricMultigridDEV(shape,comm=comm,backend=backend,smoother=smoother,coarse_sweeps=80)
            p=mg.verify(b,exact,bits=64)
            assert p.radius_raw==0 and p.residual_upper==0 and not p.verification_certified
            p=mg.verify(b,np.zeros_like(exact),bits=64)
            assert all(a.lower<=int(t)<=a.upper for a,t in zip(p.enclosure(),exact.flat))
            q=mg.solve(b,rtol=1e-9,max_cycles=500)
            assert q.converged and not q.verification_certified
            p=mg.verify(b,q.candidate,bits=64)
            assert all(a.lower<=int(t)<=a.upper for a,t in zip(p.enclosure(),exact.flat))
    if size==1:
        from scipy.sparse import diags
        n=63; A=diags([-1,2,-1],[-1,0,1],shape=(n,n),format='csr')
        mg=AggregationMultigridDEV(A,backend=backend)
        b=np.ones(n); q=mg.solve(b,rtol=1e-7,max_cycles=1000)
        assert q.converged and np.max(np.abs(A@q.candidate-b))<=1e-7
        assert not q.verification_certified
        try: AggregationMultigridDEV(A,max_hierarchy_nnz=1)
        except MemoryError: pass
        else: raise AssertionError('cap not enforced')
        g=GeometricMultigridDEV((1,));p=g.verify([Interval.bounds(1,2,64)],[0],bits=64)
        assert p.enclosure()[0].lower<=Fraction(1,2)<=p.enclosure()[0].upper
    if rank==0: print('Stage44 tests passed')

if __name__=='__main__':main()
