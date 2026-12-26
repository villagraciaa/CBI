"""Deferred numerical tests. Run serial, --gpu, --mpi, or both explicitly."""
import argparse
import numpy as np
from certified_intervals import (RealIntervalCSR,solve_arnoldi_dev,sparse_gershgorin_clusters_dev,verify_sparse_nonnormal_residual_dev)

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true');p.add_argument('--mpi',action='store_true');a=p.parse_args()
    comm=None
    if a.mpi:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    rank=0 if comm is None else comm.Get_rank();size=1 if comm is None else comm.Get_size()
    n=max(8,size*2);A=np.diag(np.arange(1,n+1,dtype=float))+np.diag(np.ones(n-1)*0.125,1)
    blocks=np.array_split(np.arange(n),size);ix=blocks[rank]
    xp=np
    if a.gpu:
        import cupy as xp
    local=xp.asarray(A[ix,:]);z=xp.asarray(np.eye(n,dtype=complex)[ix,:])
    def op(v):
        host=np.asarray(v) if xp is np else xp.asnumpy(v)
        full=host if comm is None else np.concatenate(comm.allgather(host),axis=0)
        return local@xp.asarray(full)
    r=solve_arnoldi_dev(op,z,k=2,max_basis=n+1,comm=comm,backend='gpu' if a.gpu else 'cpu')
    assert r.converged and np.allclose(r.values,[n,n-1]) and not r.verification_certified
    if rank==0:
        B=RealIntervalCSR((0,2,3),(0,1,1),(1,0.125,4),bits=64)
        g=sparse_gershgorin_clusters_dev(B);assert len(g)==2 and sum(t.algebraic_count for t in g)==2 and all(not t.verification_certified for t in g)
        q=verify_sparse_nonnormal_residual_dev(B,[1,0],1);assert q.singular_value_upper==0 and not q.eigenvalue_distance_certified
        J=RealIntervalCSR((0,1,1),(1,),(1000,),bits=64)
        # Near Jordan block: small residual, eigenvalue distance = 1/10.
        q=verify_sparse_nonnormal_residual_dev(J,[1,0.0001],0.1);assert q.singular_value_upper<0.001
        print('stage46 deferred fixture PASS')
if __name__=='__main__':main()
