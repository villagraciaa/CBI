"""Deferred CPU/GPU/MPI candidate fixtures. Not executed in development."""
import sys
import numpy as np
from certified_intervals import solve_electronic_eigen_dev

def main():
    comm=None
    if '--mpi' in sys.argv:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    rank=0 if comm is None else comm.Get_rank(); size=1 if comm is None else comm.Get_size()
    backend='gpu' if '--gpu' in sys.argv else 'cpu'; xp=np
    if backend=='gpu':
        import cupy as xp
    n=max(12,2*size); ids=np.array_split(np.arange(n),size)[rank]
    s=1+np.arange(n)/n; H=np.diag(s*np.arange(1,n+1.)); H+=.05*(np.eye(n,k=1)+np.eye(n,k=-1))
    T=H/np.sqrt(s[:,None]*s[None,:]); exact=np.linalg.eigvalsh(T)[:2]
    def action(z):
        host=z if xp is np else xp.asnumpy(z)
        full=host if comm is None else np.concatenate(comm.allgather(host),axis=0)
        return xp.asarray(H[ids]@full)
    def overlap(z): return xp.asarray(s[ids,None])*z
    x0=np.random.default_rng(59).normal(size=(n,2))[ids]+0j
    for method in ('davidson','jacobi_davidson','rmm_diis'):
        r=solve_electronic_eigen_dev(action,overlap,x0,H.diagonal()[ids],s_diagonal=s[ids],k=2,method=method,backend=backend,comm=comm,max_basis=min(n,10),maxiter=500,rtol=1e-8)
        assert r.converged and not r.verification_certified, (method,r.residual_norms)
        assert np.max(abs(r.values-exact))<1e-6
if __name__=='__main__': main()
