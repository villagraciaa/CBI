"""Deferred CPU and MPI/CUDA tests. Do not execute during code-only stage.
Run as script, optionally --mpi and/or --gpu, one visible GPU per rank.
"""
import argparse
from certified_intervals import Interval, RealIntervalCSR, solve_newton_krylov_dev


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--mpi',action='store_true'); parser.add_argument('--gpu',action='store_true'); args=parser.parse_args()
    if args.mpi:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    else: comm=None
    rank=0 if comm is None else comm.Get_rank()
    def f(x,a,b): return x[a:b]**2-2
    def j(x,v,a,b): return 2*x[a:b]*v[a:b]
    def fi(x): return tuple(a*a-2 for a in x)
    def ji(x):
        n=len(x); return RealIntervalCSR(tuple(range(n+1)),tuple(range(n)),tuple(2*a for a in x),x[0].bits)
    def check(ok):
        if comm is not None: ok=comm.bcast(ok if rank==0 else None,root=0)
        assert ok
    for analytic in (True,False):
        for n in (1,9):
            r=solve_newton_krylov_dev(f,[1.5]*n if rank==0 else None,jvp_rows=j if analytic else None,comm=comm,candidate_backend='gpu' if args.gpu else 'cpu',max_basis_bytes=8*n*3,restart=24,interval_func=fi,interval_jacobian=ji,proof_radius='0.00001')
            check(rank!=0 or (r.converged and r.residual_norm<1e-9 and r.restart<=2 and r.proof.enclosure is not None and r.proof_box is not None and not r.verification_certified and not r.unique))
    r=solve_newton_krylov_dev(f,[1.5] if rank==0 else None,comm=comm,candidate_backend='gpu' if args.gpu else 'cpu',max_evaluations=1)
    check(rank!=0 or (not r.converged and r.status=='DEV_EVALUATION_LIMIT'))
    # Callback exception: root raises; peers exit command loop without deadlock.
    def bad(x,a,b): raise ValueError('deliberate callback failure')
    try:
        solve_newton_krylov_dev(bad,[1.] if rank==0 else None,comm=comm,candidate_backend='gpu' if args.gpu else 'cpu')
    except RuntimeError:
        caught=True
    else: caught=False
    check(caught if rank==0 else True)
    if rank==0: print('stage43 deferred runtime test PASS')

if __name__=='__main__': main()
