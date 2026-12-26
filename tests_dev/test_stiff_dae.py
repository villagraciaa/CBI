"""Deferred runtime fixtures. Not executed during Stage53 development."""
import argparse
from fractions import Fraction
import numpy as np
from certified_intervals import Interval, RealIntervalCSR, integrate_implicit_dae_dev, verify_dissipative_linear_trajectory_dev


def main():
    p=argparse.ArgumentParser();p.add_argument('--mpi',action='store_true');p.add_argument('--gpu',action='store_true');args=p.parse_args()
    comm=None
    if args.mpi:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    rank=0 if comm is None else comm.Get_rank();xp=np
    if args.gpu:
        import cupy as xp
        assert xp.cuda.runtime.getDeviceCount()==1
    # x'=-1000(x-z), 0=z-x/2. Exact solution x=exp(-500t), z=x/2.
    mat=xp.asarray([[-1000.,1000.],[-.5,1.]])
    def f(t,x,a,b): return mat[a:b]@x
    def j(t,x,v,a,b):return mat[a:b]@v
    for method in ('be','sdirk2'):
        r=integrate_implicit_dae_dev(f,[1.,.5] if rank==0 else None,
            differential=[True,False] if rank==0 else None,jvp_rows=j,t1=.002,
            method=method,initial_step=.001,max_step=.002,rtol=1e-6,atol=1e-9,
            comm=comm,backend='gpu' if args.gpu else 'cpu')
        ok=True if rank else r.completed and not r.verification_certified and abs(r.candidate[1]-.5*r.candidate[0])<1e-9 and abs(r.candidate[0]-np.exp(-1))<.002
        assert ok if comm is None else all(comm.allgather(ok))
    # Constant solution and a known nonzero defect, independent of candidate.
    A=RealIntervalCSR((0,1),(0,),(-1000,),128)
    r=verify_dissipative_linear_trajectory_dev(A,(1,),[(0,(1,)),(Fraction(1,1000),(1,))])
    assert r.error_upper==1 and r.enclosure[0].lower<=0 and r.enclosure[0].upper>=2
    A=RealIntervalCSR((0,0),(),(),128)
    r=verify_dissipative_linear_trajectory_dev(A,(Interval.bounds(0,2),),[(0,(1,)),(1,(1,))])
    assert r.error_upper==1 and r.enclosure[0]==Interval.bounds(0,2)
    A=RealIntervalCSR((0,1),(0,),(1,),128)
    assert verify_dissipative_linear_trajectory_dev(A,(1,),[(0,(1,)),(1,(2,))]).enclosure is None
    try:
        integrate_implicit_dae_dev(f,[1.,0.] if rank==0 else None,differential=[True,False] if rank==0 else None,comm=comm,backend='gpu' if args.gpu else 'cpu')
    except ValueError: pass
    else: raise AssertionError('inconsistent initial constraint accepted')

if __name__=='__main__':main()
