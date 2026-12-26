"""Deferred numerical fixtures: CPU, GPU, MPI, hybrid. Run only when authorized."""
import argparse
from fractions import Fraction
import numpy as np
from certified_intervals import (solve_block_schur_dev,verify_block_schur_dev,
    RealIntervalCSR,RealRectangularIntervalCSR)

def main():
    p=argparse.ArgumentParser();p.add_argument('--mpi',action='store_true');p.add_argument('--gpu',action='store_true');a=p.parse_args()
    comm=None;xp=np;rank=0
    if a.mpi:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD;rank=comm.Get_rank()
    if a.gpu:import cupy as xp
    # Block system [2 3; .1 2] has strict block-product dominance but not row dominance.
    x=xp.array([rank+1.]);y=xp.array([2.-rank]);f=2*x+3*y;g=.1*x+2*y
    for mode in ('full','reduced'):
        r=solve_block_schur_dev(lambda v:2*v,lambda v:3*v,lambda v:.1*v,lambda v:2*v,
            lambda v:v/2,f,g,solve_S=lambda v:v/1.85,mode=mode,backend='gpu' if a.gpu else 'cpu',comm=comm)
        assert r.converged and not r.verification_certified
        assert np.allclose(r.local_x,[rank+1.]) and np.allclose(r.local_y,[2.-rank])
    if rank==0:
        A=D=RealIntervalCSR((0,1),(0,),(2,),128)
        B=RealRectangularIntervalCSR((0,1),(0,),(3,),1,128)
        C=RealRectangularIntervalCSR((0,1),(0,),(Fraction(1,8),),1,128)
        r=verify_block_schur_dev(A,B,C,D,[8],[Fraction(33,8)],[1],[2])
        assert r.x_radius==r.y_radius==0 and r.coupling_product==Fraction(3,32)
        bad=verify_block_schur_dev(A,B,B,D,[8],[4],[0],[0])
        assert bad.x_enclosure is None and not bad.verification_certified
        r=verify_block_schur_dev(A,B,C,D,[8],[Fraction(33,8)],[0],[0]);assert r.x_radius>=1 and r.y_radius>=2
    # True full residual must fail when reduced mode uses a wrong inverse.
    r=solve_block_schur_dev(lambda v:2*v,lambda v:3*v,lambda v:.1*v,lambda v:2*v,
        lambda v:v,f,g,mode='reduced',backend='gpu' if a.gpu else 'cpu',comm=comm)
    assert not r.converged
if __name__=='__main__':main()
