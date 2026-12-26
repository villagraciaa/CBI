"""Authored fixtures; not executed before explicit certification authorization."""
import os
from fractions import Fraction as F
import pytest
from certified_intervals import (Interval, RealIntervalCSR, integrate_imex_dev,
                                 verify_nonlinear_trajectory_dev)


def _run(backend='cpu',comm=None):
    rank=0 if comm is None else comm.Get_rank()
    def stiff(t,u,a,b):return -10*u[a:b]
    def slow(t,u,a,b):return -u[a:b]**3
    def jvp(t,u,v,a,b):return -10*v[a:b]
    r=integrate_imex_dev(stiff,slow,[1.,.5] if rank==0 else None,t1=.01,
        implicit_jvp_rows=jvp,backend=backend,comm=comm,initial_step=.005,max_step=.01,
        atol=1e-8,rtol=1e-5)
    if rank==0:
        import math
        assert r.completed and not r.verification_certified
        for x0,y in zip([1.,.5],r.candidate):
            exact=x0*math.exp(-.1)/math.sqrt(1+x0*x0*(1-math.exp(-.2))/10)
            assert abs(y-exact)<.002
    else:assert r is None


def test_cpu():_run()


@pytest.mark.skipif(os.environ.get('CBI_TEST_CUDA')!='1',reason='explicit CUDA gate')
def test_gpu():_run('gpu')


@pytest.mark.skipif(os.environ.get('CBI_TEST_MPI')!='1',reason='explicit MPI gate')
def test_mpi():
    from mpi4py import MPI
    _run('cpu',MPI.COMM_WORLD)


def test_defect_and_rejection():
    bits=128
    def field(T,X):return (-X[0]*X[0]*X[0],)
    def jac(T,X):return RealIntervalCSR((0,1),(0,),(-3*X[0]*X[0],),bits)
    # Exact stationary trajectory is a nontrivial uncertain initial box.
    r=verify_nonlinear_trajectory_dev(field,jac,[Interval.bounds('-0.001','0.001',bits)],[(0,[0]),(F(1,10),[0])],tube_radius='0.1')
    assert r.completed and r.error_upper>=F(1,1000) and not r.verification_certified
    assert r.enclosure[0].lower<=0<=r.enclosure[0].upper
    r=verify_nonlinear_trajectory_dev(field,jac,[1],[(0,[1]),(1,[1])],tube_radius='0.01')
    assert not r.completed and r.time_reached==0


def test_nonautonomous_weighted():
    bits=128
    def field(T,X):return (Interval.point(1,bits),Interval.point(2,bits))
    def jac(T,X):return RealIntervalCSR((0,0,0),(),(),bits)
    r=verify_nonlinear_trajectory_dev(field,jac,[0,0],[(0,[0,0]),(1,[1,2])],weights=[1,2])
    assert r.completed and r.error_upper==0
    assert r.enclosure[0].lower==1 and r.enclosure[1].upper==2
