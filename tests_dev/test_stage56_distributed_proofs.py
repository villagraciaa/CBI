"""Deferred proof fixtures. Execute only after authorization."""
import os
from fractions import Fraction
import pytest
from certified_intervals import (Interval,RealIntervalCSR,RealRectangularIntervalCSR,
    solve_distributed_gram_dev,distributed_sparse_krawczyk_dev,solve_sparse_least_squares_dev)


def matrices(bits):
    A=RealRectangularIntervalCSR((0,2,3,4),(0,1,1,0),(2,1,3,2),2,bits)
    J=RealIntervalCSR((0,2,4),(0,1,0,1),(1,2,3,4),bits)
    R=RealIntervalCSR((0,2,4),(0,1,0,1),(-2,1,Fraction(3,2),Fraction(-1,2)),bits)
    X=tuple(Interval.bounds(-1,1,bits) for _ in range(2))
    return A,J,R,X

@pytest.mark.parametrize('bits',[32,128,256])
def test_gram(bits):
    A,_,_,_=matrices(bits); b=(5,3,4); x=(2,1)
    ref=solve_sparse_least_squares_dev(A,b,candidate=x)
    y=solve_distributed_gram_dev(A,b,candidate=x)
    assert y.enclosure==ref.enclosure and not y.verification_certified
    if os.environ.get('CBI_TEST_CUDA')=='1':
        g=solve_distributed_gram_dev(A,b,candidate=x,backend='gpu')
        assert all(a.lo<=v.lo<=v.hi<=a.hi for a,v in zip(g.enclosure,ref.enclosure))

@pytest.mark.parametrize('bits',[32,128,256])
def test_krawczyk(bits):
    _,J,R,X=matrices(bits); F=(0,0)
    y=distributed_sparse_krawczyk_dev(R,J,F,X)
    assert y.contraction_upper==0 and y.strict_inclusion and y.contraction_below_one
    assert y.image==(Interval.point(0,bits),)*2 and not y.unique and not y.verification_certified
    with pytest.raises(MemoryError): distributed_sparse_krawczyk_dev(R,J,F,X,max_row_products=1)
    if os.environ.get('CBI_TEST_CUDA')=='1':
        g=distributed_sparse_krawczyk_dev(R,J,F,X,backend='gpu')
        assert g.image==y.image and not g.verification_certified


def test_inconclusive():
    A=RealRectangularIntervalCSR((0,2,4),(0,1,0,1),(1,1,1,1),2,32)
    assert solve_distributed_gram_dev(A,(1,1),candidate=(0,0)).enclosure is None
    _,J,R,X=matrices(32)
    assert not distributed_sparse_krawczyk_dev(R,J,(10,10),X).strict_inclusion

@pytest.mark.skipif(os.environ.get('CBI_TEST_MPI')!='1',reason='deferred MPI fixture')
def test_mpi():
    from mpi4py import MPI
    c=MPI.COMM_WORLD; r=c.Get_rank(); A,J,R,X=matrices(128)
    mode='gpu' if os.environ.get('CBI_TEST_CUDA')=='1' else 'cpu'
    out=solve_distributed_gram_dev(A if r==0 else None,(5,3,4) if r==0 else None,candidate=(2,1) if r==0 else None,backend=mode,comm=c)
    k=distributed_sparse_krawczyk_dev(R if r==0 else None,J if r==0 else None,(0,0) if r==0 else None,X if r==0 else None,backend=mode,comm=c)
    if r==0:
        assert out.enclosure is not None and not out.verification_certified
        assert k.strict_inclusion and k.contraction_below_one and not k.unique
    else: assert out is None and k is None
