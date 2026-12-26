"""Deferred fixtures. No execution until authorized. GPU requires CuPy/CUDA."""
from fractions import Fraction
from itertools import product
import os
import pytest
from certified_intervals import (ComplexBall, ComplexIntervalCSR,
    complex_interval_csr_matvec_dev, solve_complex_sparse_linear_dev)


def oracle(A,x):
    # Independent rational corner enumeration (no shared integer kernel).
    result=[]
    for i in range(A.n):
        lower=[Fraction(0),Fraction(0)];upper=lower.copy()
        for k in range(A.indptr[i],A.indptr[i+1]):
            a,v=A.data[k],x[A.indices[k]]
            corners=[(ar*vr-ai*vi,ar*vi+ai*vr) for ar,ai,vr,vi in product(
                (a.real.lower,a.real.upper),(a.imag.lower,a.imag.upper),
                (v.real.lower,v.real.upper),(v.imag.lower,v.imag.upper))]
            for j in range(2):lower[j]+=min(q[j] for q in corners);upper[j]+=max(q[j] for q in corners)
        result.append(ComplexBall.bounds(lower[0],upper[0],lower[1],upper[1],A.bits))
    return tuple(result)


def contains(box,ref):
    return all(a.lo<=b.lo<=b.hi<=a.hi for a,b in ((box.real,ref.real),(box.imag,ref.imag)))


@pytest.mark.parametrize('bits',[32,128,256])
def test_product(bits):
    z=lambda a,b,c,d:ComplexBall.bounds(a,b,c,d,bits)
    A=ComplexIntervalCSR((0,2,2,3),(0,2,1),(z(-3,2,-1,4),z(1,2,-2,-1),z(-2,-2,1,1)),bits)
    x=(z(-1,1,2,3),z(2,2,-4,-4),z(0,1,-1,0));ref=oracle(A,x)
    result=complex_interval_csr_matvec_dev(A,x)
    assert result.enclosure==ref and not result.verification_certified
    if os.environ.get('CBI_TEST_CUDA')=='1':
        result=complex_interval_csr_matvec_dev(A,x,backend='gpu',max_device_payload_bytes=1200)
        assert all(contains(a,b) for a,b in zip(result.enclosure,ref))
        assert result.peak_device_payload_bytes<=1200 and not result.verification_certified
        with pytest.raises(MemoryError):complex_interval_csr_matvec_dev(A,x,backend='gpu',max_device_payload_bytes=16)


def test_dominance():
    A=ComplexIntervalCSR((0,2,4),(0,1,0,1),(5+1j,1j,1+0j,4-1j))
    x=(ComplexBall.point(1,2),ComplexBall.point(-2,1));b=oracle(A,x)
    result=solve_complex_sparse_linear_dev(A,b,candidate=x)
    assert result.bound==0 and result.enclosure==x and not result.verification_certified and not result.unique
    bad=ComplexIntervalCSR((0,1,2),(1,0),(1j,1j))
    assert solve_complex_sparse_linear_dev(bad,b,candidate=x).enclosure is None


def test_scaling_and_cancellation():
    if os.environ.get('CBI_TEST_CUDA')!='1':pytest.skip('deferred CUDA gate')
    A=ComplexIntervalCSR((0,2,2),(0,1),(2**90+0j,-2**90+0j),256)
    x=(ComplexBall.point(1,1,256),ComplexBall.point(1,1,256))
    ref=oracle(A,x);got=complex_interval_csr_matvec_dev(A,x,backend='gpu')
    assert all(contains(a,b) for a,b in zip(got.enclosure,ref))
    # Combined scales beyond contract must fail closed.
    B=ComplexIntervalCSR((0,1),(0,),(2**200,),256)
    with pytest.raises(OverflowError):complex_interval_csr_matvec_dev(B,(2**200,),backend='gpu')


def test_mpi():
    if os.environ.get('CBI_TEST_MPI')!='1':pytest.skip('deferred MPI gate')
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;rank=comm.Get_rank()
    A=ComplexIntervalCSR((0,1,1),(0,),(2+3j,)) if rank==0 else None
    x=(ComplexBall.point(1,1),ComplexBall.point(2,3)) if rank==0 else None
    mode='gpu' if os.environ.get('CBI_TEST_CUDA')=='1' else 'cpu'
    got=complex_interval_csr_matvec_dev(A,x,comm=comm,backend=mode)
    if rank==0:assert all(contains(a,b) for a,b in zip(got.enclosure,oracle(A,x)))
    else:assert got is None
