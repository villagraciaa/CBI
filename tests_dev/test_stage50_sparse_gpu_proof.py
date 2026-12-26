"""Deferred GPU oracle tests. Do not treat syntax checks as execution."""
import random
import pytest
from certified_intervals import (Interval, RealIntervalCSR, gpu_interval_csr_matvec_dev,
                                 solve_sparse_linear_gpu_dev)
from certified_intervals.gpu_exact import exact_gpu_dev_available
pytestmark=pytest.mark.skipif(not exact_gpu_dev_available(),reason='requires CUDA')


def oracle(A,x):
    S=1<<A.bits; result=[]
    for i in range(A.n):
        lo=hi=0
        for k in A.row(i):
            a,v=A.data[k],x[A.indices[k]]
            products=[q*p for q in (a.lo,a.hi) for p in (v.lo,v.hi)]
            lo+=min(products);hi+=max(products)
        result.append(Interval(lo//S,-((-hi)//S),A.bits))
    return result


@pytest.mark.parametrize('bits',[32,128,256])
def test_signed_sparse_oracle(bits):
    rng=random.Random(5001+bits); n=33; ptr=[0]; cols=[]; data=[]; S=1<<bits
    for i in range(n):
        for j in sorted(rng.sample(range(n),i%8)):
            lo=rng.randint(-S*5,S*5); hi=lo+rng.randint(0,S)
            cols.append(j);data.append(Interval(lo,hi,bits))
        ptr.append(len(cols))
    A=RealIntervalCSR(ptr,cols,data,bits)
    x=tuple(Interval(q,q+rng.randint(0,S),bits) for q in (rng.randint(-2*S,2*S) for _ in range(n)))
    got=gpu_interval_csr_matvec_dev(A,x,max_device_payload_bytes=4000)
    assert got.batches>1 and got.peak_device_payload_bytes<=4000
    assert not got.verification_certified
    for y,z in zip(got.enclosure,oracle(A,x)):
        assert y.lo<=z.lo<=z.hi<=y.hi


def test_exact_single_round_and_empty_row():
    bits=128; S=1<<bits
    A=RealIntervalCSR((0,2,2),(0,1),(Interval(1,1,bits),Interval(1,1,bits)),bits)
    x=(Interval(S//2,S//2,bits),)*2
    got=gpu_interval_csr_matvec_dev(A,x)
    assert got.enclosure==tuple(oracle(A,x))
    assert got.enclosure[0]==Interval(1,1,bits)


def test_proof_flags_and_bounds():
    b=128; A=RealIntervalCSR((0,2,4),(0,1,0,1),(4,-1,-1,4),b)
    result=solve_sparse_linear_gpu_dev(A,(3,3),candidate=(1,1))
    assert result.status=='DEV_GPU_PROOF_PENDING'
    assert not result.verification_certified and not result.family_invertible and not result.unique
    assert all(q.lo<=1<<b<=q.hi for q in result.enclosure)
    B=RealIntervalCSR((0,1),(0,),(0,),b)
    assert solve_sparse_linear_gpu_dev(B,(1,),candidate=(0,)).enclosure is None


def test_fail_closed_cap_and_scaling():
    b=128; A=RealIntervalCSR((0,1),(0,),(1,),b)
    with pytest.raises(MemoryError): gpu_interval_csr_matvec_dev(A,(1,),max_device_payload_bytes=10)
    A=RealIntervalCSR((0,1),(0,),(1<<200,),b)
    with pytest.raises(OverflowError): gpu_interval_csr_matvec_dev(A,(1<<200,))
    A=RealIntervalCSR((0,1),(0,),(1,),300)
    with pytest.raises(ValueError): gpu_interval_csr_matvec_dev(A,(1,))
