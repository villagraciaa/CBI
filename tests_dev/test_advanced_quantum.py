"""Deferred Stage71I fixtures; execute only in authorized certification campaign."""
import os
from fractions import Fraction as Q
import numpy as np
import pytest
from certified_intervals import (
    DistributedSplitQuantumDEV, SpinChainHamiltonianDEV, RadialHydrogenHamiltonianDEV,
    hydrogenic_radial_dev, hydrogenic_energy_dev, verify_sparse_quantum_cn_dev,
    KrausLindbladDEV, kraus_completeness_bound_dev, Matrix, RealIntervalCSR,
)


def test_split_plane_wave():
    shape=(8,6,4);d=(.5,.75,1.);h=.03
    v=np.zeros(shape);x=np.exp(2j*np.pi*np.arange(shape[0])/shape[0])[:,None,None]*np.ones(shape)
    p=DistributedSplitQuantumDEV(v,shape,spacing=d,step=h)
    assert np.max(abs(p.step(x)-np.exp(-1j*h*(2*np.pi/(shape[0]*d[0]))**2/2)*x))<1e-12
    with pytest.raises(ValueError):DistributedSplitQuantumDEV(v,shape,spacing=d,step=h,max_workspace_bytes=1)


def test_spin_and_radial():
    x=np.arange(8,dtype=float)+1j*np.arange(8)[::-1]
    op=SpinChainHamiltonianDEV(3,coupling=.5,field=.2)
    ref=np.zeros_like(x)
    for i in range(8):
        z=[1-2*((i>>b)&1) for b in range(3)]
        ref[i]=-.5*(z[0]*z[1]+z[1]*z[2])*x[i]-.2*sum(x[i^(1<<b)] for b in range(3))
    assert np.max(abs(op(x)-ref))<1e-13
    H=hydrogenic_radial_dev(8,'0.5',angular_momentum=1);op=RadialHydrogenHamiltonianDEV(8,.5,angular_momentum=1)
    ref=np.array([sum(float(H.data[j].lower)*x[H.indices[j]] for j in H.row(i)) for i in range(H.n)])
    assert np.max(abs(op(x)-ref))<1e-12
    assert hydrogenic_energy_dev(1).contains(Q(-1,2))


def test_sparse_cn_and_kraus():
    H=RealIntervalCSR((0,1),(0,),(1,),128);h=Q(1,16);y=complex(1-1j*float(h)/2)/(1+1j*float(h)/2)
    p=verify_sparse_quantum_cn_dev(H,[1],[y],step=h)
    assert p.discrete_error_upper<Q(1,10**14) and p.time_error_upper==h**3/12
    assert not p.verification_certified
    k=KrausLindbladDEV(np.zeros((2,2)),[np.array([[0,1],[0,0]])],step=.25)
    r=k.step(np.diag([0.,1.]));assert np.max(abs(r-np.diag([.25,.75])))<1e-13
    assert kraus_completeness_bound_dev([Matrix.identity(2)])==0
    with pytest.raises(ValueError):KrausLindbladDEV(np.zeros((2,2)),[np.eye(2)],step=1)


@pytest.mark.skipif(os.environ.get('CBI_TEST_CUDA')!='1',reason='deferred GPU')
def test_gpu_parity():
    import cupy as cp
    shape=(8,6);v=np.arange(48).reshape(shape)*.01;x=np.exp(1j*v)
    a=DistributedSplitQuantumDEV(v,shape,spacing=(.5,.5),step=.03)
    b=DistributedSplitQuantumDEV(v,shape,spacing=(.5,.5),step=.03,backend='gpu')
    assert np.max(abs(a.step(x)-cp.asnumpy(b.step(x))))<1e-12
    a=SpinChainHamiltonianDEV(4);b=SpinChainHamiltonianDEV(4,backend='gpu');x=np.arange(16,dtype=float)
    assert np.max(abs(a(x)-cp.asnumpy(b(x))))<1e-12


@pytest.mark.skipif(os.environ.get('CBI_TEST_MPI')!='1',reason='deferred MPI')
def test_mpi_parity():
    from mpi4py import MPI
    c=MPI.COMM_WORLD;r=c.rank;p=c.size
    if p!=2:pytest.skip('fixture requires two ranks')
    shape=(8,6);v=np.arange(48).reshape(shape)*.01;x=np.exp(1j*v);sl=slice(4*r,4*(r+1))
    a=DistributedSplitQuantumDEV(v,shape,spacing=(.5,.5),step=.03)
    b=DistributedSplitQuantumDEV(v[sl],shape,spacing=(.5,.5),step=.03,comm=c)
    assert np.max(abs(a.step(x)[sl]-b.step(x[sl])))<1e-12
    x=np.arange(16,dtype=float)+1j;sl=slice(8*r,8*(r+1));a=SpinChainHamiltonianDEV(4);b=SpinChainHamiltonianDEV(4,comm=c)
    assert np.max(abs(a(x)[sl]-b(x[sl])))<1e-12
    a=RadialHydrogenHamiltonianDEV(16,.25);b=RadialHydrogenHamiltonianDEV(16,.25,comm=c)
    assert np.max(abs(a(x)[sl]-b(x[sl])))<1e-12
