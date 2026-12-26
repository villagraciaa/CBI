"""Deferred tests. Do not run until numerical runtime authorization."""
import os
from fractions import Fraction as Q
import pytest
from certified_intervals import (Interval,GraphCSRDEV,NetworkSparseDEV,
    logistic_fixed_points_dev,logistic_interval_dev,logistic_batch_dev,
    chaotic_flow_batch_dev,cellular_automaton_dev,network_diffusion_dev,
    verify_network_diffusion_step_dev,network_kuramoto_dev,network_site_percolation_dev)


def graph(n,edges):return GraphCSRDEV(n,edges,edge_count=len(edges),directed=False)


def test_logistic_exact():
    r=logistic_fixed_points_dev(3)
    assert r.points==(Q(0),Q(2,3)) and r.multipliers==(Q(3),Q(-1))
    assert r.stability[-1]=='NONHYPERBOLIC'
    x=logistic_interval_dev(Interval.bounds(Q(1,4),Q(3,4)),4)
    assert x.lower==Q(3,4) and x.upper==1
    y=logistic_interval_dev(Q(1,2),4,steps=2)
    assert y.lower==y.upper==0
    with pytest.raises(ValueError):logistic_interval_dev(2,4)


def test_diffusion_exact_and_percolation():
    g=graph(3,[(0,1),(1,2)])
    b=verify_network_diffusion_step_dev(g,[1,0,0],[.75,.25,0],step=.25)
    assert b.residual_linf==b.mass_drift==0
    b=verify_network_diffusion_step_dev(g,[1,0,0],[.5,.5,0],step=.25,initial_error=.125)
    assert b.residual_linf==Q(1,4) and b.endpoint_error_upper==Q(3,8)
    with pytest.raises(ValueError):verify_network_diffusion_step_dev(g,[1,0,0],[1,0,0],step=1)
    assert network_site_percolation_dev(g,[1,0,1])==(2,2,1)
    assert network_site_percolation_dev(g,[1,1,1])==(3,1,3)
    assert network_site_percolation_dev(g,[0,0,0])==(0,0,0)


@pytest.mark.parametrize('backend',['cpu','gpu'])
def test_candidates(backend):
    np=pytest.importorskip('numpy')
    if backend=='gpu':
        if os.getenv('CBI_TEST_CUDA')!='1':pytest.skip('GPU deferred')
        pytest.importorskip('cupy')
    else:pytest.importorskip('scipy')
    kw=dict(backend=backend)
    r=logistic_batch_dev(np.array([.5,0.]),np.array([4.,2.]),steps=2,burnin=0,**kw)
    assert np.array_equal(r.final,[0.,0.]);assert np.isneginf(r.exponent[0]);assert abs(r.exponent[1]-np.log(2))<1e-12
    c=cellular_automaton_dev(np.array([[0,1,0,0,0]]),90,**kw)
    assert np.array_equal(c,[[1,0,1,0,0]])
    c=cellular_automaton_dev(np.array([[0,1,0,0,0]]),204,steps=10,**kw)
    assert np.array_equal(c,[[0,1,0,0,0]])
    f=chaotic_flow_batch_dev(np.zeros((2,3)),parameters=(0,0,0),steps=10,burnin=0,**kw)
    assert np.all(f.final==0) and np.allclose(f.exponent,0)
    g=graph(3,[(0,1),(1,2)]);op=NetworkSparseDEV(g,**kw)
    x=network_diffusion_dev(op,np.array([1.,0,0]),step=.25)
    assert np.array_equal(x,[.75,.25,0.])
    y=network_kuramoto_dev(op,np.zeros(3),np.ones(3),step=.1,steps=10)
    assert np.allclose(y.phase,1.) and abs(y.order_parameter-1)<1e-12
    with pytest.raises(MemoryError):logistic_batch_dev(np.zeros(10),np.ones(10),max_workspace_bytes=1)


def test_independent_complex_mpi():
    if os.getenv('CBI_TEST_MPI')!='1':pytest.skip('MPI deferred')
    from mpi4py import MPI
    from certified_intervals import stream_physics_batch_dev
    comm=MPI.COMM_WORLD;done=[]
    def compute(sl,xp):
        n=sl.stop-sl.start
        return logistic_batch_dev(xp.zeros(n),xp.full(n,2.),steps=4,burnin=0)
    def consume(sl,r):
        assert all(r.final==0);done.extend(range(sl.start,sl.stop))
    rec=stream_physics_batch_dev(11,256,compute,consume,comm=comm,max_chunk_items=2)
    assert rec.processed_local==len(done)
    assert sorted(i for ids in comm.allgather(done) for i in ids)==list(range(11))
