"""Deferred CPU/GPU/MPI parity and independent certificate tests."""
import os
import numpy as np
import pytest
from certified_intervals import DistributedIntegerGraphDEV

@pytest.fixture(params=['cpu','gpu'])
def backend_comm(request):
    backend=request.param
    if backend=='gpu' and os.getenv('CBI_TEST_GPU')!='1':pytest.skip('explicit GPU campaign only')
    comm=None
    if os.getenv('CBI_TEST_MPI')=='1':
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    return backend,comm

def make(n,arcs,bc):
    backend,comm=bc;p=1 if comm is None else comm.Get_size();r=0 if comm is None else comm.Get_rank()
    if p>n:pytest.skip('nonempty shards required')
    q,m=divmod(n,p);lo=r*q+min(r,m);hi=(r+1)*q+min(r+1,m)
    ptr=[0];cols=[];w=[]
    for i in range(lo,hi):
        for a,b,c in sorted(arcs):
            if b==i:cols.append(a);w.append(c)
        ptr.append(len(cols))
    return DistributedIntegerGraphDEV(n,ptr,cols,w,comm=comm,backend=backend),lo,hi

def test_signed_shortest_and_weak(backend_comm):
    # Zero-weight cycle, signed edges, unreachable negative cycle, isolates.
    arcs=[(0,1,5),(0,2,9),(1,2,-3),(2,3,0),(3,2,0),(3,4,2),(5,6,-2),(6,5,1)]
    g,lo,hi=make(8,arcs,backend_comm);r=g.shortest_paths(0);assert r.converged
    d=np.array([0,5,2,2,4,g.unreachable_distance,g.unreachable_distance,g.unreachable_distance],dtype=np.int64)
    h=np.array([0,1,2,3,4,8,8,8]);np.testing.assert_array_equal(r.local_values,d[lo:hi]);np.testing.assert_array_equal(r.local_hops,h[lo:hi]);assert g.verify_shortest_paths(0,r.local_values,r.local_hops)
    h[3]=2;assert not g.verify_shortest_paths(0,d[lo:hi],h[lo:hi]);assert not g.verify_negative_cycle(0)
    r=g.shortest_paths(5);assert not r.converged and 'NEGATIVE_CYCLE' in r.status;assert g.verify_negative_cycle(5)
    assert not g.shortest_paths(0,max_steps=0).converged
    r=g.weak_components();assert r.converged;labels=np.array([0,0,0,0,0,5,5,7]);np.testing.assert_array_equal(r.local_values,labels[lo:hi]);assert g.verify_weak_components(r.local_values,r.local_hops)
    labels[7]=0;bad_h=np.array([0,1,1,2,3,0,1,1]);assert not g.verify_weak_components(labels[lo:hi],bad_h[lo:hi])

def test_large_exact_signed_and_empty(backend_comm):
    n=4;big=2**52-1;g,lo,hi=make(n,[(0,1,big),(1,2,-big),(2,3,1)],backend_comm)
    r=g.shortest_paths(0);assert r.converged;np.testing.assert_array_equal(r.local_values,np.array([0,big,0,1],np.int64)[lo:hi]);assert g.verify_shortest_paths(0,r.local_values,r.local_hops)
    g,lo,hi=make(n,[],backend_comm);r=g.weak_components();assert r.converged;np.testing.assert_array_equal(r.local_values,np.arange(lo,hi));assert g.verify_weak_components(r.local_values,r.local_hops)
    r=g.shortest_paths(0);assert r.converged;assert g.verify_shortest_paths(0,r.local_values,r.local_hops)

def test_negative_self_loop(backend_comm):
    g,lo,hi=make(4,[(0,0,-1)],backend_comm);r=g.shortest_paths(0);assert 'NEGATIVE_CYCLE' in r.status;assert g.verify_negative_cycle(0)
