"""Deferred source-development fixtures. Do not run before test authorization."""
import os
from dataclasses import replace
import numpy as np
import pytest
from certified_intervals import DistributedSparseFrontierDEV

@pytest.fixture(params=['cpu','gpu'])
def bc(request):
    backend=request.param
    if backend=='gpu' and os.getenv('CBI_TEST_GPU')!='1':pytest.skip('explicit GPU campaign only')
    comm=None
    if os.getenv('CBI_TEST_MPI')=='1':
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    device=int(os.environ['CBI_GPU_DEVICE']) if backend=='gpu' and 'CBI_GPU_DEVICE' in os.environ else None
    return backend,comm,device

def graph(n,arcs,bc):
    backend,comm,device=bc;p=1 if comm is None else comm.Get_size();r=0 if comm is None else comm.Get_rank()
    if p>n:pytest.skip('nonempty shards required')
    q,m=divmod(n,p);a=r*q+min(r,m);b=(r+1)*q+min(r+1,m)
    ptr=[0];cols=[];w=[]
    for v in range(a,b):
        for u,z,c in sorted(arcs):
            if z==v:cols.append(u);w.append(c)
        ptr.append(len(cols))
    return DistributedSparseFrontierDEV(n,ptr,cols,w,comm=comm,backend=backend,gpu_device=device)


def test_frontier_delta(bc):
    g=graph(8,[(0,1,0),(1,0,0),(0,2,10),(1,2,1),(2,3,1),(1,3,9),(3,4,20),(4,5,0),(2,5,40),(6,7,0)],bc)
    for delta in (1,2,4,64):
        a=g.frontier_delta_stepping(0,delta=delta);ref=g.shortest_paths(0)
        assert a.converged and ref.converged
        np.testing.assert_array_equal(a.local_values,ref.local_values)
        np.testing.assert_array_equal(a.local_hops,ref.local_hops)
        assert g.verify_shortest_paths(0,a.local_values,a.local_hops)
    assert not g.frontier_delta_stepping(0,max_relaxations=0).converged

def test_exact_large_weights(bc):
    # Distances above 2**52 and odd low bits; signed/unsigned promotion must not occur.
    w=2**52+1;g=graph(4,[(0,1,w),(1,2,1)],bc)
    a=g.frontier_delta_stepping(0,delta=w);assert a.converged
    np.testing.assert_array_equal(a.local_values,np.array([0,w,w+1,2**63-1],dtype=np.int64)[g.start:g.stop])
    assert g.verify_shortest_paths(0,a.local_values,a.local_hops)

def test_degree_triangles(bc):
    # High-degree minimum-ID hub: original ID orientation gives excess wedges.
    g=graph(10,[(0,i,0) for i in range(1,9)]+[(1,2,1),(2,1,-1),(3,3,0)],bc)
    a=g.degree_triangle_count(batch_wedges=1,max_wedges=2)
    assert a.triangles==1 and a.wedges==30 and a.transitivity==__import__('fractions').Fraction(1,10)
    assert g.verify_triangle_count(a,batch_wedges=2)
    assert not g.verify_triangle_count(replace(a,triangles=2))
    with pytest.raises(ValueError):g.degree_triangle_count(max_wedges=0)

def test_empty_triangles(bc):
    g=graph(4,[(0,0,0)],bc);a=g.degree_triangle_count(max_wedges=0)
    assert a.triangles==a.wedges==0 and a.transitivity is None
    assert g.verify_triangle_count(a,max_wedges=0)
