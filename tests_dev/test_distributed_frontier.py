"""Deferred source-development fixtures. Do not run before test authorization."""
import os
from fractions import Fraction
from dataclasses import replace
import numpy as np
import pytest
from certified_intervals import DistributedFrontierDEV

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
    return DistributedFrontierDEV(n,ptr,cols,w,comm=comm,backend=backend,gpu_device=device)

def test_directed_push(bc):
    arcs=[(0,0,0),(0,1,0),(0,2,-4),(1,3,1),(2,3,2),(3,4,7),(4,1,0),(5,6,1)]
    g=graph(7,arcs,bc);a=g.frontier_bfs(0);ref=g.g.bfs(0)
    assert a.converged and ref.converged
    np.testing.assert_array_equal(a.local_values,np.array([0,1,1,2,3,-1,-1])[g.start:g.stop])
    np.testing.assert_array_equal(a.local_values,ref.local_values)
    assert g.verify_frontier_bfs(0,a.local_values)
    invalid=a.local_values.copy()
    if g.start<=3<g.stop:invalid[3-g.start]=0
    assert not g.verify_frontier_bfs(0,invalid)
    assert not g.frontier_bfs(0,max_steps=0).converged

def test_long_chain(bc):
    g=graph(17,[(i,i+1,0) for i in range(16)],bc)
    a=g.frontier_bfs(0);assert a.converged and a.iterations==17
    np.testing.assert_array_equal(a.local_values,np.arange(g.start,g.stop))
    assert g.verify_frontier_bfs(0,a.local_values)
    assert not g.frontier_bfs(0,max_steps=16).converged

@pytest.mark.parametrize('batch',[1,2,3,8192])
def test_projection(bc,batch):
    # Simple projection is a triangle with one tail; reciprocal arcs, loops,
    # signed/zero weights and an isolated vertex must not affect the metric.
    g=graph(5,[(0,1,0),(1,0,1),(1,2,-3),(2,0,1),(2,3,0),(3,2,1),(2,2,7)],bc)
    a=g.triangle_count(batch_wedges=batch)
    assert (a.triangles,a.wedges,a.transitivity)==(1,5,Fraction(3,5))
    assert g.verify_triangle_count(a,batch_wedges=batch)
    assert not g.verify_triangle_count(replace(a,triangles=2),batch_wedges=batch)
    with pytest.raises(ValueError):g.triangle_count(max_wedges=0)

def test_complete(bc):
    n=8;g=graph(n,[(i,j,1) for i in range(n) for j in range(i+1,n)],bc)
    a=g.triangle_count(batch_wedges=5)
    assert (a.triangles,a.wedges,a.transitivity)==(56,168,Fraction(1))
    assert g.verify_triangle_count(a,batch_wedges=7)

def test_empty(bc):
    g=graph(4,[(0,0,0)],bc)
    a=g.triangle_count(max_wedges=0);assert (a.triangles,a.wedges,a.transitivity)==(0,0,None)
    assert g.verify_triangle_count(a,max_wedges=0)
    d=g.frontier_bfs(3);assert d.converged and g.verify_frontier_bfs(3,d.local_values)
