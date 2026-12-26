"""Deferred source-development fixtures. Do not run before test authorization."""
import os
from dataclasses import replace
import numpy as np
import pytest
from certified_intervals import DistributedConnectivityDEV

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
    return DistributedConnectivityDEV(n,ptr,cols,w,comm=comm,backend=backend,gpu_device=device)


def test_hook_components(bc):
    arcs=[(i,i+1,(-1)**i) for i in range(16)]+[(17,18,0),(18,19,-2),(19,17,1)]
    g=graph(21,arcs,bc);a=g.contracted_components()
    assert a.converged
    np.testing.assert_array_equal(a.local_labels,np.array([0]*17+[17]*3+[20])[g.start:g.stop])
    assert g.verify_contracted_components(a.local_labels)
    ref=g.weak_components();assert ref.converged
    np.testing.assert_array_equal(ref.local_values,a.local_labels)
    assert not g.contracted_components(max_rounds=0).converged
    bad=a.local_labels.copy()
    if g.start<=1<g.stop:bad[1-g.start]=1
    assert not g.verify_contracted_components(bad)

def test_scc_trim(bc):
    g=graph(9,[(0,1,0),(1,2,1),(2,0,-1),(2,3,0),(3,4,1),(4,3,1),(4,5,1),(5,6,0),(6,6,1)],bc)
    a=g.frontier_strong_components();assert a.converged
    np.testing.assert_array_equal(a.local_labels,np.array([0,0,0,3,3,5,6,7,8])[g.start:g.stop])
    assert g.verify_strong_components(a.local_labels)
    assert not g.frontier_strong_components(max_rounds=0).converged

def test_boruvka_hooks(bc):
    g=graph(7,[(0,1,-2),(1,0,-2),(1,2,0),(0,2,3),(2,3,-1),(3,4,2),(4,2,4),(5,6,0)],bc)
    a=g.boruvka_hook_forest();ref=g.minimum_spanning_forest()
    assert a.converged and ref.converged and a.total_weight==ref.total_weight==-1
    np.testing.assert_array_equal(a.local_labels,ref.local_labels)
    np.testing.assert_array_equal(a.local_selected,ref.local_selected)
    assert g.verify_minimum_spanning_forest(a.local_labels,a.local_selected,a.total_weight)
    assert not g.boruvka_hook_forest(max_sweeps=0).converged

def test_cuts(bc):
    # Triangle 0-1-2, tail 2-3-4, reciprocal 3-2, loop 4, isolated 5.
    g=graph(6,[(0,1,0),(1,2,-2),(2,0,1),(2,3,1),(3,2,0),(3,4,1),(4,4,0)],bc)
    a=g.cut_metrics();assert a.converged
    np.testing.assert_array_equal(a.local_articulation,np.array([0,0,1,1,0,0])[g.start:g.stop])
    expected={(2,3),(3,4)}
    for i in range(g.local_n):
        for j in range(a.local_bridge_indptr[i],a.local_bridge_indptr[i+1]):
            assert a.local_bridges[j]==int((i+g.start,int(a.local_bridge_neighbors[j])) in expected)
    assert g.verify_cut_metrics(a)
    bad=a.local_articulation.copy()
    if g.start<=2<g.stop:bad[2-g.start]=0
    assert not g.verify_cut_metrics(replace(a,local_articulation=bad))
    assert not g.cut_metrics(max_rounds=0).converged

def test_empty_cuts(bc):
    g=graph(4,[(0,0,0)],bc);a=g.cut_metrics(max_rounds=0)
    assert a.converged and not len(a.local_bridges) and not np.any(a.local_articulation)
    assert g.verify_cut_metrics(a,max_rounds=0)
