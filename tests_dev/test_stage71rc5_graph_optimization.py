"""Deferred CPU/GPU/MPI parity, not executed at source development gate."""
import os
import numpy as np
import pytest
from certified_intervals import DistributedGraphOptimizationDEV

@pytest.fixture(params=['cpu','gpu'])
def bc(request):
    backend=request.param
    if backend=='gpu' and os.getenv('CBI_TEST_GPU')!='1': pytest.skip('explicit GPU campaign only')
    comm=None
    if os.getenv('CBI_TEST_MPI')=='1':
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    device=int(os.environ['CBI_GPU_DEVICE']) if backend=='gpu' and 'CBI_GPU_DEVICE' in os.environ else None
    return backend,comm,device

def make(n,arcs,bc):
    backend,comm,device=bc;p=1 if comm is None else comm.Get_size();r=0 if comm is None else comm.Get_rank()
    if p>n:pytest.skip('nonempty shards required')
    q,m=divmod(n,p);lo=r*q+min(r,m);hi=(r+1)*q+min(r+1,m)
    ptr=[0];cols=[];w=[]
    for i in range(lo,hi):
        for a,b,c in sorted(arcs):
            if b==i:cols.append(a);w.append(c)
        ptr.append(len(cols))
    return DistributedGraphOptimizationDEV(n,ptr,cols,w,comm=comm,backend=backend,gpu_device=device)

@pytest.mark.parametrize('delta',[1,2,5,100,2**61])
def test_delta(bc,delta):
    arcs=[(0,1,5),(0,2,1),(2,1,0),(1,2,0),(1,3,2),(2,3,2),(0,3,9),(3,4,6),(2,4,20),(4,4,0),(5,6,1)]
    g=make(7,arcs,bc);a=g.delta_stepping(0,delta=delta);ref=g.shortest_paths(0)
    assert a.converged and ref.converged
    np.testing.assert_array_equal(a.local_values,ref.local_values)
    np.testing.assert_array_equal(a.local_hops,ref.local_hops)
    assert g.verify_shortest_paths(0,a.local_values,a.local_hops)
    assert not g.delta_stepping(0,delta=delta,max_relaxations=0).converged

def test_large_weights_and_ties(bc):
    g=make(5,[(0,1,2**49),(1,3,2**49),(0,3,2**50),(3,4,0),(4,3,0)],bc)
    a=g.delta_stepping(0,delta=2**49);ref=g.shortest_paths(0)
    assert a.converged
    np.testing.assert_array_equal(a.local_values,ref.local_values)
    np.testing.assert_array_equal(a.local_hops,ref.local_hops)
    assert g.verify_shortest_paths(0,a.local_values,a.local_hops)

def test_forest(bc):
    arcs=[(0,1,-3),(1,0,-3),(1,2,2),(0,2,2),(2,3,0),(1,3,5),(4,5,7),(5,5,-100),(6,7,0),(7,6,0)]
    g=make(9,arcs,bc);a=g.boruvka_forest();ref=g.minimum_spanning_forest()
    assert a.converged and ref.converged and a.total_weight==ref.total_weight==6
    np.testing.assert_array_equal(a.local_labels,ref.local_labels)
    np.testing.assert_array_equal(a.local_selected,ref.local_selected)
    assert g.verify_minimum_spanning_forest(a.local_labels,a.local_selected,a.total_weight)
    assert not g.boruvka_forest(max_phases=0).converged
    assert not g.boruvka_forest(max_sweeps=0).converged
    with pytest.raises(ValueError):g.delta_stepping(0)

def test_empty(bc):
    g=make(4,[],bc);r=g.boruvka_forest(max_phases=0,max_sweeps=0)
    assert r.converged and r.total_weight==0
    assert g.verify_minimum_spanning_forest(r.local_labels,r.local_selected,0)
    d=g.delta_stepping(0);assert d.converged and g.verify_shortest_paths(0,d.local_values,d.local_hops)

def test_directed_modularity(bc):
    from fractions import Fraction
    # Two internal arcs of weight 2, plus one intercommunity arc of weight 1.
    g=make(4,[(0,1,2),(2,3,2),(1,2,1)],bc)
    a=np.array([0,0,2,2])[g.start:g.stop]
    q=g.directed_modularity(a);assert q==Fraction(8,25)
    assert g.verify_directed_modularity(a,q)
    assert not g.verify_directed_modularity(a,q+1)
    g=make(4,[],bc)
    with pytest.raises(ValueError):g.directed_modularity(a)
