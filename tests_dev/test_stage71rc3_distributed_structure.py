"""Deferred structural graph fixtures. Do not execute before authorization."""
import os
import numpy as np
import pytest
from certified_intervals import DistributedStructureDEV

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
    backend,comm,device=bc; p=1 if comm is None else comm.Get_size(); r=0 if comm is None else comm.Get_rank()
    if p>n: pytest.skip('nonempty shards required')
    q,m=divmod(n,p);lo=r*q+min(r,m);hi=(r+1)*q+min(r+1,m)
    ptr=[0];cols=[];w=[];local=[]
    for i in range(lo,hi):
        for a,b,c in sorted(arcs):
            if b==i: cols.append(a);w.append(c);local.append((a,b,c))
        ptr.append(len(cols))
    return DistributedStructureDEV(n,ptr,cols,w,comm=comm,backend=backend,gpu_device=device),lo,hi,local

def test_scc_and_cycles(bc):
    arcs=[(0,1,0),(1,0,0),(1,2,5),(2,3,-2),(3,4,0),(4,2,1),(4,5,0),(6,6,-1)]
    g,lo,hi,_=make(8,arcs,bc)
    r=g.strongly_connected_components(); assert r.converged
    want=np.array([0,0,2,2,2,5,6,7]); np.testing.assert_array_equal(r.local_labels,want[lo:hi]); assert g.verify_strong_components(r.local_labels)
    bad=want.copy();bad[3]=3;assert not g.verify_strong_components(bad[lo:hi]);assert not g.strongly_connected_components(max_rounds=0).converged
    t=g.topological_order();assert t.converged and 'CYCLIC' in t.status;assert g.verify_topological_order(t.local_labels,cyclic=True)
    assert not g.verify_topological_order(np.arange(lo,hi),cyclic=True)
    assert not g.topological_order(max_rounds=0).converged

def test_dag(bc):
    arcs=[(0,2,0),(1,2,-1),(2,3,0),(2,4,0),(4,5,0)]
    g,lo,hi,_=make(7,arcs,bc);t=g.topological_order();assert t.converged and 'CONVERGED' in t.status
    want=np.array([0,0,1,2,2,3,0]);np.testing.assert_array_equal(t.local_labels,want[lo:hi]);assert g.verify_topological_order(t.local_labels)
    bad=want.copy();bad[5]=1;assert not g.verify_topological_order(bad[lo:hi]);assert not g.verify_topological_order(np.full(hi-lo,-1),cyclic=True)
    r=g.strongly_connected_components();np.testing.assert_array_equal(r.local_labels,np.arange(lo,hi));assert g.verify_strong_components(r.local_labels)

def test_signed_forest(bc):
    arcs=[(0,1,-3),(1,0,-3),(1,2,2),(0,2,2),(2,3,0),(1,3,5),(4,5,7),(5,5,-100)]
    g,lo,hi,local=make(7,arcs,bc);r=g.minimum_spanning_forest();assert r.converged and r.total_weight==6
    want={(0,1,-3),(0,2,2),(2,3,0),(4,5,7)};np.testing.assert_array_equal(r.local_selected,[a in want for a in local]);np.testing.assert_array_equal(r.local_labels,np.array([0,0,0,0,4,4,6])[lo:hi]);assert g.verify_minimum_spanning_forest(r.local_labels,r.local_selected,r.total_weight)
    bad=r.local_selected.copy()
    if (0,1,-3) in local:bad[local.index((0,1,-3))]=False
    assert not g.verify_minimum_spanning_forest(r.local_labels,bad,r.total_weight)
    t=g.minimum_spanning_forest(max_merges=1);assert not t.converged and t.total_weight==-3

def test_empty_and_singleton(bc):
    g,lo,hi,_=make(4,[],bc);r=g.minimum_spanning_forest(max_merges=0);assert r.converged and r.total_weight==0;assert g.verify_minimum_spanning_forest(r.local_labels,r.local_selected,0)
    t=g.topological_order();assert t.converged and g.verify_topological_order(t.local_labels)
    r=g.strongly_connected_components();assert r.converged and g.verify_strong_components(r.local_labels)
    g,lo,hi,_=make(1,[(0,0,-1)],bc);r=g.minimum_spanning_forest();assert r.converged and r.total_weight==0;assert g.verify_minimum_spanning_forest(r.local_labels,r.local_selected,0)
