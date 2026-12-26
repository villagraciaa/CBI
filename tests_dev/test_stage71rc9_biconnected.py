"""Deferred source-development fixtures. Do not run before test authorization."""
import os
from dataclasses import replace
import numpy as np
import pytest
from certified_intervals import DistributedBiconnectedDEV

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
    return DistributedBiconnectedDEV(n,ptr,cols,w,comm=comm,backend=backend,gpu_device=device)



def check(g,edges,vertices):
    a=g.forest_cut_metrics();assert a.converged
    for i in range(g.local_n):
        u=i+g.start
        assert a.local_articulation[i]==int(u in vertices)
        for j in range(a.local_bridge_indptr[i],a.local_bridge_indptr[i+1]):
            assert a.local_bridges[j]==int((u,int(a.local_bridge_neighbors[j])) in edges)
    assert g.verify_cut_metrics(a)
    return a

def test_tree_cycle_cross_branches(bc):
    # Two cycles sharing root 0, triangle and square, plus a tail, isolated
    # vertex, reciprocal arc and loop. BFS tree has cross-branch non-tree arcs.
    arcs=[(0,1,1),(0,2,0),(1,2,-1),(0,3,1),(0,4,0),(3,5,1),(4,5,1),(5,6,1),(6,7,1),(2,1,0),(7,7,0)]
    g=graph(9,arcs,bc)
    a=check(g,{(5,6),(6,7)},{0,5,6})
    bad=a.local_articulation.copy()
    if g.start<=0<g.stop:bad[0-g.start]=0
    assert not g.verify_cut_metrics(replace(a,local_articulation=bad))
    assert not g.forest_cut_metrics(max_rounds=0).converged

def test_root_and_leaf_cases(bc):
    check(graph(7,[(i,i+1,0) for i in range(4)],bc),{(i,i+1) for i in range(4)},{1,2,3})
    check(graph(7,[(i,0,0) for i in range(1,7)],bc),{(0,i) for i in range(1,7)},{0})
    check(graph(7,[(i,j,0) for i in range(7) for j in range(i+1,7)],bc),set(),set())
    g=graph(7,[(0,0,0)],bc);a=g.forest_cut_metrics(max_rounds=0)
    assert a.converged and not len(a.local_bridges) and not np.any(a.local_articulation)

def test_random_small_parity(bc):
    # Identical deterministic inputs across ranks. Independent inherited
    # deletion verifier for each fixture.
    import random
    rng=random.Random(2019)
    for density in (1,3,6,9):
        n=9;arcs=[(i,j,0) for i in range(n) for j in range(i+1,n) if rng.randrange(10)<density]
        g=graph(n,arcs,bc);a=g.forest_cut_metrics()
        assert a.converged and g.verify_cut_metrics(a)
