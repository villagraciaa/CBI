"""Deferred fixtures; execute only after runtime authorization."""
from fractions import Fraction as F
import os
import pytest
from certified_intervals import (GraphCSRDEV,network_metrics_dev,network_harmonic_centrality_dev,
    network_modularity_dev,network_label_propagation_dev,network_algebraic_connectivity_bounds_dev,
    random_fixed_edge_graph_dev,NetworkSparseDEV,network_pagerank_dev,verify_network_pagerank_dev,
    verify_network_laplacian_eigenvalue_dev)

def graph(n,edges,directed=False): return GraphCSRDEV(n,edges,edge_count=len(edges),directed=directed)

def test_triangle_core_and_modularity():
    g=graph(4,[(0,1),(1,2),(0,2),(2,3)])
    r=network_metrics_dev(g)
    assert r.degree==(2,2,3,1) and r.triangles_per_vertex==(1,1,1,0)
    assert r.triangles==1 and r.transitivity==F(3,5) and r.core_numbers==(2,2,2,1)
    assert r.clustering(2)==F(1,3)
    assert network_modularity_dev(g,[0,0,0,0])==0
    c=network_label_propagation_dev(g);assert c.modularity==network_modularity_dev(g,c.labels)
    with pytest.raises(RuntimeError):network_metrics_dev(g,max_intersection_steps=0)

def test_harmonic_and_isolated():
    g=graph(4,[(0,1),(1,2)],True)
    h=network_harmonic_centrality_dev(g,0);assert h.lower<=F(1,2)<=h.upper
    h=network_harmonic_centrality_dev(g,2);assert h.lower==h.upper==0
    assert network_metrics_dev(graph(0,[])).triangles==0

def test_exact_spectral():
    g=graph(3,[(0,1),(1,2)])
    b=network_algebraic_connectivity_bounds_dev(g);assert b.lower<=1<=b.upper and b.lower>0
    r=verify_network_laplacian_eigenvalue_dev(g,[1,0,-1],1)
    assert r.residual_radius==0 and r.enclosure.lower==r.enclosure.upper==1
    z=network_algebraic_connectivity_bounds_dev(graph(3,[(0,1),(1,2,0)]));assert z.lower==z.upper==0
    with pytest.raises(ValueError):verify_network_laplacian_eigenvalue_dev(g,[0,0,0],1)

def test_exact_pagerank():
    g=graph(2,[(0,1),(1,0)],True)
    b=verify_network_pagerank_dev(g,[.5,.5],alpha=F(1,2));assert b.error_l1_upper==0
    h=graph(2,[(0,1)],True);b=verify_network_pagerank_dev(h,[.5,.5],alpha=F(1,2))
    assert b.error_l1_upper>=F(1,5) # exact solution (2/5,3/5)
    with pytest.raises(ValueError):verify_network_pagerank_dev(h,[1.2,-.2])

def test_random_graph():
    g=random_fixed_edge_graph_dev(20,37,seed=13);h=random_fixed_edge_graph_dev(20,37,seed=13)
    assert g.arc_count==74 and list(g.arcs())==list(h.arcs())
    assert random_fixed_edge_graph_dev(5,10).arc_count==20
    with pytest.raises(MemoryError):random_fixed_edge_graph_dev(100000,100,max_workspace_bytes=4096)

@pytest.mark.parametrize('backend',['cpu','gpu'])
def test_sparse_candidates(backend):
    np=pytest.importorskip('numpy')
    if backend=='gpu':
        if os.getenv('CBI_TEST_CUDA')!='1':pytest.skip('CUDA not authorized')
        xp=pytest.importorskip('cupy')
    else:
        pytest.importorskip('scipy');xp=np
    g=graph(3,[(0,1),(1,2)]);op=NetworkSparseDEV(g,backend=backend)
    y=op.laplacian(xp.asarray([1.,0.,-1.]));assert np.allclose(y if backend=='cpu' else xp.asnumpy(y),[1,0,-1])
    r=network_pagerank_dev(op);assert r.converged
    b=verify_network_pagerank_dev(g,r.values,alpha=.85);assert b.error_l1_upper<F(1,10**8)
    e=op.spectrum(xp.asarray([1.,0.,-1.]),max_basis=4)
    assert abs(e.values[0]-1)<1e-9 # exact starting eigenvector, no smallest-index claim

def test_independent_network_mpi():
    if os.getenv('CBI_TEST_MPI')!='1':pytest.skip('MPI opt-in')
    from mpi4py import MPI
    from certified_intervals import stream_physics_batch_dev
    comm=MPI.COMM_WORLD;g=graph(4,[(0,1),(1,2),(2,3)]);done=[]
    def compute(sl,xp):return [network_harmonic_centrality_dev(g,s) for s in range(sl.start,sl.stop)]
    def consume(sl,rs):
        for s,r in zip(range(sl.start,sl.stop),rs):
            expected=F(11,18) if s in (0,3) else F(5,6)
            assert r.lower<=expected<=r.upper;done.append(s)
    rec=stream_physics_batch_dev(g.n,2048*g.n,compute,consume,fixed_bytes=g.storage_bytes+8192,max_chunk_items=1,comm=comm)
    assert rec.processed_local==len(done)
    assert sorted(s for part in comm.allgather(done) for s in part)==list(range(g.n))
