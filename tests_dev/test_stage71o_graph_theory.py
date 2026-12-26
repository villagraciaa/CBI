"""Deferred fixtures; do not execute until runtime certification authorized."""
from dataclasses import replace
from itertools import combinations
import pytest
from certified_intervals import (
    GraphCSRDEV, GraphForestDEV, GraphPathsDEV, GraphTopologyDEV,
    graph_bfs_dev, graph_dfs_dev, graph_components_dev, graph_topological_dev,
    verify_graph_topology_dev, graph_dijkstra_dev, graph_bellman_ford_dev,
    graph_dag_paths_dev, verify_graph_paths_dev, graph_minimum_spanning_forest_dev,
    verify_graph_forest_dev, graph_cuts_dev, GraphBipartiteDEV, graph_bipartite_dev,
    verify_graph_bipartite_dev, plan_physics_batch_dev, stream_physics_batch_dev,
)


def G(n,edges,**kw):return GraphCSRDEV(n,edges,edge_count=len(edges),**kw)


def test_admission_and_csr():
    g=G(5,[(2,0,-3),(1,2,7)],directed=False)
    assert g.arc_count==4 and list(g.indptr)==[0,1,2,4,4,4]
    assert g.indices.readonly and g.weights.readonly and g.edge_weight(0,2)==-3
    assert g.storage_bytes==4*6+12*4
    for e in [[(0,0)],[(0,1),(1,0)],[(0,4)]]:
        with pytest.raises(ValueError):G(3,e,directed=False)
    with pytest.raises(ValueError):GraphCSRDEV(3,[(0,1),None],edge_count=1)
    with pytest.raises(ValueError):GraphCSRDEV(3,[],edge_count=1)
    def unconsumed():raise AssertionError('consumed before admission');yield
    with pytest.raises(MemoryError):GraphCSRDEV(10000,unconsumed(),edge_count=0,max_workspace_bytes=4096)


def test_traversals_and_dag():
    g=G(6,[(0,2,5),(0,1,2),(1,2,-4),(2,3,1),(1,3,8)])
    b=graph_bfs_dev(g,0); assert b.distances==(0,1,1,2,None,None)
    assert verify_graph_paths_dev(g,b)
    assert graph_dfs_dev(g,0)==(0,1,2,3)
    t=graph_topological_dev(g);assert verify_graph_topology_dev(g,t)
    assert not verify_graph_topology_dev(g,GraphTopologyDEV(tuple(reversed(t.order))))
    d=graph_dag_paths_dev(g,0);assert d.distances==(0,2,-2,-1,None,None)
    assert verify_graph_paths_dev(g,d) and graph_bellman_ford_dev(g,0).distances==d.distances
    assert graph_components_dev(g)==(0,0,0,0,1,2)
    assert len(set(graph_components_dev(g,strong=True)))==6


def test_cycle_and_signed_paths():
    g=G(5,[(0,1,1),(1,2,-5),(2,1,1),(3,4,-1)])
    t=graph_topological_dev(g);assert t.cycle and verify_graph_topology_dev(g,t)
    r=graph_bellman_ford_dev(g,0);assert r.negative_cycle and verify_graph_paths_dev(g,r)
    assert not verify_graph_paths_dev(g,replace(r,source=3))
    assert graph_bellman_ford_dev(g,3).distances==(None,None,None,0,-1)
    a=graph_components_dev(g,strong=True);assert a[1]==a[2] and a[0]!=a[1]
    with pytest.raises(ValueError):graph_dijkstra_dev(g,0)
    with pytest.raises(ValueError):graph_bellman_ford_dev(g,0,max_relaxations=1)


def test_dijkstra_large_integer_and_ties():
    w=2**63-1;g=G(5,[(0,1,w),(0,2,w),(1,3,w),(2,3,w),(1,2,0)])
    r=graph_dijkstra_dev(g,0);assert r.distances==(0,w,w,2*w,None)
    assert verify_graph_paths_dev(g,r)
    assert not verify_graph_paths_dev(g,replace(r,distances=(0,w,w,2*w-1,None)))
    z=G(3,[(0,1,0),(1,2,0),(2,1,0)])
    assert not verify_graph_paths_dev(z,GraphPathsDEV(0,(0,0,0),(-1,2,1),True))
    assert not verify_graph_paths_dev(z,GraphPathsDEV(0,(0,None,None),(-1,-1,-1),True))


def test_forest_and_cuts():
    g=G(6,[(0,1,-1),(1,2,2),(0,2,9),(2,3,3),(4,5,0)],directed=False)
    r=graph_minimum_spanning_forest_dev(g);assert r.total_weight==4 and r.components==2
    assert verify_graph_forest_dev(g,r)
    bad=GraphForestDEV(((0,1,-1),(0,2,9),(2,3,3),(4,5,0)),11,2)
    assert not verify_graph_forest_dev(g,bad)
    c=graph_cuts_dev(g);assert c.bridges==((2,3),(4,5)) and c.articulation_vertices==(2,)
    empty=G(0,[],directed=False);assert verify_graph_forest_dev(empty,graph_minimum_spanning_forest_dev(empty))


def test_exhaustive_small_graph_oracle():
    pairs=list(combinations(range(4),2))
    for mask in range(1<<len(pairs)):
        es=[(u,v,(i%3)-1) for i,(u,v) in enumerate(pairs) if mask>>i&1]
        g=G(4,es,directed=False);r=graph_minimum_spanning_forest_dev(g)
        assert verify_graph_forest_dev(g,r)
        # Independent subset enumeration, partition by simple label merging.
        def labels(edges):
            c=list(range(4))
            for u,v,_ in edges:
                a,b=c[u],c[v];c=[a if x==b else x for x in c]
            return c
        c=labels(es);k=4-len(set(c));totals=[]
        for t in combinations(es,k):
            p=labels(t)
            if all((p[u]==p[v])==(c[u]==c[v]) for u in range(4) for v in range(4)):
                totals.append(sum(w for _,_,w in t))
        assert r.total_weight==min(totals)
        for s in range(4):
            b=graph_bfs_dev(g,s);assert verify_graph_paths_dev(g,b)
            assert all((b.distances[v] is not None)==(c[v]==c[s]) for v in range(4))


def test_independent_query_mpi():
    import os
    if os.environ.get('CBI_TEST_MPI')!='1':pytest.skip('MPI opt-in')
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;g=G(5,[(0,1),(1,2),(2,3)],directed=False);done=[]
    def compute(sl,xp):return [graph_bfs_dev(g,s) for s in range(sl.start,sl.stop)]
    def consume(sl,rs):
        for r in rs:assert verify_graph_paths_dev(g,r);done.append(r.source)
    receipt=stream_physics_batch_dev(g.n,1024*g.n,compute,consume,fixed_bytes=g.storage_bytes+4096,
                                     max_chunk_items=1,comm=comm)
    assert receipt.processed_local==len(done)
    assert sorted(s for part in comm.allgather(done) for s in part)==list(range(g.n))


def test_bipartite_witnesses():
    g=G(6,[(0,1),(1,2),(2,3),(3,0),(4,5)],directed=False)
    r=graph_bipartite_dev(g);assert not r.odd_cycle and verify_graph_bipartite_dev(g,r)
    assert not verify_graph_bipartite_dev(g,GraphBipartiteDEV((0,)*6))
    t=G(4,[(0,1),(1,2),(2,0)],directed=False)
    c=graph_bipartite_dev(t);assert len(c.odd_cycle)==4 and verify_graph_bipartite_dev(t,c)
    assert not verify_graph_bipartite_dev(t,GraphBipartiteDEV((),(0,1,0)))
