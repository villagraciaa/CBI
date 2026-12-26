"""Deferred parity fixtures. Run only in authorized native runtime campaign."""
import random
import pytest
from certified_intervals import (GraphCSRDEV,CNFDEV,NativeGraphDEV,NativeCNFDEV,
    build_native_graph_dev,graph_bfs_dev,graph_dijkstra_dev,verify_graph_paths_dev,
    solve_sat_dev,verify_sat_assignment_dev,verify_unsat_proof_dev)

@pytest.fixture(scope='module')
def library(tmp_path_factory):
    pytest.importorskip('numpy')
    return build_native_graph_dev(tmp_path_factory.mktemp('native_graph')/'graph.so')

def test_paths(library):
    rng=random.Random(311);native=NativeGraphDEV(library)
    for n in (1,2,9,31):
        edges=[(i,j,rng.randrange(0,9)) for i in range(n) for j in range(n) if i!=j and rng.random()<.17]
        g=GraphCSRDEV(n,edges,edge_count=len(edges))
        for s in range(n):
            for weighted,reference in ((False,graph_bfs_dev),(True,graph_dijkstra_dev)):
                r=native.paths(g,s,weighted=weighted)
                assert r==reference(g,s) and verify_graph_paths_dev(g,r)

def test_overflow(library):
    edges=[(0,1,2**63-1),(1,2,2**63-1),(2,3,2)]
    g=GraphCSRDEV(4,edges,edge_count=3);native=NativeGraphDEV(library)
    with pytest.raises(OverflowError):native.paths(g,0,weighted=True)
    assert native.paths(g,0,weighted=True,overflow='exact')==graph_dijkstra_dev(g,0)
    bad=GraphCSRDEV(3,[(1,2,-1)],edge_count=1)
    with pytest.raises(ValueError):native.paths(bad,0,weighted=True)
    with pytest.raises(MemoryError):NativeGraphDEV(library,max_workspace_bytes=1).paths(g,0)

def test_sat(library):
    for n,clauses in [(0,[]),(0,[[]]),(1,[[1],[-1]]),(65,[[65],[-65,1],[1,-1]]),(65,[[1,65],[-1,65],[1,-65],[-1,-65]])]:
        c=CNFDEV(n,clauses,clause_count=len(clauses));r=NativeCNFDEV(c,library).solve();p=solve_sat_dev(c)
        assert r==p
        if r.status=='SAT_CANDIDATE':assert verify_sat_assignment_dev(c,r.assignment)
        else:assert r.status=='UNSAT_CANDIDATE' and verify_unsat_proof_dev(c,r.proof)
    c=CNFDEV(2,[[1],[2]],clause_count=2)
    assert NativeCNFDEV(c,library).solve(max_clause_visits=1).status=='LIMIT'
    with pytest.raises(MemoryError):NativeCNFDEV(c,library,max_workspace_bytes=1)
