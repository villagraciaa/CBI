"""Deferred GPU runtime parity and resource rejection fixtures."""
import pytest
from certified_intervals import (GraphCSRDEV,graph_bfs_dev,verify_graph_paths_dev,
    CNFDEV,verify_sat_assignment_dev,verify_unsat_proof_dev,verify_subset_sum_dev,
    GPUGraphDEV,GPUCNFDEV,gpu_subset_sum_dev,gpu_bitset_intersection_counts_dev)

@pytest.fixture
def gpu():
    cp=pytest.importorskip('cupy')
    try:n=cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:pytest.skip('CUDA unavailable')
    if not n:pytest.skip('CUDA unavailable')
    return 0


def test_frontier(gpu):
    g=GraphCSRDEV(7,[(0,1),(0,2),(1,3),(2,3),(3,4),(4,0)],edge_count=6)
    op=GPUGraphDEV(g,gpu_device=gpu)
    r=op.bfs(0)
    assert r.distances==graph_bfs_dev(g,0).distances
    assert verify_graph_paths_dev(g,r)
    assert verify_graph_paths_dev(g,op.bfs(6))
    with pytest.raises(RuntimeError):op.bfs(0,max_levels=1)
    with pytest.raises(ValueError):op.bfs(0,max_edge_visits=5)


def test_sat(gpu):
    cnf=CNFDEV(65,[(65,),(-65,1),(-1,)],clause_count=3)
    op=GPUCNFDEV(cnf,gpu_device=gpu);r=op.solve()
    assert r.status=='UNSAT_CANDIDATE' and verify_unsat_proof_dev(cnf,r.proof)
    assert op.solve(max_clause_visits=2).status=='LIMIT'
    s=CNFDEV(65,[(65,),(1,-1),(-65,1)],clause_count=3)
    r=GPUCNFDEV(s,gpu_device=gpu).solve()
    assert r.status=='SAT_CANDIDATE' and verify_sat_assignment_dev(s,r.assignment)
    for clauses in [[],[()]]:
        c=CNFDEV(0,clauses,clause_count=len(clauses));r=GPUCNFDEV(c,gpu_device=gpu).solve()
        assert (verify_unsat_proof_dev(c,r.proof) if clauses else verify_sat_assignment_dev(c,r.assignment))


@pytest.mark.parametrize('a,t',[([0,1,63,64,65,128],129),([64],128),([63,64],127),([0,0],0),([1,1,1],4),([],1)])
def test_subset(gpu,a,t):
    r=gpu_subset_sum_dev(a,t,gpu_device=gpu)
    assert verify_subset_sum_dev(a,r)


def test_intersection(gpu):
    a=[0,1,1<<64,(1<<130)-1];b=[1,1,1<<64,(1<<129)-1]
    assert gpu_bitset_intersection_counts_dev(a,b,bits=130,gpu_device=gpu)==tuple((x&y).bit_count() for x,y in zip(a,b))
    with pytest.raises(ValueError):gpu_bitset_intersection_counts_dev([4],[0],bits=2,gpu_device=gpu)
    with pytest.raises(MemoryError):gpu_bitset_intersection_counts_dev(a,b,bits=130,max_workspace_bytes=1,gpu_device=gpu)
