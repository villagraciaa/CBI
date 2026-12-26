"""Deferred runtime fixtures. Explicit build only when pytest is authorized."""
import random
import pytest
from certified_intervals import (GraphCSRDEV,NativeCombinatorialDEV,build_native_combinatorial_dev,
    graph_components_dev,solve_max_clique_dev,verify_clique_optimum_dev,
    subset_sum_dev,verify_subset_sum_dev,max_flow_dev,verify_max_flow_dev)

@pytest.fixture(scope='module')
def native(tmp_path_factory):
    return NativeCombinatorialDEV(build_native_combinatorial_dev(tmp_path_factory.mktemp('native')/'extra.so'))

def test_connectivity_and_clique(native):
    rng=random.Random(123)
    for n in (0,1,9,65):
        edges=[(i,j) for i in range(n) for j in range(i+1,n) if rng.random()<0.12]
        g=GraphCSRDEV(n,edges,edge_count=len(edges),directed=False)
        assert native.components(g)==graph_components_dev(g)
        for independent in (False,True):
            a=native.clique(g,independent=independent,max_nodes=3000);b=solve_max_clique_dev(g,independent=independent,max_nodes=3000)
            assert a==b
            if a.status=='OPTIMAL_CANDIDATE':assert verify_clique_optimum_dev(g,a)
    g=GraphCSRDEV(4,[(0,1),(2,1)],edge_count=2,directed=True)
    assert native.components(g)==graph_components_dev(g)

def test_subset(native):
    for a,t in [([],0),([],1),([0,1,63,64,65,129],193),([64,64],128),([64],128),([1,63],64),([0,3,6],8),([2,3,7,11],15)]:
        r=native.subset_sum(a,t);ref=subset_sum_dev(a,t)
        assert r.status==ref.status and verify_subset_sum_dev(a,r)
    assert native.subset_sum([1,2],2,max_bit_work=1).status=='LIMIT'
    with pytest.raises(MemoryError):NativeCombinatorialDEV(native.lib._name,max_workspace_bytes=4096).subset_sum([1],10_000_000)

def test_flow(native):
    c=2**63-1
    edges=[(0,1,c),(1,4,c),(0,2,c),(2,4,c),(0,3,c),(3,4,c),(1,0,5),(2,1,2)]
    g=GraphCSRDEV(5,edges,edge_count=len(edges),directed=True)
    r=native.max_flow(g,0,4);assert r.value==3*c==max_flow_dev(g,0,4).value
    assert verify_max_flow_dev(g,0,4,r)==(True,True)
    r=native.max_flow(g,0,4,max_work=1);assert r.status=='LIMIT' and verify_max_flow_dev(g,0,4,r)==(True,False)
    g=GraphCSRDEV(2,[],edge_count=0,directed=True)
    assert verify_max_flow_dev(g,0,1,native.max_flow(g,0,1))==(True,True)
    g=GraphCSRDEV(2,[(0,1,-1)],edge_count=1,directed=True)
    with pytest.raises(ValueError):native.max_flow(g,0,1)
