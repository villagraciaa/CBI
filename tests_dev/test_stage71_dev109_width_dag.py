from dataclasses import replace
from itertools import combinations
import random
import pytest
from certified_intervals.graph_theory_dev import GraphCSRDEV
from certified_intervals.stage71_acceleration_dev import exact_treewidth_dev
from certified_intervals.stage71_width_dag_dev import decide_width_dag_dev, verify_width_dag_dev


def g(n,edges):
    return GraphCSRDEV(n,edges,edge_count=len(edges),directed=False)


def test_exhaustive_small_graphs():
    for n in range(6):
        pairs=list(combinations(range(n),2))
        for mask in range(1<<len(pairs)):
            graph=g(n,[e for i,e in enumerate(pairs) if mask>>i&1])
            w=exact_treewidth_dev(graph).width
            for k in range(n+1):
                r=decide_width_dag_dev(graph,k)
                assert r.status==('YES' if w<=k else 'NO')
                assert verify_width_dag_dev(graph,r)


def test_random_oracle():
    rng=random.Random(109)
    for n in (6,7,8,9,10):
        for _ in range(20):
            p=rng.random();graph=g(n,[e for e in combinations(range(n),2) if rng.random()<p])
            w=exact_treewidth_dev(graph).width
            for k in {max(0,w-1),w}:
                r=decide_width_dag_dev(graph,k)
                assert r.status==('YES' if w<=k else 'NO')
                assert verify_width_dag_dev(graph,r)


def test_reject_tampering_and_limits():
    graph=g(5,list(combinations(range(5),2)))
    r=decide_width_dag_dev(graph,3)
    assert r.status=='NO' and verify_width_dag_dev(graph,r)
    for t in (replace(r,negative_nodes=()),replace(r,negative_nodes=r.negative_nodes*2),replace(r,negative_nodes=((31,0),)),replace(r,threshold=4),replace(r,order=(0,))):
        assert not verify_width_dag_dev(graph,t)
    assert not verify_width_dag_dev(graph,r,max_work=1)
    z=decide_width_dag_dev(graph,4,max_work=1)
    assert z.status=='LIMIT' and not verify_width_dag_dev(graph,z)
    with pytest.raises(MemoryError):decide_width_dag_dev(graph,4,max_workspace_bytes=100)
    # Forced reduction followed by obstruction.
    graph=g(6,list(combinations(range(5),2))+[(0,5)])
    r=decide_width_dag_dev(graph,3)
    assert r.status=='NO' and len(r.negative_nodes)==2 and verify_width_dag_dev(graph,r)
    assert not verify_width_dag_dev(graph,replace(r,negative_nodes=r.negative_nodes[1:]))
    assert decide_width_dag_dev(graph,3,max_states=1).status=='LIMIT'
    y=decide_width_dag_dev(graph,4)
    assert verify_width_dag_dev(graph,y)
    assert not verify_width_dag_dev(graph,replace(y,order=y.order[:-1]))


def test_dag_compresses_shared_negative_states():
    from certified_intervals.stage71_width_closure_dev import certify_width_threshold_dev
    es=[(0,2),(0,3),(0,7),(1,2),(1,3),(1,4),(1,7),(2,5),(2,6),(3,5),(3,6),(4,6),(4,7),(5,7)]
    graph=g(8,es); r=decide_width_dag_dev(graph,3); old=certify_width_threshold_dev(graph,3)
    assert r.status==old.status=='NO' and verify_width_dag_dev(graph,r)
    assert r.cache_hits>0 and len(r.negative_nodes)<len(old.closed_subsets)
    assert not verify_width_dag_dev(graph,replace(r,negative_nodes=r.negative_nodes[:-1]))
    # Admission adapts to available memory rather than reserving max_states.
    assert verify_width_dag_dev(graph,decide_width_dag_dev(graph,3,max_workspace_bytes=100000))
