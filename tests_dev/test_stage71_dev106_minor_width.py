from dataclasses import replace
from itertools import combinations
from random import Random
import pytest
from certified_intervals import GraphCSRDEV,exact_treewidth_dev,certify_minor_width_dev,verify_minor_width_dev

def graph(n,e):return GraphCSRDEV(n,e,edge_count=len(e),directed=False)

def test_random_minor_width():
    r=Random(10601)
    for _ in range(150):
        n=r.randrange(0,10);g=graph(n,[(i,j) for i,j in combinations(range(n),2) if r.random()<.45]);w=exact_treewidth_dev(g).width
        for k in range(5):
            z=certify_minor_width_dev(g,k);assert z.status==('YES' if w<=k else 'NO');assert verify_minor_width_dev(g,z)
            assert not verify_minor_width_dev(g,replace(z,status='NO' if z.status=='YES' else 'YES'))

def test_large_minor_and_closure():
    # Repeated degree-3 almost simplicial reductions on a triangulated ladder.
    n=20002;e=[(i,i+2) for i in range(n-2)]+[(i,i+1) for i in range(0,n-1,2)]+[(i,i+3) for i in range(0,n-3,2)]
    g=graph(n,e);z=certify_minor_width_dev(g,3);assert z.status=='YES' and verify_minor_width_dev(g,z)
    # K3,3 has an independent degree-3 neighborhood; closure is necessary for k=3.
    e=[(i,j) for i in range(3) for j in range(3,6)];g=graph(6,e);z=certify_minor_width_dev(g,3);assert z.status=='YES' and z.suffix and verify_minor_width_dev(g,z)
    assert not verify_minor_width_dev(g,replace(z,suffix=z.suffix[:-1]+(z.suffix[0],)))
    # K5 minor with long subdivisions.
    e=[];n=5
    for i,j in combinations(range(5),2):
        p=i
        for _ in range(100):e.append((p,n));p=n;n+=1
        e.append((p,j))
    g=graph(n,e);z=certify_minor_width_dev(g,3);assert z.status=='NO' and len(z.obstruction)==5 and verify_minor_width_dev(g,z)
    assert not verify_minor_width_dev(g,replace(z,obstruction=z.obstruction[:-1]))
    assert not verify_minor_width_dev(g,replace(z,reductions=((z.reductions[0][0],-1),)+z.reductions[1:]))

def test_limits_and_components():
    e=[(6*c+i,6*c+j) for c in range(30) for i in range(3) for j in range(3,6)];g=graph(180,e)
    z=certify_minor_width_dev(g,3);assert z.status=='YES' and len(z.suffix)==180 and verify_minor_width_dev(g,z)
    z=certify_minor_width_dev(g,3,max_work=1);assert z.status=='LIMIT' and not verify_minor_width_dev(g,z)
    with pytest.raises(MemoryError):certify_minor_width_dev(g,3,max_workspace_bytes=1)

def test_nontrivial_minor_rule_and_negative_closure():
    g=graph(4,[(0,1),(0,2),(0,3),(1,2),(1,3)])
    z=certify_minor_width_dev(g,3);assert z.reductions[0][0]==0 and z.reductions[0][1] in (2,3) and verify_minor_width_dev(g,z)
    assert not verify_minor_width_dev(g,replace(z,reductions=((0,1),)+z.reductions[1:]))
    e=[(0,4),(1,2),(1,4),(1,5),(1,6),(2,3),(2,4),(2,7),(2,9),(3,5),(3,6),(3,7),(4,6),(4,8),(5,8),(6,7),(6,8),(7,8)]
    g=graph(10,e);z=certify_minor_width_dev(g,3)
    assert z.status=='NO' and z.closure is not None and verify_minor_width_dev(g,z)
    assert exact_treewidth_dev(g).width>3
    assert not verify_minor_width_dev(g,replace(z,closure=replace(z.closure,closed_subsets=(0,))))
