from dataclasses import replace
from random import Random
from itertools import combinations
import pytest
from certified_intervals import GraphCSRDEV,chordal_treewidth_dev,verify_chordal_treewidth_dev,exact_treewidth_dev


def test_chordal_width():
    r=Random(8802)
    for _ in range(120):
        n=r.randrange(1,10);edges=set();cliques=[(0,)]
        for v in range(1,n):
            base=r.choice(cliques);s=tuple(u for u in base if r.random()<.75)
            edges.update((u,v) for u in s);cliques.append(s+(v,))
        g=GraphCSRDEV(n,sorted(edges),edge_count=len(edges),directed=False)
        z=chordal_treewidth_dev(g);assert z.status=='EXACT' and verify_chordal_treewidth_dev(g,z)
        assert z.width==exact_treewidth_dev(g).width
        assert not verify_chordal_treewidth_dev(g,replace(z,order=z.order[:-1]))
        assert not verify_chordal_treewidth_dev(g,replace(z,clique=z.clique[:-1]))
    for n in range(4,30):
        g=GraphCSRDEV(n,[(i,(i+1)%n) for i in range(n)],edge_count=n,directed=False)
        z=chordal_treewidth_dev(g);assert z.status=='NO_CERTIFICATE' and not verify_chordal_treewidth_dev(g,z)
    g=GraphCSRDEV(0,[],edge_count=0,directed=False);assert verify_chordal_treewidth_dev(g,chordal_treewidth_dev(g))


def test_large_chordal_width():
    n=30001;k=6;e=list(combinations(range(k),2));e.extend((u,v) for v in range(k,n) for u in range(k-1))
    g=GraphCSRDEV(n,e,edge_count=len(e),directed=False);z=chordal_treewidth_dev(g)
    assert z.width==5 and verify_chordal_treewidth_dev(g,z)
    with pytest.raises(ValueError,match='work'):chordal_treewidth_dev(g,max_work=1)
    with pytest.raises(MemoryError):chordal_treewidth_dev(g,max_workspace_bytes=100)
