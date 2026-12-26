from random import Random
from fractions import Fraction as Q
from itertools import permutations
from dataclasses import replace
import os
import pytest
from certified_intervals import (GraphCSRDEV,hybrid_hamiltonian_tour_dev,verify_hamiltonian_tour_dev,reduced_treewidth_dev,verify_reduced_treewidth_dev,exact_treewidth_dev,verify_elimination_width_dev,temporal_contact_closure_dev,directed_hypergraph_closure_dev,implicit_heat_step_dev)
from test_stage71_persistent import run


def test_hybrid_tour():
    rng=Random(7901)
    for k in range(60):
        n=rng.randrange(1,8);a=[[rng.randrange(-20,21) for _ in range(n)] for _ in range(n)];P=rng.randrange(1,5);tile=rng.randrange(1,7)
        rr=run(P,lambda c:hybrid_hamiltonian_tour_dev(a,comm=c,tile_states=tile),alltoall=bool(k%2));r=rr[0]
        assert all(x==r for x in rr) and verify_hamiltonian_tour_dev(a,r)
        assert r.cost==(0 if n==1 else min(sum(a[u][v] for u,v in zip((0,*p),(*p,0))) for p in permutations(range(1,n))))
    with pytest.raises(ValueError):hybrid_hamiltonian_tour_dev([[0,2**61],[0,0]])
    with pytest.raises(ValueError):hybrid_hamiltonian_tour_dev([[0,1],[1,0]],max_workspace_bytes=10)


def test_reduced_treewidth():
    rng=Random(7902)
    for k in range(120):
        n=rng.randrange(10);edges=[(i,j) for i in range(n) for j in range(i+1,n) if rng.random()<.4];g=GraphCSRDEV(n,edges,edge_count=len(edges),directed=False)
        r=reduced_treewidth_dev(g);assert r.width==exact_treewidth_dev(g).width and verify_reduced_treewidth_dev(g,r) and verify_elimination_width_dev(g,r.order,r.width)
        assert not verify_reduced_treewidth_dev(g,replace(r,width=r.width+1))
    n=10001;g=GraphCSRDEV(n,((i,(i+1)%n) for i in range(n)),edge_count=n,directed=False)
    r=reduced_treewidth_dev(g,max_block_vertices=2);assert r.width==2 and r.reduced_vertices==n and verify_reduced_treewidth_dev(g,r,max_block_vertices=2)
    # Subdivision of K4: suppress degree-two vertices, verify exact core width 3.
    e=[]
    for i,(u,v) in enumerate((u,v) for u in range(4) for v in range(u+1,4)):
        e.extend(((u,4+i),(4+i,v)))
    g=GraphCSRDEV(10,e,edge_count=len(e),directed=False);r=reduced_treewidth_dev(g,max_block_vertices=4);assert r.width==3 and r.reduced_vertices==6 and verify_reduced_treewidth_dev(g,r,max_block_vertices=4)


def test_temporal_zero_contacts():
    rng=Random(7903)
    for k in range(100):
        n=rng.randrange(2,15);m=rng.randrange(60);events=[]
        for _ in range(m):
            u=rng.randrange(n);v=(u+rng.randrange(1,n))%n;d=rng.randrange(-3,10);events.append((u,v,d,d+rng.randrange(4)))
        events.sort(key=lambda x:x[2]);a=[None]*n;a[0]=0
        for _ in range(n+m+1):
            changed=False
            for u,v,d,t in events:
                if a[u] is not None and a[u]<=d and (a[v] is None or t<a[v]):a[v]=t;changed=True
            if not changed:break
        r=temporal_contact_closure_dev(n,events,0,event_count=m);assert r.arrival==tuple(a)
        for v,i in enumerate(r.predecessor_event):
            if i is not None:
                u,w,d,t=events[i];assert w==v and r.arrival[u]<=d and t==r.arrival[v]
    events=[(2,3,5,6),(1,2,5,5),(0,1,5,5)];assert temporal_contact_closure_dev(4,events,0,event_count=3).arrival==(0,5,5,6)
    with pytest.raises(ValueError):temporal_contact_closure_dev(4,events,0,event_count=3,max_epoch_events=2)


def test_hypergraph():
    rng=Random(7904)
    for k in range(100):
        n=rng.randrange(1,20);edges=[(rng.sample(range(n),rng.randrange(min(n,4)+1)),rng.sample(range(n),rng.randrange(min(n,4)+1))) for _ in range(rng.randrange(40))];seed=rng.sample(range(n),rng.randrange(n+1));s=set(seed)
        while True:
            old=len(s)
            for a,b in edges:
                if set(a)<=s:s.update(b)
            if old==len(s):break
        r=directed_hypergraph_closure_dev(n,edges,seed,edge_count=len(edges),max_incidence=1000);assert r.reachable==tuple(sorted(s))
        checked=set()
        for v in r.activation:
            i=r.predecessor[v]
            assert v in seed if i is None else v in edges[i][1] and set(edges[i][0])<=checked
            checked.add(v)
    assert directed_hypergraph_closure_dev(3,[([1],[2]),([],[1])],[],edge_count=2,max_incidence=3).reachable==(1,2)
    with pytest.raises(ValueError):directed_hypergraph_closure_dev(3,[([0,0],[1])],[0],edge_count=1,max_incidence=3)


def dense_heat(t,c,g,h,l,r):
    n=len(t);a=[[Q(0) for _ in range(n+1)] for _ in range(n)]
    for i in range(n):
        x=h*g[i] if i or l is not None else 0;y=h*g[i+1] if i+1<n or r is not None else 0
        a[i][i]=c[i]+x+y;a[i][-1]=c[i]*t[i]+(x*l if i==0 and l is not None else 0)+(y*r if i==n-1 and r is not None else 0)
        if i:a[i][i-1]=-x
        if i+1<n:a[i][i+1]=-y
    for k in range(n):
        p=a[k][k];a[k]=[Q(v)/p for v in a[k]]
        for i in range(n):
            if i!=k:
                q=a[i][k];a[i]=[v-q*w for v,w in zip(a[i],a[k])]
    return tuple(row[-1] for row in a)


def test_implicit_heat():
    rng=Random(7905)
    for k in range(100):
        n=rng.randrange(1,12);t=[Q(rng.randrange(100)) for _ in range(n)];c=[Q(rng.randrange(1,10)) for _ in range(n)];g=[Q(rng.randrange(10)) for _ in range(n+1)];h=Q(rng.randrange(100),3);l=None if k%2 else Q(10);r=None if k%3 else Q(200)
        a=implicit_heat_step_dev(t,c,g,h,left=l,right=r);assert a.temperature==dense_heat(t,c,g,h,l,r);assert a.energy_after-a.energy_before==a.boundary_energy
    a=implicit_heat_step_dev([0,100],[1,1],[0,1,0],1000000);assert a.temperature==(Q(100000000,2000001),Q(100000100,2000001))
    with pytest.raises(ValueError):implicit_heat_step_dev([1],[0],[0,0],1)


def test_real_gpu_hybrid_tour():
    if os.environ.get('CBI_TEST_CUDA')!='1':pytest.skip('CUDA required')
    a=[[0,-2,3],[1,0,-4],[3,5,0]];assert verify_hamiltonian_tour_dev(a,hybrid_hamiltonian_tour_dev(a,backend='gpu',tile_states=1))


def test_real_mpi_hybrid_tour():
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('MPI required')
    from mpi4py import MPI
    a=[[0,-2,3],[1,0,-4],[3,5,0]];assert verify_hamiltonian_tour_dev(a,hybrid_hamiltonian_tour_dev(a,comm=MPI.COMM_WORLD,tile_states=1))


def test_wide_knapsack():
    from certified_intervals import hybrid_wide_knapsack_dev,exact_knapsack_dev,verify_knapsack_dev
    rng=Random(7906)
    for k in range(60):
        n=rng.randrange(65,170);w=[rng.randrange(8) for _ in range(n)];v=[rng.randrange(-10,20) for _ in range(n)];C=rng.randrange(25);P=rng.randrange(1,5)
        rs=run(P,lambda c:hybrid_wide_knapsack_dev(w,v,C,comm=c),alltoall=bool(k%2));r=rs[0]
        assert all(x==r for x in rs) and verify_knapsack_dev(w,v,C,r) and r.value==exact_knapsack_dev(w,v,C).value
    r=hybrid_wide_knapsack_dev([0]*4096,[1]*4096,0);assert r.selected==tuple(range(4096)) and r.value==4096
    with pytest.raises(ValueError):hybrid_wide_knapsack_dev([0]*65,[1]*65,0,max_word_work=10)


def test_distributed_shannon():
    from certified_intervals import distributed_shannon_counts_dev,shannon_entropy_counts_dev
    rng=Random(7907)
    for k in range(60):
        n=rng.randrange(1,40);a=[rng.randrange(100) for _ in range(n)];a[0]+=1;P=rng.randrange(1,7)
        r=run(P,lambda c:distributed_shannon_counts_dev(((i,v) for i,v in enumerate(a) if i%P==c.Get_rank()),comm=c,bits=80,max_categories=100));expected=shannon_entropy_counts_dev(a,bits=80)
        assert all(x==expected for x in r)
    with pytest.raises(ValueError):distributed_shannon_counts_dev([(1,2),(1,3)])
    with pytest.raises(ValueError):distributed_shannon_counts_dev([(0,0)])


def test_real_gpu_wide_knapsack():
    if os.environ.get('CBI_TEST_CUDA')!='1':pytest.skip('CUDA required')
    from certified_intervals import hybrid_wide_knapsack_dev,verify_knapsack_dev
    w=[0]*70;v=[1]*70;r=hybrid_wide_knapsack_dev(w,v,0,backend='gpu');assert verify_knapsack_dev(w,v,0,r)
