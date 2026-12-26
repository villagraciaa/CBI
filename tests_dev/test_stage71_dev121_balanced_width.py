from dataclasses import replace
from itertools import combinations
import random
import pytest
from certified_intervals import GraphCSRDEV, approximate_balanced_width_dev, verify_balanced_width_dev, BalancedWidthDEVResult
from certified_intervals.stage71_acceleration_dev import exact_treewidth_dev
from certified_intervals.stage71_balanced_width_dev import _cut

def graph(n,edges):
    return GraphCSRDEV(n,edges,edge_count=len(edges),directed=False)

def test_exhaustive_small_oracle():
    count=0
    for n in range(6):
        pairs=list(combinations(range(n),2))
        for mask in range(1<<len(pairs)):
            g=graph(n,[e for i,e in enumerate(pairs) if mask>>i&1]); w=exact_treewidth_dev(g).width
            for k in range(n+1):
                r=approximate_balanced_width_dev(g,k)
                if w<=k: assert r.status=='UPPER'
                if r.status=='UPPER':
                    assert w<=r.width<=4*(k+1) and verify_balanced_width_dev(g,r)
                else: assert r.status=='UNKNOWN' and not verify_balanced_width_dev(g,r)
                count+=1
    assert count==6505

def test_exact_cut_oracle():
    rng=random.Random(121); count=0
    for n in range(2,9):
        for _ in range(100):
            a=[0]*n
            for u,v in combinations(range(n),2):
                if rng.random()<.4: a[u]|=1<<v; a[v]|=1<<u
            left=1;right=2;full=(1<<n)-1
            for budget in range(min(4,n-2)+1):
                expected=False
                for x in range(0,1<<n,4):
                    if x.bit_count()>budget:continue
                    seen=left
                    while True:
                        reached=seen
                        for u in range(n):
                            if seen>>u&1: reached|=a[u]&~x
                        if reached==seen:break
                        seen=reached
                    if not seen&right:expected=True;break
                z=_cut(tuple(a),full,left,right,budget,lambda _:None)
                assert (z is not None)==expected
                if z is not None:assert z.bit_count()<=budget and not z&3
                count+=1
    assert count==2500

def test_large_constructive_fixtures():
    rng=random.Random(121)
    fixtures=[(257,[(i,i+1) for i in range(256)],1), (300,[],0), (144,[(i,i+1) for i in range(143) if i%12!=11]+[(i,i+12) for i in range(132)],12)]
    e=[(0,1)]
    for i in range(2,201):
        u,v=rng.choice(e);e.extend([(u,i),(v,i)])
    fixtures.append((201,e,2))
    for n,e,k in fixtures:
        g=graph(n,e);r=approximate_balanced_width_dev(g,k,max_work=100_000_000)
        assert r.status=='UPPER' and verify_balanced_width_dev(g,r)
        assert r.width<=4*(k+1) and len(r.bags)<=n

def test_limits_and_invalid_proofs():
    g=graph(9,[(i,i+1) for i in range(8)]);r=approximate_balanced_width_dev(g,1)
    assert verify_balanced_width_dev(g,r)
    assert not verify_balanced_width_dev(g,replace(r,width=r.width+1))
    assert not verify_balanced_width_dev(g,replace(r,parents=(0,)+r.parents[1:]))
    assert not verify_balanced_width_dev(g,replace(r,bags=(r.bags[0]|(1<<9),)+r.bags[1:]))
    assert not verify_balanced_width_dev(g,r,max_work=1)
    limit=approximate_balanced_width_dev(g,1,max_work=1)
    assert limit.status=='LIMIT' and not limit.bags and not verify_balanced_width_dev(g,limit)
    with pytest.raises(MemoryError): approximate_balanced_width_dev(g,1,max_workspace_bytes=1)
    g2=graph(5,list(combinations(range(5),2)));r2=approximate_balanced_width_dev(g2,0)
    assert r2.status=='UNKNOWN' and not r2.bags and not verify_balanced_width_dev(g2,r2)
    g3=graph(3,[(0,1),(1,2)])
    bad=BalancedWidthDEVResult('UPPER',1,1,(3,4,6),(-1,0,1),0,0)
    assert not verify_balanced_width_dev(g3,bad) # vertex 1 disconnected across tree
    assert not verify_balanced_width_dev(g3,replace(bad,bags=(1,2,4),width=0)) # uncovered edges

def test_multiterminal_cut_oracle():
    rng=random.Random(123121); count=0
    for n in range(4,10):
        for _ in range(70):
            a=[0]*n
            for u,v in combinations(range(n),2):
                if rng.random()<.25: a[u]|=1<<v; a[v]|=1<<u
            order=list(range(n));rng.shuffle(order);l=rng.randrange(1,n-1);r=rng.randrange(1,n-l)
            left=sum(1<<u for u in order[:l]);right=sum(1<<u for u in order[l:l+r]);free=order[l+r:];full=(1<<n)-1
            def separated(z):
                seen=left
                while True:
                    reach=seen
                    for u in range(n):
                        if seen>>u&1:reach|=a[u]&~z
                    if reach==seen:return not seen&right
                    seen=reach
            for budget in range(len(free)+1):
                possible=any(separated(sum(1<<u for u in sub)) for j in range(budget+1) for sub in combinations(free,j))
                z=_cut(tuple(a),full,left,right,budget,lambda _:None)
                assert (z is not None)==possible
                if z is not None:assert not z&(left|right) and z.bit_count()<=budget and separated(z)
                count+=1
    assert count>1000

def test_successful_exact_separator_fallback():
    e=[(1,22),(1,11),(22,11),(1,14),(22,14),(11,14),(22,18),(11,18),(14,18),(22,7),(11,7),(18,7),(1,12),(22,12),(14,12),(22,3),(11,3),(14,3),(22,10),(11,10),(3,10),(22,2),(11,2),(14,2),(22,16),(14,16),(2,16),(11,6),(18,6),(7,6),(1,17),(22,17),(12,17),(22,21),(14,21),(3,21),(22,8),(14,8),(18,8),(11,19),(14,19),(3,19),(22,15),(18,15),(8,15),(22,13),(11,13),(7,13),(22,4),(18,4),(15,4),(11,23),(18,23),(6,23),(11,9),(18,9),(23,9),(14,20),(18,20),(8,20),(1,5),(11,5),(14,5),(22,0),(8,0),(15,0)]
    g=graph(24,e);r=approximate_balanced_width_dev(g,3)
    assert r.status=='UPPER' and r.flow_trials==13 and verify_balanced_width_dev(g,r)
    # Exact threshold three confirmed by a checkable elimination order.
    from certified_intervals import decide_width_dag_dev,verify_width_dag_dev
    oracle=decide_width_dag_dev(g,3);assert oracle.status=='YES' and verify_width_dag_dev(g,oracle)
    assert decide_width_dag_dev(g,2).status=='NO'
