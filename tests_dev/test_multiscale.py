from fractions import Fraction
from random import Random
from itertools import combinations
import pytest
from certified_intervals import (markov_mixing_bound_dev,markov_lumpability_dev,dyadic_correlation_dimension_dev,GraphCSRDEV,write_graph_matrix_market_dev,read_graph_matrix_market_dev)


def test_markov_contraction():
    rng=Random(777)
    for i in range(80):
        n=rng.randrange(1,7);a=[[rng.randrange(1,10) for _ in range(n)] for _ in range(n)];p=[[Fraction(x,sum(row)) for x in row] for row in a];t=rng.randrange(10);r=markov_mixing_bound_dev(a,t,stationary_counts=[1]*n)
        tau=max((sum(abs(x-y) for x,y in zip(u,v))/2 for u in p for v in p),default=Fraction(0));assert tau==r.contraction and r.tv_bound==tau**t
        assert r.stationary_candidate_error==min(Fraction(1),sum(abs(sum(p[i][j] for i in range(n))/n-Fraction(1,n)) for j in range(n))/2/(1-tau))
    r=markov_mixing_bound_dev([[1,0],[0,1]],4,stationary_counts=[1,1]);assert r.contraction==1 and r.tv_bound==1 and r.stationary_candidate_error==0
    assert markov_mixing_bound_dev([[1,1],[1,1]],1).tv_bound==0
    with pytest.raises(ValueError):markov_mixing_bound_dev([[0,0],[1,0]],2)


def test_lumping():
    a=[[1,1,2],[2,2,4],[1,1,0]];assert markov_lumpability_dev(a,[0,0,1])==((Fraction(1,2),Fraction(1,2)),(Fraction(1),Fraction(0)))
    a[1][2]=1;assert markov_lumpability_dev(a,[0,0,1]) is None
    with pytest.raises(ValueError):markov_lumpability_dev(a,[0,0,2])


def test_correlation_counts():
    rng=Random(778)
    for i in range(50):
        p=[tuple(Fraction(rng.randrange(-9,10),8) for _ in range(2)) for _ in range(rng.randrange(2,12))];lv=(0,1,2,3);r=dyadic_correlation_dimension_dev(p,lv)
        assert r.close_counts==tuple(sum(sum((x-y)**2 for x,y in zip(a,b))<=Fraction(1,1<<(2*s)) for a,b in combinations(p,2)) for s in lv)
        assert all(z is None if not y else z.lo>=0 for y,z in zip(r.close_counts[1:],r.slopes))


def test_matrix_market(tmp_path):
    for d in (False,True):
        a=[(0,1,-7),(2,1,0),(3,0,8)];g=GraphCSRDEV(5,a,edge_count=3,directed=d);p=tmp_path/str(d);h=write_graph_matrix_market_dev(g,p);r=read_graph_matrix_market_dev(p,expected_sha256=h);assert r.n==g.n and r.directed==g.directed and all(tuple(r.neighbors(i))==tuple(g.neighbors(i)) for i in range(g.n))
        with pytest.raises(ValueError):read_graph_matrix_market_dev(p,expected_sha256='0'*64)
        with pytest.raises(MemoryError):read_graph_matrix_market_dev(p,max_file_bytes=10)
    p.write_text('%%MatrixMarket matrix coordinate integer general\n2 2 1\n1 1 2\n')
    with pytest.raises(ValueError):read_graph_matrix_market_dev(p)
    p.write_text('%%MatrixMarket matrix coordinate integer symmetric\n2 2 1\n1 2 2\n')
    with pytest.raises(ValueError):read_graph_matrix_market_dev(p)
