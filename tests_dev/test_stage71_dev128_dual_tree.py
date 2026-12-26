from fractions import Fraction as F
from random import Random
from itertools import combinations
import pytest
from certified_intervals import dual_tree_correlation_dimension_dev as new,dyadic_correlation_dimension_dev as old


def test_random_exact_counts():
    rng=Random(128)
    for _ in range(240):
        n=rng.randrange(2,35);d=rng.choice((1,2,3,8));lv=tuple(sorted(rng.sample(range(7),rng.randrange(1,6))))
        p=[tuple(F(rng.randrange(-10,11),rng.choice((1,2,3,4,5,8,16))) for _ in range(d)) for i in range(n)]
        if n>3:p[-1]=p[0]
        ref=old(p,lv,bits=64)
        for leaf in (1,3,16,256):
            r=new(p,lv,bits=64,leaf_size=leaf)
            assert r.close_counts==ref.close_counts and r.pair_count==ref.pair_count
            assert r.slopes==ref.slopes


def test_fraction_fallback_and_boundaries():
    p=[(F(1,(1<<251)-1),),(F(1,(1<<253)-1),),(F(1,(1<<255)-19),),(F(0),),(F(1,2),),(F(1),),(F(1),)]
    lv=(0,1,2,64)
    for leaf in (1,2,16):
        r=new(p,lv,bits=64,leaf_size=leaf)
        assert r.close_counts==tuple(sum(sum((x-y)**2 for x,y in zip(a,b))<=F(1,1<<(2*s)) for a,b in combinations(p,2)) for s in lv)
        assert r.slopes==old(p,lv,bits=64).slopes
    p=[(F(i,8),) for i in range(9)]+[(F(0),)]
    assert new(p,(0,1,2,3,4),leaf_size=1).close_counts==old(p,(0,1,2,3,4)).close_counts


def test_bulk_and_limits():
    n=10000;r=new([(0,0)]*n,(0,8,64),max_work=200000)
    assert r.close_counts==(n*(n-1)//2,)*3
    p=[(i,0) for i in range(128)]
    assert new(p,(0,1),leaf_size=2).close_counts==(127,0)
    with pytest.raises(ValueError):new(p,(0,1),max_work=1)
    with pytest.raises(MemoryError):new(p,(0,1),max_workspace_bytes=1)
    with pytest.raises(TypeError):new([(0.,),(1,)],(0,))
    with pytest.raises(ValueError):new([(0,),(1,)],(1,1))
    with pytest.raises(ValueError):new([(0,),(1,2)],(0,))
    with pytest.raises(ValueError):new([(0,),(1<<256,)],(0,))
