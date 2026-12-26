from dataclasses import replace
from fractions import Fraction
import random, os
import pytest
import certified_intervals as c
from certified_intervals.stage71_consolidated_dev import _HotFrontierModel,_shift_parts
from certified_intervals.incremental_sharded_search_dev import _IncrementalModel


def test_hot_frontier(tmp_path,monkeypatch):
    # Complete unsatisfiable CNF: each assignment has its own conflict clause.
    n=5;clauses=[tuple(-i if a&(1<<(i-1)) else i for i in range(1,n+1)) for a in range(1<<n)]
    m=c.DiskShardedModelDEV.create_cnf(tmp_path/'m',n,clauses,clause_count=len(clauses))
    d=tmp_path/'p';d.mkdir();calls=[];orig=_IncrementalModel.read
    def read(self,d,t):calls.append(t);return orig(self,d,t)
    monkeypatch.setattr(_IncrementalModel,'read',read)
    r=c.HotFrontierPagedSearchDEV().sat(m,d,quantum=1,batch=1)
    assert r.status=='UNSAT_PROOF_CHECKED_DEV' and r.dispatches>10
    assert len(calls)==3 # startup, first worker read, final independent replay
    v=c.verify_paged_sharded_search_dev(m,d);assert v.status==r.status
    # A fresh process (new scheduler) must recover from the ledger.
    assert c.HotFrontierPagedSearchDEV().sat(m,d).status==r.status


def test_hot_restart_and_tamper(tmp_path):
    m=c.DiskShardedModelDEV.create_cnf(tmp_path/'m',3,[(1,),(-1,)],clause_count=2);d=tmp_path/'p';d.mkdir()
    c.HotFrontierPagedSearchDEV().sat(m,d,quantum=1,max_dispatches=1)
    assert c.HotFrontierPagedSearchDEV().sat(m,d,quantum=1).status=='UNSAT_PROOF_CHECKED_DEV'
    p=next(d.rglob('*.seg.*00000000'));raw=p.read_bytes();p.write_bytes(raw+b'!')
    with pytest.raises(ValueError):c.HotFrontierPagedSearchDEV().sat(m,d)


def test_shift_partition_exact():
    rng=random.Random(73)
    for n in range(1,100):
        for ranks in (1,2,3,7,16):
            w=(n+ranks-1)//ranks;mask=(1<<w)-1;v=rng.getrandbits(n)
            for x in (0,1,w,w+1,n,n+1):
                chunks=[_shift_parts((v>>(i*w))&mask,x,w,i,ranks) for i in range(ranks)]
                out=0
                for j in range(ranks):
                    for i in range(ranks):out|=chunks[i][j]<<(j*w)
                assert out&((1<<n)-1)==(v<<x)&((1<<n)-1)


def test_subset_random():
    rng=random.Random(74)
    for _ in range(150):
        a=[rng.randrange(20) for _ in range(rng.randrange(10))];t=rng.randrange(80)
        want=any(sum(x for i,x in enumerate(a) if p>>i&1)==t for p in range(1<<len(a)))
        r=c.distributed_subset_reach_dev(a,t)
        assert r.reachable==want and c.verify_distributed_subset_reach_dev(a,r)
        assert not c.verify_distributed_subset_reach_dev(a,replace(r,reachable=not want))
    r=c.distributed_subset_reach_dev([1,2],3,max_bit_work=1);assert r.status=='LIMIT' and r.reachable is None
    with pytest.raises(ValueError):c.distributed_subset_reach_dev([-1],1)
    with pytest.raises(ValueError):c.distributed_subset_reach_dev([1],1,max_workspace_bytes=1)


def test_interval_dot_exact():
    rng=random.Random(75)
    for b in (1,8,64,256):
        for _ in range(30):
            a=[c.Interval(*sorted([rng.randrange(-100,101),rng.randrange(-100,101)]),b) for i in range(13)]
            v=[c.Interval(*sorted([rng.randrange(-100,101),rng.randrange(-100,101)]),b) for i in a]
            p=[[x*y for x in (u.lower,u.upper) for y in (z.lower,z.upper)] for u,z in zip(a,v)]
            expected=c.Interval.bounds(sum(map(min,p)),sum(map(max,p)),b)
            assert c.distributed_interval_dot_dev(iter(a),iter(v),bits=b)==expected
    with pytest.raises(ValueError):c.distributed_interval_dot_dev([c.Interval.point(1)],[])
    with pytest.raises(ValueError):c.distributed_interval_dot_dev([c.Interval.point(1)], [c.Interval.point(1)],max_endpoint_bits=1)


def contains(x,v):return x.lower<=v<=x.upper


def test_information():
    for b in (16,64,128):
        assert contains(c.shannon_entropy_counts_dev([0,5],bits=b),0)
        assert contains(c.shannon_entropy_counts_dev([1]*8,bits=b),3)
        assert contains(c.renyi2_entropy_counts_dev([3]*4,bits=b),2)
        assert contains(c.kl_divergence_counts_dev([1,2],[3,6],bits=b),0)
        assert contains(c.kl_divergence_counts_dev([1,0],[1,1],bits=b),1)
        assert contains(c.mutual_information_counts_dev([[1,1],[1,1]],bits=b),0)
        assert contains(c.mutual_information_counts_dev([[1,0],[0,1]],bits=b),1)
        assert contains(c.markov_entropy_rate_counts_dev([[1,1],[1,1]],bits=b),1)
        assert contains(c.markov_entropy_rate_counts_dev([[0,1],[1,0]],bits=b),0)
        assert contains(c.block_entropy_dev([0,0,1,1,0,0,1,1,9],2,bits=b),1)
    with pytest.raises(ValueError):c.kl_divergence_counts_dev([1,1],[1,0])
    with pytest.raises(ValueError):c.shannon_entropy_counts_dev([0,0])
    with pytest.raises(ValueError):c.markov_entropy_rate_counts_dev([[0,1],[0,0]])
    with pytest.raises(ValueError):c.mutual_information_counts_dev([[1],[1,1]])


def test_real_mpi():
    if os.getenv('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('opt-in MPI')
    from mpi4py import MPI
    comm=MPI.COMM_WORLD
    if comm.size<2:pytest.skip('requires multiple ranks')
    for a,t in [([3,5,6,7],11),([2,4,8],9),([],0),([20,21],2)]:
        r=c.distributed_subset_reach_dev(a,t,comm=comm)
        assert c.verify_distributed_subset_reach_dev(a,r)
    x=c.Interval.point(comm.rank+1,64);y=c.Interval.point(2,64)
    z=c.distributed_interval_dot_dev([x],[y],bits=64,comm=comm)
    assert z==c.Interval.point(comm.size*(comm.size+1),64)


def test_real_gpu():
    cp=pytest.importorskip('cupy')
    if not cp.cuda.is_available():pytest.skip('CUDA unavailable')
    a=[c.Interval.bounds(-2,3,64)]*3;b=[c.Interval.bounds(-1,5,64)]*3
    assert c.distributed_interval_dot_dev(a,b,bits=64,tile=2,backend='gpu')==c.distributed_interval_dot_dev(a,b,bits=64)


def test_information_extensions():
    assert contains(c.conditional_entropy_counts_dev([[1,1],[2,2]]),1)
    assert contains(c.conditional_entropy_counts_dev([[2,0],[0,5]]),0)
    # Future equals source; history is constant.
    assert contains(c.transfer_entropy_counts_dev([[[1,0]],[[0,1]]]),1)
    assert contains(c.transfer_entropy_counts_dev([[[1,1]],[[1,1]]]),0)
    assert c.lz78_phrase_count_dev([0,0,0,0])==(2,True)
    assert c.lz78_phrase_count_dev([])==(0,False)
    with pytest.raises(ValueError):c.lz78_phrase_count_dev([0,1],max_phrases=1)


def test_hot_graph(tmp_path):
    edges=[(0,1),(0,2),(1,2),(2,3),(3,4),(4,5)]
    g=c.GraphCSRDEV(6,edges,edge_count=len(edges),directed=False)
    m=c.DiskShardedModelDEV.create_graph(tmp_path/'g',g)
    for ind in (False,True):
        d=tmp_path/f'p{ind}';d.mkdir();r=c.HotFrontierPagedSearchDEV().clique(m,d,independent=ind,quantum=1,batch=1)
        v=c.verify_paged_sharded_search_dev(m,d,kind='clique',independent=ind)
        assert r.lower==r.upper==v.lower==v.upper==3


def test_matching_random():
    rng=random.Random(76)
    for _ in range(80):
        nl=rng.randrange(5);nr=rng.randrange(5);es=[(u,v) for u in range(nl) for v in range(nr) if rng.random()<.5]
        want=0
        for p in range(1<<len(es)):
            if p.bit_count()<=want:continue
            e=[es[i] for i in range(len(es)) if p>>i&1]
            if len(set(u for u,v in e))==len(set(v for u,v in e))==len(e):want=len(e)
        r=c.bipartite_matching_dev(nl,nr,es);assert len(r.matching)==want and c.verify_bipartite_matching_dev(nl,nr,es,r)
        assert not c.verify_bipartite_matching_dev(nl,nr,es,replace(r,status='LIMIT'))
    r=c.bipartite_matching_dev(3,3,[(0,0),(0,1),(1,1),(2,2)],max_edge_visits=1);assert r.status=='LIMIT'


def test_graph_exchange(tmp_path):
    for directed in (True,False):
        g=c.GraphCSRDEV(5,[(0,2,-8),(1,3,2**63-1)],edge_count=2,directed=directed);p=tmp_path/f'g{directed}'
        h=c.write_graph_exchange_dev(g,p);r=c.read_graph_exchange_dev(p,expected_digest=h)
        assert r.n==g.n and r.directed==g.directed and list(r.arcs())==list(g.arcs())
        with pytest.raises(ValueError):c.read_graph_exchange_dev(p,expected_digest='0'*64)
        b=bytearray(p.read_bytes());b[-1]^=1;p.write_bytes(b)
        with pytest.raises(ValueError):c.read_graph_exchange_dev(p)
    p=tmp_path/'empty';g=c.GraphCSRDEV(0,[],edge_count=0,directed=False);c.write_graph_exchange_dev(g,p);assert c.read_graph_exchange_dev(p).n==0
