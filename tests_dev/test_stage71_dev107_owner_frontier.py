from random import Random
import pytest
from certified_intervals import CNFDEV,solve_watched_cdcl_dev,shard_rup_proof_dev,verify_partitioned_round_rup_dev
from certified_intervals.stage71_persistent_dev import _identity
from certified_intervals.stage71_acceleration_dev import _prefix_cnf
from test_stage71_persistent import run


def _compare(c,proof,d,t,P,path):
    m=len(c.clauses);K=len(proof);key=_identity(c,d)[0]
    paths=shard_rup_proof_dev(c,proof,path,depth=d,task=t,ranks=P,proof_count=K)
    def check(comm):
        r=comm.Get_rank();kw=dict(model_sha256=key,depth=d,task=t,proof_count=K,comm=comm,block_records=11)
        def rows():return ((i,*c.clauses[i]) for i in range(r,m,P))
        a=verify_partitioned_round_rup_dev(c.n,m,rows(),paths[r],**kw)
        b=verify_partitioned_round_rup_dev(c.n,m,rows(),paths[r],backend='cpu_frontier',**kw)
        assert (a.status,a.checked_additions,a.propagation_rounds)==(b.status,b.checked_additions,b.propagation_rounds)
        assert b.clause_visits<=a.clause_visits and a.max_local_rows==b.max_local_rows
        return a,b
    z=run(P,check);assert all(a==z[0] for a in z);return z[0]


def test_owner_frontier_random(tmp_path):
    rng=Random(107)
    for case in range(80):
        n=rng.randrange(1,7);d=rng.randrange(n+1);t=rng.randrange(1<<d);P=rng.randrange(1,6)
        if case%2:
            cs=[tuple(j+1 if not x>>j&1 else -j-1 for j in range(n)) for x in range(1<<n)];rng.shuffle(cs)
        else:cs=[tuple(s*(j+1) for j in range(n) for s in (-1,1) if rng.random()<.25) for _ in range(rng.randrange(0,18))]
        c=CNFDEV(n,cs,clause_count=len(cs))
        proof=solve_watched_cdcl_dev(_prefix_cnf(c,d,t,2**28)).proof if case%2 else tuple((1<<rng.randrange(n),0) for _ in range(case%4))+((0,0),)
        _compare(c,proof,d,t,P,tmp_path/str(case))


def test_owner_frontier_chain(tmp_path):
    n=256;cs=[(1,),(-n,)]+[(-i,i+1) for i in range(1,n)]
    c=CNFDEV(n,cs,clause_count=len(cs));a,b=_compare(c,((0,0),),0,0,4,tmp_path/'chain')
    assert b.status=='VERIFIED' and b.propagation_rounds==129 and b.clause_visits==257 and a.clause_visits==257*129


def test_owner_frontier_future_rows_and_limits(tmp_path):
    c=CNFDEV(2,[(1,2)],clause_count=1);proof=((1,0),(0,0));key=_identity(c,0)[0]
    p=shard_rup_proof_dev(c,proof,tmp_path/'bad',depth=0,task=0,ranks=1,proof_count=2)[0]
    kw=dict(model_sha256=key,depth=0,task=0,proof_count=2,backend='cpu_frontier')
    def check(**kwargs):return verify_partitioned_round_rup_dev(2,1,[(0,*c.clauses[0])],p,**kw,**kwargs)
    assert check().status=='INVALID'
    with pytest.raises(ValueError,match='word-work'):check(max_word_work=1)
    with pytest.raises(ValueError,match='frontier RUP word-work'):check(max_word_work=10)
    with pytest.raises(ValueError,match="workspace"):check(max_workspace_bytes=1)
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError,match='truncated'):check()


def test_real_mpi_owner_frontier(tmp_path):
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('real MPI opt-in')
    from mpi4py import MPI
    from certified_intervals import write_rank_owned_rup_shard_dev
    comm=MPI.COMM_WORLD;r=comm.Get_rank();P=comm.Get_size();n=129
    cs=[(1,),(-n,)]+[(-i,i+1) for i in range(1,n)]
    c=CNFDEV(n,cs,clause_count=len(cs));p=tmp_path/f'frontier-{r}.rup';key=_identity(c,0)[0]
    write_rank_owned_rup_shard_dev(c,[(0,0,0)] if r==0 else [],p,depth=0,task=0,rank=r,ranks=P,proof_count=1)
    def check(backend):return verify_partitioned_round_rup_dev(n,len(cs),((i,*c.clauses[i]) for i in range(r,len(cs),P)),p,model_sha256=key,depth=0,task=0,proof_count=1,comm=comm,backend=backend)
    a,b=check('cpu'),check('cpu_frontier')
    assert a.status==b.status=='VERIFIED' and a.propagation_rounds==b.propagation_rounds and b.clause_visits<=a.clause_visits
