from random import Random
from itertools import combinations
import pytest
from certified_intervals import CNFDEV,round_rup_verify_dev,frontier_round_rup_verify_dev,solve_watched_cdcl_dev,parallel_rup_verify_dev
from certified_intervals.stage71_proof_search_dev import CDCLDEVResult

def test_random_frontier_rounds():
    rng=Random(10602)
    for _ in range(350):
        n=rng.randrange(1,10);cs=[tuple(rng.choice((-1,1))*rng.randrange(1,n+1) for j in range(rng.randrange(1,6))) for i in range(rng.randrange(1,30))];c=CNFDEV(n,cs,clause_count=len(cs))
        proof=[]
        for i in range(rng.randrange(5)):
            p=rng.randrange(1<<n);q=rng.randrange(1<<n)&~p
            if p|q:proof.append((p,q))
        r=CDCLDEVResult('UNSAT',None,tuple(proof)+((0,0),),0)
        z=frontier_round_rup_verify_dev(c,r);ref=round_rup_verify_dev(c,r)
        assert (z.status=='VERIFIED')==(ref.status=='VERIFIED')==parallel_rup_verify_dev(c,r)
        if z.status=='VERIFIED':assert z.propagation_rounds==ref.propagation_rounds

def test_pigeonhole_and_limits():
    for holes in (2,3,4):
        v=lambda p,h:p*holes+h+1
        cs=[tuple(v(p,h) for h in range(holes)) for p in range(holes+1)]
        cs += [(-v(p,h),-v(q,h)) for h in range(holes) for p,q in combinations(range(holes+1),2)]
        c=CNFDEV(holes*(holes+1),cs,clause_count=len(cs));r=solve_watched_cdcl_dev(c)
        assert r.status=='UNSAT' and len(r.proof)>1
        z=frontier_round_rup_verify_dev(c,r);assert z.status=='VERIFIED' and z.propagation_rounds==round_rup_verify_dev(c,r).propagation_rounds
        assert frontier_round_rup_verify_dev(c,r,max_work=1).status=='LIMIT'
        assert frontier_round_rup_verify_dev(c,r,max_occurrences=0).status=='LIMIT'
        assert frontier_round_rup_verify_dev(c,r,max_learned=1).status=='LIMIT'
        with pytest.raises(MemoryError):frontier_round_rup_verify_dev(c,r,max_workspace_bytes=1)

def test_frontier_chain_and_wide():
    n=1024;cs=[(1,)]+[(-i,i+1) for i in range(1,n)]+[(-n,)]
    c=CNFDEV(n,cs,clause_count=len(cs));r=CDCLDEVResult('UNSAT',None,((0,0),),0)
    z=frontier_round_rup_verify_dev(c,r);ref=round_rup_verify_dev(c,r)
    assert z.status=='VERIFIED' and z.propagation_rounds==ref.propagation_rounds
    assert z.clause_visits<=n+1 and z.propagation_rounds>500
    cs=[(i,) for i in range(1,n+1)]+[tuple(-i for i in range(1,n+1))];c=CNFDEV(n,cs,clause_count=len(cs))
    z=frontier_round_rup_verify_dev(c,r);assert z.status=='VERIFIED' and z.propagation_rounds==2 and z.clause_visits==n+1
    c=CNFDEV(0,[()],clause_count=1);assert frontier_round_rup_verify_dev(c,r).status=='VERIFIED'
