import os,random
import pytest
from certified_intervals import CNFDEV,round_rup_verify_dev,parallel_rup_verify_dev,solve_watched_cdcl_dev
from certified_intervals.stage71_proof_search_dev import CDCLDEVResult


def test_synchronous_proof_parity():
    rng=random.Random(101)
    for _ in range(250):
        n=rng.randrange(1,9);cs=[tuple(rng.choice((-1,1))*rng.randrange(1,n+1) for j in range(rng.randrange(5))) for i in range(rng.randrange(25))];c=CNFDEV(n,cs,clause_count=len(cs))
        r=solve_watched_cdcl_dev(c)
        if r.status=='UNSAT':assert round_rup_verify_dev(c,r).status=='VERIFIED'
        # Arbitrary proof stream, structurally canonical, final empty clause.
        clauses=[]
        for i in range(rng.randrange(5)):
            p=rng.randrange(1<<n);q=rng.randrange(1<<n)&~p
            if p|q:clauses.append((p,q))
        r=CDCLDEVResult('UNSAT',None,tuple(clauses)+((0,0),),0)
        x=round_rup_verify_dev(c,r);assert (x.status=='VERIFIED')==parallel_rup_verify_dev(c,r)
        assert x.propagation_rounds<=len(r.proof)*(n+1)


def wide(n):
    # Many independent first-round unit implications. Final contradictory clause.
    cs=[(i,) for i in range(1,n+1)]+[tuple(-i for i in range(1,n+1))]
    return CNFDEV(n,cs,clause_count=len(cs)),CDCLDEVResult('UNSAT',None,((0,0),),0)


def test_multiword_round_reduction_and_limits():
    for n in (1,65,129,1024):
        c,r=wide(n);x=round_rup_verify_dev(c,r);assert x.status=='VERIFIED' and x.propagation_rounds==(1 if n==1 else 2)
    c=CNFDEV(0,[()],clause_count=1);r=CDCLDEVResult('UNSAT',None,((0,0),),0);assert round_rup_verify_dev(c,r).status=='VERIFIED'
    c=CNFDEV(3,[(1,)],clause_count=1);assert round_rup_verify_dev(c,r).status=='INVALID'
    with pytest.raises(ValueError):round_rup_verify_dev(c,r,max_word_work=1)
    with pytest.raises(MemoryError):round_rup_verify_dev(c,r,max_workspace_bytes=1)
    assert round_rup_verify_dev(c,CDCLDEVResult('UNSAT',None,((0,0),(0,0)),0)).status=='INVALID'


def test_real_gpu_synchronous_rup():
    if os.environ.get('CBI_TEST_CUDA')!='1':pytest.skip('CUDA opt-in required')
    cp=pytest.importorskip('cupy')
    if cp.cuda.runtime.getDeviceCount()<1:pytest.skip('no CUDA device')
    for n in (1,65,129,1024):
        c,r=wide(n);cpu=round_rup_verify_dev(c,r);gpu=round_rup_verify_dev(c,r,backend='gpu')
        assert gpu.status=='DEV_GPU_PASS_UNCERTIFIED' and gpu.successful_additions==cpu.successful_additions and gpu.propagation_rounds==cpu.propagation_rounds
    c=CNFDEV(65,[(65,)],clause_count=1);r=CDCLDEVResult('UNSAT',None,((0,0),),0)
    assert round_rup_verify_dev(c,r,backend='gpu').status=='DEV_GPU_REJECTED_UNCERTIFIED'
    rng=random.Random(10101)
    # Multi-addition and multi-launch parity, including logically invalid streams.
    for i in range(24):
        n=rng.choice((7,65,129));cs=[tuple(rng.choice((-1,1))*rng.randrange(1,n+1) for _ in range(rng.randrange(1,5))) for _ in range(20)]
        if i%2:cs.append(())
        c=CNFDEV(n,cs,clause_count=len(cs));proof=tuple((1<<rng.randrange(n),0) for _ in range(5))+((0,0),);r=CDCLDEVResult('UNSAT',None,proof,0)
        cpu=round_rup_verify_dev(c,r);gpu=round_rup_verify_dev(c,r,backend='gpu',launch_blocks=2)
        assert gpu.successful_additions==cpu.successful_additions and gpu.propagation_rounds==cpu.propagation_rounds
        assert (gpu.status=='DEV_GPU_PASS_UNCERTIFIED')==(cpu.status=='VERIFIED')
