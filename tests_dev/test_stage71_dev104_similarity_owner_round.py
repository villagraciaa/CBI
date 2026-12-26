from fractions import Fraction as F
from random import Random
import pytest
from certified_intervals import (Interval,solve_one_phase_stefan_dev,verify_one_phase_stefan_bracket_dev,CNFDEV,solve_watched_cdcl_dev,shard_rup_proof_dev,verify_partitioned_round_rup_dev,verify_partitioned_indexed_rup_dev)
from certified_intervals.stage71_persistent_dev import _identity
from certified_intervals.stage71_acceleration_dev import _prefix_cnf
from test_stage71_persistent import run


def test_similarity_analytic():
    import mpmath as mp
    rng=Random(1041)
    with mp.workdps(115):
        def num(x):return mp.mpf(x.numerator)/x.denominator
        def inside(z,x):return num(z.lower)<=x<=num(z.upper)
        for j in range(28):
            ste=F(1,1<<40) if j==0 else F(10**6) if j==1 else F(rng.randrange(1,300),rng.randrange(1,100))
            a=F(rng.randrange(1,10),7);t=F(rng.randrange(1,20),3);tm=F(273);latent=F(3,2);hot=tm+latent*ste
            # Independent monotone high-precision bisection, not library series.
            l=mp.mpf(0);h=mp.mpf(4)
            for _ in range(350):
                x=(l+h)/2
                if mp.sqrt(mp.pi)*x*mp.exp(x*x)*mp.erf(x)<num(ste):l=x
                else:h=x
            lam=(l+h)/2;scale=2*mp.sqrt(num(a*t));front=scale*lam
            xs=(F(0),F(str(front/3)),F(str(front*mp.mpf('.999'))),F(str(front*mp.mpf('1.001'))),F(100000))
            # Rational input cap: exact finite decimal approximations of test positions.
            xs=tuple(F(int(num(x)*10**24),10**24) for x in xs)
            z=solve_one_phase_stefan_dev(hot,tm,latent,a,t,xs,bits=64 if j!=1 else 256)
            assert z.status=='CERTIFIED' and inside(z.similarity_parameter,lam) and inside(z.interface_position,front)
            assert verify_one_phase_stefan_bracket_dev(hot,tm,latent,z.similarity_parameter)
            for x,iv in zip(xs,z.temperatures):
                ref=num(tm)+num(hot-tm)*max(mp.mpf(0),1-mp.erf(num(x)/scale)/mp.erf(lam))
                assert inside(iv,ref),(j,x,iv,ref)


def test_similarity_limits_and_scaling():
    z=solve_one_phase_stefan_dev(1,0,1,1,1,(0,1,8),bits=32,max_bisections=1)
    assert z.status=='LIMIT' and z.temperatures[1].contains_interval(Interval.bounds(0,1,32))
    assert z.temperatures[-1].contains(0)
    assert not verify_one_phase_stefan_bracket_dev(1,0,1,Interval.bounds(1,2,64))
    assert not verify_one_phase_stefan_bracket_dev(1,0,1,Interval.bounds(0,F(1,10),64))
    for args in ((0,0,1,1,1),(1,0,0,1,1),(1,0,1,0,1),(1,0,1,1,0)):
        with pytest.raises(ValueError):solve_one_phase_stefan_dev(*args,())
    with pytest.raises(ValueError):solve_one_phase_stefan_dev(1,0,1,1,1,(-1,))
    with pytest.raises(MemoryError):solve_one_phase_stefan_dev(1,0,1,1,1,(),max_workspace_bytes=1)
    a=solve_one_phase_stefan_dev(1,0,1,1,1,(0,F(1,2),1),bits=64)
    b=solve_one_phase_stefan_dev(1,0,1,1,4,(0,1,2),bits=64)
    assert a.similarity_parameter==b.similarity_parameter and a.temperatures==b.temperatures
    assert (a.interface_position*2).contains_interval(b.interface_position)


def test_rank_owned_bulk_parity(tmp_path):
    rng=Random(1042)
    for case in range(64):
        n=rng.randrange(0,7);d=rng.randrange(n+1);t=rng.randrange(1<<d);P=rng.randrange(1,6)
        if case%2:
            cs=[tuple(j+1 if not x>>j&1 else -j-1 for j in range(n)) for x in range(1<<n)];rng.shuffle(cs)
        else:cs=[tuple(s*(j+1) for j in range(n) for s in (-1,1) if rng.random()<.2) for _ in range(rng.randrange(0,18))]
        c=CNFDEV(n,cs,clause_count=len(cs));key=_identity(c,d)[0]
        if case%2:proof=solve_watched_cdcl_dev(_prefix_cnf(c,d,t,2**28)).proof
        else:proof=tuple((1<<rng.randrange(n),0) for _ in range(case%4) if n)+((0,0),)
        K=len(proof);paths=shard_rup_proof_dev(c,proof,tmp_path/str(case),depth=d,task=t,ranks=P,proof_count=K)
        def check(comm):
            r=comm.Get_rank();kw=dict(model_sha256=key,depth=d,task=t,proof_count=K,comm=comm,block_records=3)
            def rows():return ((i,*c.clauses[i]) for i in range(r,len(cs),P))
            a=verify_partitioned_round_rup_dev(n,len(cs),rows(),paths[r],**kw)
            b=verify_partitioned_indexed_rup_dev(n,len(cs),rows(),paths[r],**kw)
            assert a.status==b.status
            return a
        out=run(P,check);assert all(x==out[0] for x in out)
        assert out[0].max_local_rows<=((len(cs)+d+P-1)//P+(K+P-1)//P)


def test_bulk_multiword_and_corruption(tmp_path):
    n=1024;cs=[(j,) for j in range(1,n+1)]+[tuple(-j for j in range(1,n+1))]
    c=CNFDEV(n,cs,clause_count=len(cs));P=4;key=_identity(c,0)[0];paths=shard_rup_proof_dev(c,[(0,0)],tmp_path/'wide',depth=0,task=0,ranks=P,proof_count=1)
    def check(comm):
        r=comm.Get_rank();return verify_partitioned_round_rup_dev(n,len(cs),((i,*c.clauses[i]) for i in range(r,len(cs),P)),paths[r],model_sha256=key,depth=0,task=0,proof_count=1,comm=comm,block_records=7)
    out=run(P,check);assert all(z==out[0] for z in out);z=out[0]
    assert z.status=='VERIFIED' and z.propagation_rounds==2 and z.clause_visits==2050 and z.max_local_rows==258
    c=CNFDEV(1,[(1,)],clause_count=1);key=_identity(c,0)[0];p=shard_rup_proof_dev(c,[(0,0)],tmp_path/'bad',depth=0,task=0,ranks=1,proof_count=1)[0]
    kw=dict(model_sha256=key,depth=0,task=0,proof_count=1)
    assert verify_partitioned_round_rup_dev(1,1,[(0,1,0)],p,**kw).status=='INVALID'
    with pytest.raises(ValueError,match='word-work'):verify_partitioned_round_rup_dev(1,1,[(0,1,0)],p,**kw,max_word_work=1)
    with pytest.raises(ValueError,match='digest mismatch'):verify_partitioned_round_rup_dev(1,1,[(0,0,1)],p,**kw)
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError,match='truncated'):verify_partitioned_round_rup_dev(1,1,[(0,1,0)],p,**kw)


def test_real_mpi_owner_round(tmp_path):
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('real MPI opt-in')
    from mpi4py import MPI
    from certified_intervals import write_rank_owned_rup_shard_dev
    comm=MPI.COMM_WORLD;r=comm.Get_rank();P=comm.Get_size();n=129;cs=[(j,) for j in range(1,n+1)]+[tuple(-j for j in range(1,n+1))];c=CNFDEV(n,cs,clause_count=len(cs));p=tmp_path/f'round-{r}.rup';key=_identity(c,0)[0]
    write_rank_owned_rup_shard_dev(c,[(0,0,0)] if r==0 else [],p,depth=0,task=0,rank=r,ranks=P,proof_count=1)
    def run_backend(**kw):return verify_partitioned_round_rup_dev(n,len(cs),((i,*c.clauses[i]) for i in range(r,len(cs),P)),p,model_sha256=key,depth=0,task=0,proof_count=1,comm=comm,**kw)
    cpu=run_backend();assert cpu.status=='VERIFIED' and cpu.propagation_rounds==2
    if os.environ.get('CBI_TEST_CUDA')=='1':
        try:
            import cupy as cp
            count=cp.cuda.runtime.getDeviceCount()
        except Exception:count=0
        if not all(comm.allgather(count>0)):pytest.skip('CUDA unavailable on rank')
        gpu=run_backend(backend='gpu',gpu_device=r%count)
        assert gpu.status=='DEV_GPU_PASS_UNCERTIFIED' and (gpu.checked_additions,gpu.propagation_rounds,gpu.clause_visits)==(cpu.checked_additions,cpu.propagation_rounds,cpu.clause_visits)
