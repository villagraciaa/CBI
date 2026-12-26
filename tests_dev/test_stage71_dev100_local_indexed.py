from fractions import Fraction as F
from random import Random
from pathlib import Path
import pytest
from certified_intervals import (CNFDEV,solve_watched_cdcl_dev,shard_rup_proof_dev,verify_partitioned_cnf_rup_dev,verify_partitioned_indexed_rup_dev,solve_local_adaptive_heat_dev,continuum_heat_piecewise_dev)
from certified_intervals.stage71_persistent_dev import _identity
from certified_intervals.stage71_acceleration_dev import _prefix_cnf
from certified_intervals.stage71_heat_residual_dev import _eval
from test_stage71_persistent import run


def test_local_heat_refinement_replay():
    # Initial profile on [0,1] is q(1-q), on [1,2] zero with smooth joining
    # Use first-cell q^2(1-q)^2, zero derivative at both ends.
    p=dict(diffusivities=(((1,),(2,)),((1,),(2,))),sources=(((0,),),((0,),)),initials=((0,0,F(1,6),0,0),(0,0,0,0,0)),positions=(0,F(1,2),1,F(3,2),2),duration=F(1,10),breakpoints=(0,1,2),left=(0,),right=(0,))
    r=solve_local_adaptive_heat_dev(**p,time_degree=2,space_degree=4,max_cells=5,max_iterations=100,tolerance=F(1,10**12))
    assert len(r.trials)==4 and r.trials[0][2]==0
    for (xs,e,j,sc),(ys,_,_,_) in zip(r.trials,r.trials[1:]):
        assert j==max(range(len(sc)),key=lambda i:(sc[i],xs[i+1]-xs[i],-i));assert ys==xs[:j+1]+((xs[j]+xs[j+1])/2,)+xs[j+1:]
    assert r.result.certificate.error_bound==min(x[1] for x in r.trials)
    assert r.result.certificate==continuum_heat_piecewise_dev(r.result.candidates,r.diffusivities,r.sources,r.initials,p['positions'],p['duration'],r.breakpoints,left=p['left'],right=p['right'])
    for i,(x,y) in enumerate(zip(r.breakpoints,r.breakpoints[1:])):
        for q in (F(0),F(1,3),F(1)):
            X=x+(y-x)*q;ref=X**2*(1-X)**2 if X<=1 else 0
            assert _eval(r.initials[i],q)==ref
    with pytest.raises(ValueError,match='work admission'):solve_local_adaptive_heat_dev(**p,max_work=1)
    with pytest.raises(MemoryError):solve_local_adaptive_heat_dev(**p,max_workspace_bytes=100)
    print('local trials',[(tuple(map(float,x)),float(e),j) for x,e,j,_ in r.trials])


def test_distributed_indexed_rup(tmp_path):
    rng=Random(10071)
    for case in range(40):
        n=rng.randrange(1,5);clauses=[tuple(j+1 if not x>>j&1 else -j-1 for j in range(n)) for x in range(1<<n)];rng.shuffle(clauses)
        c=CNFDEV(n,clauses,clause_count=len(clauses));d=rng.randrange(n+1);t=rng.randrange(1<<d);P=rng.randrange(1,6)
        z=solve_watched_cdcl_dev(_prefix_cnf(c,d,t,2**28));assert z.status=='UNSAT';K=len(z.proof);key=_identity(c,d)[0]
        paths=shard_rup_proof_dev(c,z.proof,tmp_path/str(case),depth=d,task=t,ranks=P,proof_count=K)
        def check(comm):
            r=comm.Get_rank();args=(n,len(c.clauses),((i,*c.clauses[i]) for i in range(r,len(c.clauses),P)),paths[r]);kw=dict(model_sha256=key,depth=d,task=t,proof_count=K,comm=comm,block_records=2)
            out=verify_partitioned_indexed_rup_dev(*args,**kw)
            assert verify_partitioned_cnf_rup_dev(n,len(c.clauses),((i,*c.clauses[i]) for i in range(r,len(c.clauses),P)),paths[r],**kw)
            return out
        out=run(P,check);assert all(x==out[0] and x.status=='VERIFIED' for x in out)


def test_indexed_reverse_chain_and_invalid(tmp_path):
    n=1024;clauses=[(-j,j+1) for j in range(n-1,0,-1)]+[(1,),(-n,)];c=CNFDEV(n,clauses,clause_count=len(clauses));key=_identity(c,0)[0];p=shard_rup_proof_dev(c,[(0,0)],tmp_path/'chain',depth=0,task=0,ranks=1,proof_count=1)[0]
    def check(**kw):return verify_partitioned_indexed_rup_dev(n,len(c.clauses),((i,*x) for i,x in enumerate(c.clauses)),p,model_sha256=key,depth=0,task=0,proof_count=1,**kw)
    z=check();assert z.status=='VERIFIED' and z.clause_visits<=2*n+2
    print('reverse chain indexed',z)
    assert check(max_clause_visits=1).status=='LIMIT'
    with pytest.raises(ValueError,match='occurrence admission'):check(max_local_occurrences=1)
    c=CNFDEV(1,[(1,)],clause_count=1);key=_identity(c,0)[0];p=shard_rup_proof_dev(c,[(0,0)],tmp_path/'invalid',depth=0,task=0,ranks=1,proof_count=1)[0]
    args=(1,1,[(0,1,0)],p);kw=dict(model_sha256=key,depth=0,task=0,proof_count=1)
    assert verify_partitioned_indexed_rup_dev(*args,**kw).status=='INVALID'
    with pytest.raises(ValueError,match='digest mismatch'):verify_partitioned_indexed_rup_dev(1,1,[(0,0,1)],p,**kw)
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError,match='truncated'):verify_partitioned_indexed_rup_dev(*args,**kw)


def test_real_mpi_indexed_rup(tmp_path):
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('real MPI required')
    from mpi4py import MPI
    from certified_intervals import write_rank_owned_rup_shard_dev
    comm=MPI.COMM_WORLD;r=comm.Get_rank();P=comm.Get_size();c=CNFDEV(2,[(1,),(-1,)],clause_count=2);key=_identity(c,0)[0];p=tmp_path/f'local-{r}.rup'
    write_rank_owned_rup_shard_dev(c,[(0,0,0)] if r==0 else [],p,depth=0,task=0,rank=r,ranks=P,proof_count=1)
    z=verify_partitioned_indexed_rup_dev(2,2,((i,*c.clauses[i]) for i in range(r,2,P)),p,model_sha256=key,depth=0,task=0,proof_count=1,comm=comm)
    assert z.status=='VERIFIED'


def test_distributed_indexed_arbitrary_proofs(tmp_path):
    rng=Random(10072)
    # Arbitrary additions, including false RUP prefixes, tautological original
    # clauses and empty models. Compare with independent full scans.
    for case in range(60):
        n=rng.randrange(0,6);m=rng.randrange(0,15);rows=[]
        for _ in range(m):rows.append(tuple(s*(j+1) for j in range(n) for s in (-1,1) if rng.random()<.19))
        c=CNFDEV(n,rows,clause_count=m);d=rng.randrange(n+1);t=rng.randrange(1<<d);P=rng.randrange(1,5);proof=[]
        if n:
            for _ in range(rng.randrange(4)):
                p=q=0
                while not(p|q):
                    for j in range(n):
                        k=rng.randrange(3);p|=(k==1)<<j;q|=(k==2)<<j
                proof.append((p,q))
        proof.append((0,0));K=len(proof);key=_identity(c,d)[0];paths=shard_rup_proof_dev(c,proof,tmp_path/f'random-{case}',depth=d,task=t,ranks=P,proof_count=K)
        def check(comm):
            r=comm.Get_rank();args=(n,len(c.clauses));kw=dict(model_sha256=key,depth=d,task=t,proof_count=K,comm=comm,block_records=2)
            def local():return ((i,*c.clauses[i]) for i in range(r,len(c.clauses),P))
            v=verify_partitioned_indexed_rup_dev(*args,local(),paths[r],**kw)
            ref=verify_partitioned_cnf_rup_dev(*args,local(),paths[r],**kw)
            assert (v.status=='VERIFIED')==ref and v.status!='LIMIT'
            return v.status
        assert len(set(run(P,check)))==1


def test_cross_rank_long_chain(tmp_path):
    n=129;P=4;rows=[(-j,j+1) for j in range(n-1,0,-1)]+[(1,),(-n,)];c=CNFDEV(n,rows,clause_count=len(rows));key=_identity(c,0)[0];paths=shard_rup_proof_dev(c,[(0,0)],tmp_path/'distributed-chain',depth=0,task=0,ranks=P,proof_count=1)
    def check(comm):
        r=comm.Get_rank();return verify_partitioned_indexed_rup_dev(n,len(c.clauses),((i,*c.clauses[i]) for i in range(r,len(c.clauses),P)),paths[r],model_sha256=key,depth=0,task=0,proof_count=1,comm=comm,block_records=8)
    out=run(P,check);assert all(v==out[0] and v.status=='VERIFIED' for v in out);assert out[0].propagation_rounds>1;assert out[0].clause_visits<=2*n+2
    print('cross-rank chain',out[0])
