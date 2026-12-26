from random import Random
from pathlib import Path
from dataclasses import replace
import pytest
from certified_intervals import *
from certified_intervals.stage71_persistent_dev import _identity
from certified_intervals.stage71_acceleration_dev import _prefix_cnf
from test_stage71_persistent import run


def _fixture(rng):
    n=rng.randrange(1,5);cs=[tuple(j+1 if not x>>j&1 else -j-1 for j in range(n)) for x in range(1<<n)]
    rng.shuffle(cs);c=CNFDEV(n,cs,clause_count=len(cs));d=rng.randrange(n+1);t=rng.randrange(1<<d)
    z=solve_watched_cdcl_dev(_prefix_cnf(c,d,t,2**28));assert z.status=='UNSAT'
    return c,d,t,z.proof,_identity(c,d)[0]


def test_physical_migration_and_partitioned_cnf(tmp_path):
    rng=Random(8501)
    for case in range(24):
        c,d,t,proof,key=_fixture(rng);K=len(proof);P=rng.randrange(1,6);Q=rng.randrange(1,6);root=tmp_path/str(case)
        a=shard_rup_proof_dev(c,proof,root/'old',depth=d,task=t,ranks=P,proof_count=K)
        # Isolated output directories; each worker receives only its owned paths/rows.
        b=tuple(root/f'local-{r}'/'new.rup' for r in range(Q))
        def transfer(comm):
            r=comm.Get_rank();return transport_rup_shards_dev(c.n,len(c.clauses),((j,a[j]) for j in range(r,P,Q)),b[r],model_sha256=key,depth=d,task=t,proof_count=K,old_ranks=P,comm=comm,block_records=2)
        run(Q,transfer,alltoall=True)
        ref=reshard_rup_proof_dev(c,a,root/'ref',depth=d,task=t,old_ranks=P,new_ranks=Q,proof_count=K)
        assert all(x.read_bytes()==y.read_bytes() for x,y in zip(b,ref))
        def check(comm):
            r=comm.Get_rank();return verify_partitioned_cnf_rup_dev(c.n,len(c.clauses),((i,*c.clauses[i]) for i in range(r,len(c.clauses),Q)),b[r],model_sha256=key,depth=d,task=t,proof_count=K,comm=comm,block_records=3)
        assert all(run(Q,check))
        # Reverse migration produces identical original bytes.
        back=tuple(root/f'back-{r}'/'proof.rup' for r in range(P))
        run(P,lambda comm:transport_rup_shards_dev(c.n,len(c.clauses),((j,b[j]) for j in range(comm.Get_rank(),Q,P)),back[comm.Get_rank()],model_sha256=key,depth=d,task=t,proof_count=K,old_ranks=Q,comm=comm,block_records=1),alltoall=True)
        assert all(x.read_bytes()==y.read_bytes() for x,y in zip(a,back))
    bad=root/'bad.rup';a[0].write_bytes(a[0].read_bytes()[:-1])
    badpaths=tuple(root/f'bad-{r}'/'proof.rup' for r in range(Q))
    with pytest.raises(ValueError):run(Q,lambda comm:transport_rup_shards_dev(c.n,len(c.clauses),((j,a[j]) for j in range(comm.Get_rank(),P,Q)),badpaths[comm.Get_rank()],model_sha256=key,depth=d,task=t,proof_count=K,old_ranks=P,comm=comm,block_records=1),alltoall=True)
    assert not any(p.exists() for p in badpaths)


def test_partitioned_proof_rejection(tmp_path):
    c=CNFDEV(1,[(1,)],clause_count=1);key=_identity(c,0)[0]
    paths=shard_rup_proof_dev(c,[(0,0)],tmp_path/'false',depth=0,task=0,ranks=3,proof_count=1)
    def run_check(comm,mutate=False):
        r=comm.Get_rank();rows=[(0,0 if mutate else 1,0)] if r==0 else []
        return verify_partitioned_cnf_rup_dev(1,1,rows,paths[r],model_sha256=key,depth=0,task=0,proof_count=1,comm=comm,block_records=1)
    assert not any(run(3,run_check))
    with pytest.raises(ValueError,match='digest mismatch'):run(3,lambda comm:run_check(comm,True))
    # Empty CNF + contradictory prefix-independent proof must not pass.
    c=CNFDEV(0,[],clause_count=0);key=_identity(c,0)[0];p=shard_rup_proof_dev(c,[(0,0)],tmp_path/'empty',depth=0,task=0,ranks=1,proof_count=1)[0]
    assert not verify_partitioned_cnf_rup_dev(0,0,[],p,model_sha256=key,depth=0,task=0,proof_count=1)


def test_width_discovery():
    rng=Random(8502)
    for _ in range(140):
        n=rng.randrange(0,10);e=[(i,j) for i in range(n) for j in range(i+1,n) if rng.random()<.45];g=GraphCSRDEV(n,e,edge_count=len(e),directed=False);ref=exact_treewidth_dev(g);k=rng.randrange(n+1)
        z=discover_bounded_width_dev(g,k)
        assert z.status==('YES' if ref.width<=k else 'NO')
        if z.status=='YES':assert verify_width_discovery_dev(g,z) and (n==0 or not verify_width_discovery_dev(g,replace(z,order=z.order[:-1])))
    n=2000;g=GraphCSRDEV(n,((i,(i+1)%n) for i in range(n)),edge_count=n,directed=False)
    z=discover_bounded_width_dev(g,2);assert z.status=='YES' and verify_width_discovery_dev(g,z)
    assert discover_bounded_width_dev(g,2,max_work=1).status=='LIMIT'


def test_real_mpi_partitioned_proof(tmp_path):
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('real MPI required')
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;r=comm.Get_rank();P=comm.Get_size()
    c=CNFDEV(2,[(1,),(-1,)],clause_count=2);key=_identity(c,0)[0]
    # Source proof generated only on its old owner; per-process temporary path.
    old=tmp_path/'old.rup'
    if r==0:write_rank_owned_rup_shard_dev(c,[(0,0,0)],old,depth=0,task=0,rank=0,ranks=1,proof_count=1)
    dst=tmp_path/f'new-{r}.rup'
    transport_rup_shards_dev(2,2,[(0,old)] if r==0 else [],dst,model_sha256=key,depth=0,task=0,proof_count=1,old_ranks=1,comm=comm)
    assert verify_partitioned_cnf_rup_dev(2,2,((i,*c.clauses[i]) for i in range(r,2,P)),dst,model_sha256=key,depth=0,task=0,proof_count=1,comm=comm)


def test_lindblad_taylor_enclosure():
    import numpy as np
    from scipy.linalg import expm
    from fractions import Fraction as F
    from decimal import Decimal,localcontext
    # Amplitude damping of excited state: exact exp(-t), analytic bounds.
    with localcontext() as ctx:
        ctx.prec=70
        for t in (F(0),F(1,5),F(1),F(3)):
            z=lindblad_taylor_enclosure_dev([[0,0],[0,1]],[[0,0],[0,0]],[[[0,1],[0,0]]],t,dimension=2)
            exact=F((-Decimal(t.numerator)/Decimal(t.denominator)).exp());assert z.density[1][1].real.lower<=exact<=z.density[1][1].real.upper
            assert z.density[0][0].real.lower<=1-exact<=z.density[0][0].real.upper
            assert z.truncation_bound<=F(1,10**12)
    rng=Random(8503)
    # Independent dense Liouville diagnostic (not the proof path).
    for _ in range(30):
        n=2;H=[[F(rng.randrange(-2,3),4), (F(rng.randrange(-2,3),4),F(1,4))],[0,F(rng.randrange(-2,3),4)]];H[1][0]=(H[0][1][0],-H[0][1][1]);L=[[F(rng.randrange(-2,3),4) for j in range(n)] for i in range(n)];rho=[[F(1,2),(F(0),F(1,2))],[(F(0),F(-1,2)),F(1,2)]];t=F(rng.randrange(1,5),4)
        z=lindblad_taylor_enclosure_dev(rho,H,[L],t,dimension=n,tolerance=F(1,10**11))
        conv=lambda a:np.array([[complex(float(x[0]),float(x[1])) if isinstance(x,tuple) else complex(float(x)) for x in row] for row in a]);A=conv(H);B=conv(L);R=conv(rho);G=B.conj().T@B
        def rhs(x):return -1j*(A@x-x@A)+B@x@B.conj().T-(G@x+x@G)/2
        M=np.stack([rhs(e.reshape(n,n)).ravel() for e in np.eye(n*n)],axis=1);ref=(expm(float(t)*M)@R.ravel()).reshape(n,n)
        for i in range(n):
            for j in range(n):
                v=z.density[i][j];assert float(v.real.lower)-1e-13<=ref[i,j].real<=float(v.real.upper)+1e-13;assert float(v.imag.lower)-1e-13<=ref[i,j].imag<=float(v.imag.upper)+1e-13
    for rho in ([[1,1],[1,0]],[[2,0],[0,-1]]):
        with pytest.raises(ValueError,match='PSD'):lindblad_taylor_enclosure_dev(rho,[[0,0],[0,0]],[],1,dimension=2)
    with pytest.raises(ValueError,match='work'):lindblad_taylor_enclosure_dev([[1,0],[0,0]],[[0,1],[1,0]],[],1,dimension=2,max_work=1)
