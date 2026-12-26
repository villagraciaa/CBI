from fractions import Fraction as F
from random import Random
from itertools import product
from dataclasses import replace
import pytest
from certified_intervals import *
from certified_intervals.stage71_acceleration_dev import _prefix_cnf
from test_stage71_persistent import run


def test_proof_resharding(tmp_path):
    rng=Random(8401)
    for k in range(30):
        n=rng.randrange(1,6);cs=[tuple(j+1 if not x>>j&1 else -j-1 for j in range(n)) for x in range(1<<n)]
        c=CNFDEV(n,cs,clause_count=len(cs));d=rng.randrange(n+1);t=rng.randrange(1<<d)
        z=solve_watched_cdcl_dev(_prefix_cnf(c,d,t,2**28));assert z.status=='UNSAT';K=len(z.proof)
        P=rng.randrange(1,7);Q=rng.randrange(1,7)
        root=tmp_path/str(k);a=shard_rup_proof_dev(c,iter(z.proof),root/'old',depth=d,task=t,ranks=P,proof_count=K,max_open_files=1)
        b=reshard_rup_proof_dev(c,a,root/'new',depth=d,task=t,old_ranks=P,new_ranks=Q,proof_count=K,block_records=2,max_open_files=2)
        assert all(run(Q,lambda comm:verify_rank_owned_rup_dev(c,b[comm.Get_rank()],depth=d,task=t,proof_count=K,comm=comm,block_records=2)))
        a2=reshard_rup_proof_dev(c,b,root/'back',depth=d,task=t,old_ranks=Q,new_ranks=P,proof_count=K,block_records=1)
        assert all(x.read_bytes()==y.read_bytes() for x,y in zip(a,a2))
    # Invalid input must not publish a destination.
    a[0].write_bytes(a[0].read_bytes()[:-1]);dst=root/'invalid'
    with pytest.raises(ValueError):reshard_rup_proof_dev(c,a,dst,depth=d,task=t,old_ranks=P,new_ranks=Q,proof_count=K)
    assert not dst.exists()
    with pytest.raises(ValueError):shard_rup_proof_dev(c,(*z.proof,None),dst,depth=d,task=t,ranks=P,proof_count=K)
    assert not dst.exists()
    with pytest.raises(FileExistsError):shard_rup_proof_dev(c,z.proof,root/'old',depth=d,task=t,ranks=P,proof_count=K)
    with pytest.raises(ValueError):shard_rup_proof_dev(c,z.proof,dst,depth=d,task=t,ranks=P,proof_count=K,max_disk_bytes=1)


def test_width_dp():
    rng=Random(8402)
    for _ in range(150):
        n=rng.randrange(0,10);e=[(i,j) for i in range(n) for j in range(i+1,n) if rng.random()<.35];a=[rng.randrange(10) for i in range(n)];o=list(range(n));rng.shuffle(o)
        g=GraphCSRDEV(n,e,directed=False,edge_count=len(e));z=width_independent_set_dev(g,a,o,max_width=10)
        ref=max(sum(a[i] for i in range(n) if b>>i&1) for b in range(1<<n) if all(not(b>>i&1 and b>>j&1) for i,j in e))
        assert z.value==ref and verify_width_independent_set_dev(g,a,o,z,max_width=10)
        assert not verify_width_independent_set_dev(g,a,o,replace(z,value=z.value+1),max_width=10)
    n=10001;g=GraphCSRDEV(n,((i,i+1) for i in range(n-1)),directed=False,edge_count=n-1)
    z=width_independent_set_dev(g,[1]*n,range(n),max_width=1)
    assert z.value==5001 and verify_width_independent_set_dev(g,[1]*n,range(n),z,max_width=1)
    bad=replace(z,tables=((99,99),*z.tables[1:]));assert not verify_width_independent_set_dev(g,[1]*n,range(n),bad,max_width=1)
    with pytest.raises(ValueError):width_independent_set_dev(g,[1]*n,range(n),max_width=0)


def test_markov_confidence():
    # Exhaustive finite path probabilities: exact simultaneous coverage,
    # any initial state. Small N yields wide radii (conservatism is expected).
    for p,q in [(F(1,4),F(1,3)),(F(0),F(1)),(F(1),F(1)),(F(1,2),F(1,2))]:
        P=((1-p,p),(q,1-q));pi=(q/(p+q),p/(p+q));tau=abs(1-p-q)
        for start in (0,1):
            fail=F(0);N=8
            for tail in product(range(2),repeat=N):
                path=(start,*tail);prob=F(1)
                for u,v in zip(path,path[1:]):prob*=P[u][v]
                z=markov_transition_confidence_dev(path,states=2,transition_count=N,stationary_counts=(1,1))
                if any(sum(abs(a-b) for a,b in zip(row,true))/2>r for row,true,r in zip(z.estimated_rows,P,z.row_tv_radii)) or tau>z.contraction_upper or abs(pi[0]-F(1,2))>z.stationary_error:fail+=prob
            assert fail<=F(1,20)
    # Deterministic repeated balanced transition path, all four edges equally sampled.
    N=40000;z=markov_transition_confidence_dev((i%4 in (2,3) and 1 or 0 for i in range(N+1)),states=2,transition_count=N,stationary_counts=(1,1))
    assert z.contraction_upper<F(1,10) and z.stationary_error<F(1,10) and z.stationary_entropy.upper>=1
    z=markov_transition_confidence_dev([0,0,0],states=2,transition_count=2,stationary_counts=(1,0));assert z.row_tv_radii[1]==1 and z.stationary_error==1
    z=markov_transition_confidence_dev([0,0],states=1,transition_count=1,stationary_counts=(1,));assert z.stationary_error==0 and z.stationary_entropy.upper==0
    with pytest.raises(ValueError):markov_transition_confidence_dev([0,0,0],states=2,transition_count=1)


def test_peer_search(tmp_path):
    rng=Random(8403)
    for i in range(20):
        n=rng.randrange(1,6);cs=[tuple(rng.choice((-1,1))*rng.randrange(1,n+1) for _ in range(rng.randrange(4))) for _ in range(rng.randrange(20))];c=CNFDEV(n,cs,clause_count=len(cs));d=min(n,2);root=tmp_path/str(i)
        run(3,lambda comm:peer_trail_prefix_cdcl_dev(c,root,depth=d,comm=comm,max_dispatches_per_rank=1,max_transitions=1,max_learned=100))
        z=run(2,lambda comm:peer_trail_prefix_cdcl_dev(c,root,depth=d,comm=comm,max_transitions=2,max_learned=100));assert all(x==z[0] for x in z)
        assert z[0].status==('SAT' if any(all(p&x or q&~x for p,q in c.clauses) for x in range(1<<n)) else 'UNSAT')
        assert verify_persistent_prefix_cdcl_dev(c,root,z[0],max_learned=100)
    # Force a task to be unavailable under a real local lock; then recover.
    import fcntl
    from certified_intervals.stage71_persistent_dev import _identity
    c=CNFDEV(1,[(1,),(-1,)],clause_count=2);root=tmp_path/'locked';folder=root/_identity(c,0)[0];folder.mkdir(parents=True)
    with (folder/'0000.lease').open('a+b') as f:
        fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert peer_trail_prefix_cdcl_dev(c,root,depth=0,max_learned=100).status=='LIMIT'
    assert peer_trail_prefix_cdcl_dev(c,root,depth=0,max_learned=100).status=='UNSAT'


def test_accelerated_heat():
    rng=Random(8404)
    for k in range(40):
        n=rng.randrange(2,6);t=[rng.randrange(1,8) for _ in range(n)];c=[rng.randrange(1,5) for _ in range(n)];e=[(i,j,F(rng.randrange(4),3),F(rng.randrange(4),100)) for i in range(n) for j in range(i+1,n) if rng.random()<.7];h=F(rng.randrange(1,5),4)
        ref=implicit_radiative_heat_dev(t,c,e,h,edge_count=len(e),tolerance=F(1,10**7),max_rational_bits=4096)
        z=accelerated_implicit_radiative_heat_dev(t,c,e,h,edge_count=len(e),tolerance=F(1,10**7),max_rational_bits=4096)
        assert z.maximum_width<=F(1,10**7) and all(a<=d and b>=c for a,b,c,d in zip(z.lower,z.upper,ref.lower,ref.upper))
        assert sum(a*b for a,b in zip(c,z.lower))<=z.energy<=sum(a*b for a,b in zip(c,z.upper))
    z=accelerated_implicit_radiative_heat_dev([1,9],[1,1],[(0,1,1,F(1,100))],1000,edge_count=1,tolerance=F(1,10**7));assert z.maximum_width<=F(1,10**7)
    with pytest.raises(ValueError):accelerated_implicit_radiative_heat_dev([1,9],[1,1],[(0,1,1,F(1,100))],1000,edge_count=1,max_matvec=1)
