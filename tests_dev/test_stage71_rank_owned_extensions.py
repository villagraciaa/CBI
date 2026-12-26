from fractions import Fraction as F
from random import Random
from itertools import product
from math import comb
from dataclasses import replace
import pytest
from certified_intervals import (CNFDEV,solve_watched_cdcl_dev,verify_cdcl_dev,
    write_rank_owned_rup_shard_dev,verify_rank_owned_rup_dev,polynomial_stokes_segment_dev,
    affine_stokes_segment_dev,distributed_multilayer_shortest_dev,verify_distributed_multilayer_shortest_dev,multilayer_shortest_dev)
from certified_intervals.stage71_acceleration_dev import _prefix_cnf
from test_stage71_persistent import run


def shards(c,proof,root,P,d=0,t=0):
    paths=[root/f'rank-{r}'/'proof' for r in range(P)]
    for r,p in enumerate(paths):
        write_rank_owned_rup_shard_dev(c,((i,*proof[i]) for i in range(r,len(proof),P)),p,depth=d,task=t,rank=r,ranks=P,proof_count=len(proof))
    return paths


def test_rank_owned_rup(tmp_path):
    rng=Random(8301)
    for k in range(24):
        n=rng.randrange(1,6);clauses=[tuple(j+1 if not x>>j&1 else -j-1 for j in range(n)) for x in range(1<<n)];rng.shuffle(clauses)
        c=CNFDEV(n,clauses,clause_count=len(clauses));d=rng.randrange(n+1);t=rng.randrange(1<<d);prefix=_prefix_cnf(c,d,t,2**28)
        result=solve_watched_cdcl_dev(prefix);assert result.status=='UNSAT' and verify_cdcl_dev(prefix,result)
        P=rng.randrange(1,6);paths=shards(c,result.proof,tmp_path/str(k),P,d,t)
        assert all(run(P,lambda comm:verify_rank_owned_rup_dev(c,paths[comm.Get_rank()],depth=d,task=t,proof_count=len(result.proof),comm=comm,block_records=1+k%4)))
    # Empty ownership, physically independent rank-local file paths, digest rejection.
    c=CNFDEV(1,[(1,),(-1,)],clause_count=2);paths=shards(c,((0,0),),tmp_path/'tiny',4)
    assert all(run(4,lambda comm:verify_rank_owned_rup_dev(c,paths[comm.Get_rank()],depth=0,task=0,proof_count=1,comm=comm)))
    p=paths[-1];p.write_bytes(p.read_bytes()[:-1]);
    with pytest.raises(ValueError):run(4,lambda comm:verify_rank_owned_rup_dev(c,paths[comm.Get_rank()],depth=0,task=0,proof_count=1,comm=comm))
    # Structurally valid but logically false UNSAT, and incompatible model identity.
    c=CNFDEV(2,[(1,2)],clause_count=1);p=shards(c,((0,0),),tmp_path/'false',1)[0]
    assert not verify_rank_owned_rup_dev(c,p,depth=0,task=0,proof_count=1)
    with pytest.raises(ValueError):verify_rank_owned_rup_dev(c,p,depth=0,task=0,proof_count=1,max_word_work=1)
    with pytest.raises(ValueError):verify_rank_owned_rup_dev(CNFDEV(2,[(-1,2)],clause_count=1),p,depth=0,task=0,proof_count=1)
    with pytest.raises(FileExistsError):write_rank_owned_rup_shard_dev(c,[(0,0,0)],p,depth=0,task=0,rank=0,ranks=1,proof_count=1)


def test_polynomial_stokes():
    rng=Random(8302);zero=(0,0,0)
    for k in range(50):
        d=k%17;j=[F(rng.randrange(10),8) for _ in range(d+1)];h=F(rng.randrange(5),4)
        control=[((x,0,0,0),0,zero,zero) for x in j]
        z=polynomial_stokes_segment_dev((1,0,0,0),control,h,degree=d)
        exact=1+h*sum(j)/(d+1)
        assert z.stokes[0].lower<=exact<=z.stokes[0].upper
        assert all(x.lower<=0<=x.upper for x in z.stokes[1:])
    # Known uniform generator perturbation: constant emission offset eps.
    e=F(1,10**9);z=polynomial_stokes_segment_dev((0,0,0,0),[((0,0,0,0),0,zero,zero)],1,degree=0,tolerance=F(1,10**7),coefficient_error=e)
    assert z.stokes[0].lower<=e<=z.stokes[0].upper and z.coefficient_error_bound>=e
    with pytest.raises(ValueError):polynomial_stokes_segment_dev((0,0,0,0),[((0,0,0,0),0,zero,zero)],1,degree=0,coefficient_error=e)
    with pytest.raises(ValueError):polynomial_stokes_segment_dev((1,0,0,0),[((0,1,0,0),0,zero,zero)],1,degree=0)


def test_noncommuting_stokes():
    import numpy as np
    from scipy.integrate import solve_ivp
    rng=Random(8303);s=(2,F(1,4),F(1,5),0)
    for k in range(25):
        d=1+k%4;h=F(1,2);controls=[]
        for _ in range(d+1):controls.append(((1,F(1,4),0,0),F(1,2),tuple(F(rng.randrange(-2,3),16) for _ in range(3)),tuple(F(rng.randrange(-3,4),4) for _ in range(3))))
        z=polynomial_stokes_segment_dev(s,controls,h,degree=d,tolerance=F(1,10**9))
        def rhs(x,y):
            weights=np.array([comb(d,i)*x**i*(1-x)**(d-i) for i in range(d+1)])
            j=weights@np.array([q[0] for q in controls],float);a=weights@np.array([q[1] for q in controls],float);u=weights@np.array([q[2] for q in controls],float);w=weights@np.array([q[3] for q in controls],float)
            return float(h)*np.r_[j[0]-a*y[0]-u@y[1:],j[1:]-a*y[1:]-u*y[0]+np.cross(w,y[1:])]
        ref=solve_ivp(rhs,(0,1),np.asarray(s,float),rtol=1e-12,atol=1e-13,method='DOP853').y[:,-1]
        assert all(float(v.lower)-2e-12<=x<=float(v.upper)+2e-12 for v,x in zip(z.stokes,ref))
        if d==1:
            j,a,u,w=zip(*controls);q=affine_stokes_segment_dev(s,*j,*a,*u,*w,h)
            assert all(v.lower<=b.upper and b.lower<=v.upper for v,b in zip(z.stokes,q.stokes))


def test_distributed_multilayer():
    rng=Random(8304)
    for k in range(35):
        n=rng.randrange(1,5);l=rng.randrange(1,4);P=rng.randrange(1,5);edges=[(rng.randrange(n),rng.randrange(l),rng.randrange(n),rng.randrange(l),rng.randrange(10)) for _ in range(rng.randrange(25))];roots=[(0,0)];m=len(edges)
        ref=multilayer_shortest_dev(n,l,edges,roots,edge_count=m)
        def worker(c):
            e=[(i,*edges[i]) for i in range(c.Get_rank(),m,P)];r=distributed_multilayer_shortest_dev(n,l,e,roots,edge_count=m,comm=c)
            assert verify_distributed_multilayer_shortest_dev(n,l,e,roots,r,edge_count=m,comm=c)
            bad=replace(r,costs=(1,*r.costs[1:]));assert not verify_distributed_multilayer_shortest_dev(n,l,e,roots,bad,edge_count=m,comm=c)
            return r
        assert all(x==ref for x in run(P,worker))


def test_real_mpi_rank_owned_rup():
    import os,tempfile
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('MPI launch required')
    from mpi4py import MPI
    c=MPI.COMM_WORLD;r=c.Get_rank();P=c.Get_size();model=CNFDEV(2,[(1,2),(-1,2),(1,-2),(-1,-2)],clause_count=4);proof=solve_watched_cdcl_dev(model).proof
    with tempfile.TemporaryDirectory() as root:
        p=os.path.join(root,'local.rup');write_rank_owned_rup_shard_dev(model,((i,*proof[i]) for i in range(r,len(proof),P)),p,depth=0,task=0,rank=r,ranks=P,proof_count=len(proof))
        assert verify_rank_owned_rup_dev(model,p,depth=0,task=0,proof_count=len(proof),comm=c)


def test_watched_array_proposals():
    import numpy as np
    from certified_intervals.stage71_acceleration_dev import _solve_watched_cdcl
    from certified_intervals.gpu_watched_cdcl_dev import _array_watch_proposer
    rng=Random(8305)
    for k in range(120):
        n=rng.randrange(1,9);cs=[tuple(rng.choice((-1,1))*rng.randrange(1,n+1) for _ in range(rng.randrange(5))) for _ in range(rng.randrange(24))]
        c=CNFDEV(n,cs,clause_count=len(cs));z=_solve_watched_cdcl(c,max_clause_visits=100000,max_learned=1000,max_workspace_bytes=2**28,proposer=_array_watch_proposer(np,1+k%7))
        expected=any(all(p&x or q&~x for p,q in c.clauses) for x in range(1<<n))
        assert z.status==('SAT' if expected else 'UNSAT') and verify_cdcl_dev(c,z)
    # Multiword masks, stale/missing hints and unit/conflict preservation.
    n=129;cs=[(-1,65,129),(-65,129),(-129,),(1,)];c=CNFDEV(n,cs,clause_count=len(cs))
    for prop in (_array_watch_proposer(np,2),lambda *a:{},lambda db,watch,bucket,*a:{i:0 for i in bucket}):
        z=_solve_watched_cdcl(c,max_clause_visits=100000,max_learned=1000,max_workspace_bytes=2**28,proposer=prop);assert z.status=='UNSAT' and verify_cdcl_dev(c,z)


def test_real_gpu_watched():
    import os
    if os.environ.get('CBI_TEST_CUDA')!='1':pytest.skip('CUDA required')
    from certified_intervals import solve_gpu_watched_cdcl_dev
    c=CNFDEV(129,[(-1,65,129),(-65,129),(-129,),(1,)],clause_count=4)
    z=solve_gpu_watched_cdcl_dev(c,tile_rows=2);assert z.status=='UNSAT' and verify_cdcl_dev(c,z)
