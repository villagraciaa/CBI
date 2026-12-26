from dataclasses import replace
from random import Random
from pathlib import Path
import os
import pytest
from certified_intervals import CNFDEV, message_prefix_cdcl_dev, verify_message_prefix_cdcl_dev
from certified_intervals.stage71_message_search_dev import _schedule
from test_stage71_persistent import run


def test_message_live_migration(tmp_path):
    # Only home zero owns hard prefixes; other homes finish short contradictions.
    d=3;n=6;P=3;clauses=[]
    for t in range(1<<d):
        prefix=tuple(-(j+1) if t>>j&1 else j+1 for j in range(d))
        if t%P:clauses.append(prefix)
        else:
            for x in range(1<<(n-d)):
                clauses.append(prefix+tuple(-(j+1) if x>>(j-d)&1 else j+1 for j in range(d,n)))
    c=CNFDEV(n,clauses,clause_count=len(clauses))
    roots=[tmp_path/f'local-{i}' for i in range(P)]
    def go(comm,epochs):return message_prefix_cdcl_dev(c,roots[comm.Get_rank()],depth=d,comm=comm,max_epochs=epochs,max_transitions=1)
    a=run(P,lambda comm:go(comm,2),alltoall=True);assert all(x==a[0] for x in a);assert a[0].status=='LIMIT'
    before=list(tmp_path.rglob('*.trail'));assert before
    b=run(P,lambda comm:go(comm,100),alltoall=True);assert all(x==b[0] for x in b);z=b[0]
    assert z.status=='UNSAT' and z.completed==8 and z.migrations>0 and z.migrated_live>0
    assert all(run(P,lambda comm:verify_message_prefix_cdcl_dev(c,roots[comm.Get_rank()],z,comm=comm),alltoall=True))
    files=list(tmp_path.rglob('*.proof'));assert len(files)==8
    hashes={p:p.read_bytes() for p in files}
    q=run(P,lambda comm:go(comm,0),alltoall=True);assert q[0].status=='UNSAT' and q[0].dispatches==0;assert hashes=={p:p.read_bytes() for p in files}
    assert not any(run(P,lambda comm:verify_message_prefix_cdcl_dev(c,roots[comm.Get_rank()],replace(z,completed=7),comm=comm),alltoall=True))
    p=files[0];data=p.read_bytes();p.write_bytes(data[:-1]+bytes([data[-1]^1]));assert not any(run(P,lambda comm:verify_message_prefix_cdcl_dev(c,roots[comm.Get_rank()],z,comm=comm),alltoall=True))
    print('migration',z)


def test_message_exhaustive(tmp_path):
    rng=Random(8801)
    for i in range(40):
        n=rng.randrange(1,7);d=rng.randrange(min(n,3)+1);P=rng.randrange(1,5)
        clauses=[tuple(rng.choice((-1,1))*rng.randrange(1,n+1) for _ in range(rng.randrange(1,4))) for _ in range(rng.randrange(20))]
        c=CNFDEV(n,clauses,clause_count=len(clauses));ref=any(all(p&x or q&~x for p,q in c.clauses) for x in range(1<<n));root=tmp_path/str(i)
        z=run(P,lambda comm:message_prefix_cdcl_dev(c,root/str(comm.Get_rank()),depth=d,comm=comm,max_transitions=1),alltoall=True);assert all(x==z[0] for x in z);assert z[0].status==('SAT' if ref else 'UNSAT')
        assert all(run(P,lambda comm:verify_message_prefix_cdcl_dev(c,root/str(comm.Get_rank()),z[0],comm=comm),alltoall=True))
    assert _schedule(((0,3,6),(),()))==((0,0),(0,3),(0,6))
    with pytest.raises((MemoryError,ValueError)):message_prefix_cdcl_dev(c,tmp_path/'cap',max_workspace_bytes=100)


def test_message_mpi(tmp_path):
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('real MPI opt-in')
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;r=comm.Get_rank()
    # tmp_path may differ across ranks; deliberately no shared path assumption.
    c=CNFDEV(3,[(1,),(-1,)],clause_count=2)
    z=message_prefix_cdcl_dev(c,tmp_path/f'rank{r}',depth=2,comm=comm,max_transitions=1)
    assert z.status=='UNSAT' and verify_message_prefix_cdcl_dev(c,tmp_path/f'rank{r}',z,comm=comm)


def test_message_corruption_and_resume(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from test_stage71_optimization import _Group
    n=5;d=1;P=2
    clauses=[tuple(-(j+1) if x>>j&1 else j+1 for j in range(n)) for x in range(1<<n)]
    c=CNFDEV(n,clauses,clause_count=len(clauses))
    roots=[tmp_path/f'local-{i}' for i in range(P)]
    def go(comm,epochs):return message_prefix_cdcl_dev(c,roots[comm.Get_rank()],depth=d,comm=comm,max_epochs=epochs,max_transitions=1)
    z=run(P,lambda comm:go(comm,1),alltoall=True);assert z[0].status=='LIMIT'
    before={p:p.read_bytes() for p in tmp_path.rglob('*.trail')};assert len(before)==2
    group=_Group(P)
    def worker(r):
        comm=group.comm(r);calls=0
        def alltoall(out):
            nonlocal calls
            calls+=1
            if calls==1 and r==0:
                t,b=out[0];assert isinstance(b,bytes);out[0]=(t,b[:-1]+bytes([b[-1]^1]))
            return [x[r] for x in comm.allgather(out)]
        comm.alltoall=alltoall
        with pytest.raises(ValueError,match='checkpoint checksum'):go(comm,2)
    with ThreadPoolExecutor(max_workers=P) as pool:list(pool.map(worker,range(P)))
    assert before=={p:p.read_bytes() for p in tmp_path.rglob('*.trail')}
    z=run(P,lambda comm:go(comm,100),alltoall=True);assert z[0].status=='UNSAT'
