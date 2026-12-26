"""Real MPI validation. Run as a script with a fresh output directory."""
from dataclasses import asdict, replace
from pathlib import Path
import json, sys, time
from certified_intervals import CNFDEV
from certified_intervals.stage71_async_peer_dev import async_peer_prefix_cdcl_dev, verify_async_peer_prefix_cdcl_dev


def main(root):
    from mpi4py import MPI
    import certified_intervals.stage71_async_peer_dev as mod
    comm=MPI.COMM_WORLD; rank=comm.rank; P=comm.size
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    own=root/f'private-{rank}'
    # All assignments excluded, so every prefix requires a genuine proof.
    n=6;clauses=[tuple(i+1 if not x>>i&1 else -i-1 for i in range(n)) for x in range(1<<n)]
    cnf=CNFDEV(n,clauses,clause_count=len(clauses)); records={}
    def run(cnf,directory,**kw):
        start=time.monotonic();z=async_peer_prefix_cdcl_dev(cnf,directory,comm=comm,**kw)
        assert all(x==z for x in comm.allgather(z));return z,time.monotonic()-start
    z,t=run(cnf,own/'resume',depth=2,max_quanta_per_task=0,max_transitions=1)
    assert z.status=='LIMIT' and z.dispatches==0 and z.completed==0
    records['zero_budget']={'result':asdict(z),'seconds':t}
    z,t=run(cnf,own/'resume',depth=2,max_quanta_per_task=1,max_transitions=1)
    assert z.status=='LIMIT' and z.dispatches==4 and z.completed<4, z
    records['partial']={'result':asdict(z),'seconds':t}
    z,t=run(cnf,own/'resume',depth=2,max_quanta_per_task=100,max_transitions=1)
    assert z.status=='UNSAT' and z.completed==4
    assert verify_async_peer_prefix_cdcl_dev(cnf,own/'resume',z,comm=comm)
    assert not verify_async_peer_prefix_cdcl_dev(cnf,own/'resume',replace(z,completed=3),comm=comm)
    records['restart']={'result':asdict(z),'seconds':t}
    z,t=run(cnf,own/'resume',depth=2,max_quanta_per_task=0,max_transitions=1)
    assert z.status=='UNSAT' and z.dispatches==0
    records['read_only']={'result':asdict(z),'seconds':t}
    # Skew one owner. Artificial delay only to exercise live lease migration,
    # not a benchmark; every actual solver operation is unmodified.
    original=mod.resume_trail_cdcl_dev
    def delayed(*a,**kw):
        if rank==0 and P>1:time.sleep(.01)
        return original(*a,**kw)
    mod.resume_trail_cdcl_dev=delayed
    z,t=run(cnf,own/'skew',depth=0,max_quanta_per_task=500,max_transitions=1)
    mod.resume_trail_cdcl_dev=original
    assert z.status=='UNSAT' and z.completed==1
    assert verify_async_peer_prefix_cdcl_dev(cnf,own/'skew',z,comm=comm)
    if P>1:assert z.migrations>0 and z.migrated_live>0
    records['skew']={'result':asdict(z),'seconds':t}
    # Corrupt actual home proof; all ranks must reject it collectively.
    if rank==0:
        path=next((own/'skew').rglob('*.proof')); data=path.read_bytes();path.write_bytes(data[:-1]);path.with_suffix('.corrupt').write_bytes(data[:-1])
    comm.Barrier()
    assert not verify_async_peer_prefix_cdcl_dev(cnf,own/'skew',z,comm=comm)
    records['tampered_proof_rejected']=True
    if rank==0:path.write_bytes(data)
    comm.Barrier()
    # SAT and an independent verifier, despite no early cancellation.
    sat=CNFDEV(3,[(1,2),(-1,3)],clause_count=2)
    z,t=run(sat,own/'sat',depth=1,max_quanta_per_task=100,max_transitions=2)
    assert z.status=='SAT' and verify_async_peer_prefix_cdcl_dev(sat,own/'sat',z,comm=comm)
    records['sat']={'result':asdict(z),'seconds':t}
    # Checkpoint corruption must surface on all ranks, not hang or certify.
    z,t=run(cnf,own/'badtrail',depth=0,max_quanta_per_task=1,max_transitions=1)
    assert z.status=='LIMIT'
    if rank==0:
        path=next((own/'badtrail').rglob('*.trail'));trail_data=path.read_bytes();path.write_bytes(b'bad');path.with_suffix('.corrupt').write_bytes(b'bad')
    comm.Barrier()
    try:run(cnf,own/'badtrail',depth=0,max_quanta_per_task=2,max_transitions=1)
    except ValueError:records['tampered_trail_rejected']=True
    else:raise AssertionError('corrupt trail accepted')
    if rank==0:path.write_bytes(trail_data)
    comm.Barrier()
    (root/f'rank-{rank:04d}.json').write_text(json.dumps({'rank':rank,'ranks':P,'cases':records,'status':'PASS'},indent=2))
    if rank==0:print('ASYNC PEER MPI PASS',P,records['skew']['result'],flush=True)


if __name__=='__main__':main(sys.argv[1])
