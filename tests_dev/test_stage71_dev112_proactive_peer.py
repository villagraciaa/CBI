"""Real MPI proactive dissemination without stealing, plus option controls."""
from dataclasses import asdict
import json,sys,time
from pathlib import Path
from certified_intervals import CNFDEV
from certified_intervals.stage71_async_peer_dev import async_peer_prefix_cdcl_dev,verify_async_peer_prefix_cdcl_dev


def main(root):
    from mpi4py import MPI
    import certified_intervals.stage71_async_peer_dev as mod
    c=MPI.COMM_WORLD;r=c.rank;P=c.size;root=Path(root);root.mkdir(parents=True,exist_ok=True)
    n=7;rows=[tuple(i+1 if not x>>i&1 else -i-1 for i in range(n)) for x in range(1<<n)]
    model=CNFDEV(n,rows,clause_count=len(rows));own=root/f'private-{r}'
    kw=dict(comm=c,depth=3,max_transitions=1,max_steal_requests=0,share_limit=64,max_quanta_per_task=500)
    # Give MPI progress opportunities without relying on work stealing.
    old=mod.resume_shared_trail_dev
    def delay(*a,**k):
        time.sleep(.0005*(r+1));return old(*a,**k)
    mod.resume_shared_trail_dev=delay
    z=async_peer_prefix_cdcl_dev(model,own,proactive_share=True,**kw)
    assert z.status=='UNSAT' and z.completed==8 and z.steal_requests==z.migrations==0,z
    assert verify_async_peer_prefix_cdcl_dev(model,own,z,comm=c)
    if P>1:assert z.proactive_packets>0 and z.proactive_admissions>0,z
    else:assert z.proactive_packets==z.proactive_admissions==0,z
    assert z.proactive_packets<=z.proactive_clause_items<=P*(P-1)*kw['share_limit']
    assert all(x==z for x in c.allgather(z))
    restart=async_peer_prefix_cdcl_dev(model,own,proactive_share=True,**{**kw,'max_quanta_per_task':0})
    assert restart.status=='UNSAT' and restart.dispatches==restart.proactive_packets==0
    assert verify_async_peer_prefix_cdcl_dev(model,own,restart,comm=c)
    # Zero-work incomplete campaign must drain without reporting UNSAT.
    limited=async_peer_prefix_cdcl_dev(model,own/'limit',proactive_share=True,**{**kw,'max_quanta_per_task':0})
    assert limited.status=='LIMIT' and limited.completed==0
    assert not verify_async_peer_prefix_cdcl_dev(model,own/'limit',limited,comm=c)
    # Option is fail-closed, collectively, before communicator duplication.
    for bad in ({'share_limit':0},{'proactive_share':1}):
        try:async_peer_prefix_cdcl_dev(model,own/'bad',**{**kw,'proactive_share':True,**bad})
        except ValueError:pass
        else:raise AssertionError('invalid proactive option accepted')
    sat=CNFDEV(4,[(1,2),(1,-2),(-1,3)],clause_count=3)
    w=async_peer_prefix_cdcl_dev(sat,own/'sat',proactive_share=True,**kw)
    assert w.status=='SAT' and verify_async_peer_prefix_cdcl_dev(sat,own/'sat',w,comm=c)
    mixed=async_peer_prefix_cdcl_dev(model,own/'mixed',proactive_share=True,**{**kw,'max_steal_requests':4096})
    assert mixed.status=='UNSAT' and verify_async_peer_prefix_cdcl_dev(model,own/'mixed',mixed,comm=c)
    assert mixed.proactive_packets<=mixed.proactive_clause_items<=P*(P-1)*kw['share_limit']
    (root/f'rank-{r:04d}.json').write_text(json.dumps({'rank':r,'ranks':P,'result':asdict(z),'restart':asdict(restart),'limit':asdict(limited),'sat':asdict(w),'mixed':asdict(mixed),'status':'PASS'},indent=2))
    if r==0:print('PROACTIVE MPI PASS',P,z,flush=True)

if __name__=='__main__':main(sys.argv[1])
