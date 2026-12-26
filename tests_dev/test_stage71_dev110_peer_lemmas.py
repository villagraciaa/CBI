"""CPU correctness and real MPI lemma-exchange test (script mode)."""
from itertools import product
from dataclasses import asdict
from pathlib import Path
import json,sys,time
import pytest
from certified_intervals import CNFDEV
from certified_intervals.stage71_async_lemmas_dev import lift_prefix_rup_dev,merge_global_rup_dev,resume_shared_trail_dev
from certified_intervals.trail_cdcl_dev import resume_trail_cdcl_dev
from certified_intervals.stage71_acceleration_dev import _prefix_cnf
from certified_intervals.stage71_proof_search_dev import verify_cdcl_dev


def test_lift_and_reject():
    cnf=CNFDEV(2,[(1,2),(1,-2)],clause_count=2)
    # Under x1=false, empty is RUP; globally the lifted x1 unit is RUP.
    assert lift_prefix_rup_dev(cnf,1,0,((0,0),))==((1,0),)
    assert merge_global_rup_dev(cnf,(),((1,0),))==((1,0),)
    with pytest.raises(ValueError):merge_global_rup_dev(cnf,(),((0,1),))
    with pytest.raises(ValueError):merge_global_rup_dev(cnf,(),((0,0),))
    with pytest.raises(ValueError):merge_global_rup_dev(cnf,(),((1,0),),max_clause_visits=1)
    assert merge_global_rup_dev(cnf,((1,0),),((1,0),))==((1,0),)
    assert lift_prefix_rup_dev(cnf,1,1,((1,0),))==()


def test_lift_exhaustive_models():
    # Every 2-variable simple clause subset; each prefix and actual UNSAT proof.
    clauses=[tuple(i+1 if s==1 else -i-1 for i,s in enumerate(signs) if s) for signs in product((-1,0,1),repeat=2) if any(signs)]
    cases=0
    for mask in range(1<<len(clauses)):
        rows=[cl for i,cl in enumerate(clauses) if mask>>i&1];cnf=CNFDEV(2,rows,clause_count=len(rows))
        for depth in (1,2):
            for task in range(1<<depth):
                model=_prefix_cnf(cnf,depth,task,2**28);z=resume_trail_cdcl_dev(model,max_transitions=100)
                if z.result.status=='UNSAT':
                    bank=merge_global_rup_dev(cnf,(),lift_prefix_rup_dev(cnf,depth,task,z.result.proof));cases+=1
                    for x in range(4):
                        if all(p&x or q&(~x&3) for p,q in cnf.clauses):assert all(p&x or q&(~x&3) for p,q in bank)
    assert cases>0


def test_seed_and_live_trail():
    # x1=false is globally RUP, but solver's first decision is x1=true.
    # Choose a formula where x1=true does not conflict until x2 is assigned:
    # four blockers on x2,x3 when x1=true. x1=false not RUP (no units),
    # so use a different globally RUP clause that becomes unit on the trail.
    # x2 OR x3 implied by resolving x4. x1=true is unrelated; x2=true then
    # preserves it. Negative x2 OR x3 becomes unit at x2=true, forcing reset.
    cnf=CNFDEV(5,[(-2,3,4),(-2,3,-4),(5,-5)],clause_count=3)
    bank=merge_global_rup_dev(cnf,(),((4,2),))
    z=resume_trail_cdcl_dev(cnf,max_transitions=2);assert z.checkpoint is not None
    out,added,reset=resume_shared_trail_dev(cnf,z.checkpoint,bank,max_transitions=100)
    assert added==1 and reset and out.result.status=='SAT' and verify_cdcl_dev(cnf,out.result)
    z=resume_trail_cdcl_dev(cnf,max_transitions=1);assert z.checkpoint is not None
    out,added,reset=resume_shared_trail_dev(cnf,z.checkpoint,bank,max_transitions=100)
    assert added==1 and not reset and verify_cdcl_dev(cnf,out.result)
    out,added,reset=resume_shared_trail_dev(cnf,None,bank,max_transitions=100)
    assert added==1 and not reset and verify_cdcl_dev(cnf,out.result)
    with pytest.raises(ValueError):resume_trail_cdcl_dev(cnf,seed_proof=((1,0),))


def main(root):
    from mpi4py import MPI
    import certified_intervals.stage71_async_peer_dev as mod
    comm=MPI.COMM_WORLD;r=comm.rank;P=comm.size;root=Path(root);root.mkdir(parents=True,exist_ok=True)
    n=6;rows=[tuple(i+1 if not x>>i&1 else -i-1 for i in range(n)) for x in range(1<<n)]
    cnf=CNFDEV(n,rows,clause_count=len(rows));own=root/f'private-{r}'
    orig=mod.resume_shared_trail_dev
    def delay(*a,**kw):
        if r==0 and P>1:time.sleep(.005)
        return orig(*a,**kw)
    mod.resume_shared_trail_dev=delay
    kw=dict(comm=comm,depth=2,max_transitions=1,share_limit=32,max_quanta_per_task=500)
    z=mod.async_peer_prefix_cdcl_dev(cnf,own,**kw)
    assert z.status=='UNSAT' and mod.verify_async_peer_prefix_cdcl_dev(cnf,own,z,comm=comm)
    assert z.lemma_injected>0,z
    if P>1:assert z.lemma_received>0,z
    assert all(x==z for x in comm.allgather(z))
    sat=CNFDEV(4,[(1,2),(1,-2),(-1,3)],clause_count=3)
    sat_result=mod.async_peer_prefix_cdcl_dev(sat,own/"sat",**kw)
    assert sat_result.status=="SAT" and mod.verify_async_peer_prefix_cdcl_dev(sat,own/"sat",sat_result,comm=comm)
    replay=mod.async_peer_prefix_cdcl_dev(cnf,own,**{**kw,'max_quanta_per_task':0})
    assert replay.status=='UNSAT' and replay.dispatches==0 and mod.verify_async_peer_prefix_cdcl_dev(cnf,own,replay,comm=comm)
    (root/f'rank-{r:04d}.json').write_text(json.dumps({'rank':r,'ranks':P,'result':asdict(z),'restart':asdict(replay),'sat':asdict(sat_result),'status':'PASS'},indent=2))
    if r==0:print('MPI LEMMA PASS',P,z,flush=True)

if __name__=='__main__':main(sys.argv[1])
