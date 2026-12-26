"""Owner-local CDCL: compare exact proof identities and replay with resident CNF."""
from pathlib import Path
from itertools import product
from dataclasses import asdict,replace
import json,shutil,sys
import pytest
from certified_intervals import (CNFDEV,DiskShardedModelDEV,RankLocalModelDEV,
    async_rank_local_prefix_cdcl_dev,verify_rank_local_prefix_cdcl_dev,
    async_peer_prefix_cdcl_dev,verify_async_peer_prefix_cdcl_dev)
from certified_intervals.stage71_paged_cnf_dev import _PagedClauseDB,_PagedCNF
from certified_intervals.stage71_persistent_dev import _identity
from certified_intervals.stage71_acceleration_dev import _prefix_cnf
from certified_intervals.trail_cdcl_dev import resume_trail_cdcl_dev
from certified_intervals.stage71_proof_search_dev import verify_cdcl_dev
from certified_intervals.stage71_async_lemmas_dev import _VerifiedRUPBank

def test_lazy_database():
    db=_PagedClauseDB(((1,0),(0,2)),((3,0),));assert list(db)==[(1,0),(0,2),(3,0)]
    assert db[0]==(1,0) and db[-1]==(3,0)
    db.append((0,0));assert db[2:]==[(3,0),(0,0)];del db[2:]
    assert list(db)==[(1,0),(0,2)]
    with pytest.raises(ValueError):del db[0:]
    with pytest.raises(IndexError):db[2]

def main(out):
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;rank=comm.rank;P=comm.size;out=Path(out).absolute()
    if rank==0:out.mkdir(parents=True)
    comm.Barrier()
    n=5
    # Exclude every Boolean assignment, no unit clauses initially.
    unsat=[tuple(i+1 if not x>>i&1 else -i-1 for i in range(n)) for x in range(1<<n)]
    cases=[('unsat',n,unsat),('sat',n,unsat[:-1]),('empty',3,[]),('empty_clause',3,[()]),('tautology',3,[(1,-1),(2,)])]
    stats={}
    for name,n,rows in cases:
        src=out/(name+'-source');loc=out/f'rank{rank}'/name;loc.mkdir(parents=True)
        if rank==0:DiskShardedModelDEV.create_cnf(src,n,rows,clause_count=len(rows),block_bytes=4,cache_bytes=260)
        comm.Barrier();shutil.copyfile(src/'manifest.json',loc/'manifest.json');meta=json.loads((loc/'manifest.json').read_text())
        for i in range(rank,len(meta['hashes']),P):shutil.copyfile(src/f'{i:08d}.bin',loc/f'{i:08d}.bin')
        comm.Barrier()
        if rank==0:shutil.rmtree(src)
        comm.Barrier()
        with RankLocalModelDEV(loc,comm=comm,expected_digest=meta['digest'],cache_bytes=260) as model:
            proofroot=loc/'proofs';cnf=CNFDEV(n,rows,clause_count=len(rows));lazy=_PagedCNF(model,cap=2**28)
            for d in range(3):
                assert _identity(cnf,d)==_identity(lazy,d)
                for t in range(1<<d):
                    a=_prefix_cnf(cnf,d,t,2**28);b=_prefix_cnf(lazy,d,t,2**28)
                    assert _identity(a,0)==_identity(b,0) and list(a.clauses)==list(b.clauses)
                    cp1=cp2=None
                    for _ in range(100):
                        z1=resume_trail_cdcl_dev(a,cp1,max_transitions=1);z2=resume_trail_cdcl_dev(b,cp2,max_transitions=1)
                        assert z1==z2
                        if z1.checkpoint is None:
                            assert verify_cdcl_dev(b,z1.result);break
                        cp1,cp2=z1.checkpoint,z2.checkpoint
                    else:raise AssertionError('quantum limit')
            kw=dict(comm=comm,depth=2,max_transitions=1,max_quanta_per_task=100,share_limit=16,proactive_share=True,max_steal_requests=64)
            # Guard the actual lazy scheduler against accidental CNF construction.
            old_init=CNFDEV.__init__
            def forbidden(*a,**k):raise AssertionError('resident CNF construction in paged path')
            CNFDEV.__init__=forbidden
            try:
                z=async_rank_local_prefix_cdcl_dev(model,proofroot,**kw)
            finally:CNFDEV.__init__=old_init
            expect='SAT' if name in ('sat','empty','tautology') else 'UNSAT'
            assert z.status==expect and verify_rank_local_prefix_cdcl_dev(model,proofroot,z,comm=comm)
            # Binary identity is cross-compatible: resident independent verifier accepts owner-local records.
            assert verify_async_peer_prefix_cdcl_dev(cnf,proofroot,z,comm=comm)
            zz=async_peer_prefix_cdcl_dev(cnf,proofroot,**{**kw,'max_quanta_per_task':0})
            assert zz.status==expect and zz.dispatches==0
            assert verify_rank_local_prefix_cdcl_dev(model,proofroot,zz,comm=comm)
            assert not verify_rank_local_prefix_cdcl_dev(model,proofroot,replace(z,model_digest='0'*64),comm=comm)
            if expect=='UNSAT':
                # Durable tampering must be rejected collectively; restore afterwards.
                files=list(proofroot.rglob('*.proof'));saved=None
                if rank==0:
                    f=files[0];saved=f.read_bytes();f.write_bytes(saved[:-1]+bytes([saved[-1]^1]))
                comm.Barrier();assert not verify_rank_local_prefix_cdcl_dev(model,proofroot,z,comm=comm)
                if rank==0:f.write_bytes(saved)
                comm.Barrier()
            cross={}
            if name=='unsat':
                base=dict(comm=comm,depth=2,max_transitions=1,max_steal_requests=0,share_limit=0)
                for label,start,end in [('paged_to_resident',lambda root,**kw:async_rank_local_prefix_cdcl_dev(model,root,**kw),lambda root,**kw:async_peer_prefix_cdcl_dev(cnf,root,**kw)),('resident_to_paged',lambda root,**kw:async_peer_prefix_cdcl_dev(cnf,root,**kw),lambda root,**kw:async_rank_local_prefix_cdcl_dev(model,root,**kw))]:
                    root=loc/label
                    partial=start(root,**base,max_quanta_per_task=1)
                    assert partial.status=='LIMIT' and partial.completed==0
                    assert list(root.rglob('*.trail'))
                    assert not verify_rank_local_prefix_cdcl_dev(model,root,partial,comm=comm)
                    final=end(root,**base,max_quanta_per_task=100)
                    assert final.status=='UNSAT' and verify_rank_local_prefix_cdcl_dev(model,root,final,comm=comm)
                    assert verify_async_peer_prefix_cdcl_dev(cnf,root,final,comm=comm)
                    cross[label]={'partial':asdict(partial),'final':asdict(final)}
                # A valid RUP clause followed by invalid geometry rolls back the entire packet.
                bank=_VerifiedRUPBank(lazy,max_clauses=16)
                cl=((1<<(n-1))-1,0)
                with pytest.raises(ValueError):bank.merge((cl,(0,0)))
                assert bank.snapshot==() and len(bank._db)==model.count
                assert bank.merge((cl,))==(cl,)
                assert bank.merge((cl,))==(cl,) and bank.last_visits==0
            stats[name]={'cross_restart':cross,'result':asdict(z),'restart':asdict(zz),'owned_bytes':model.owned_payload_bytes,'cache_used':model.cache_used_bytes,'count':model.count}
            assert model.cache_used_bytes<=260
    (out/f'rank-{rank}.json').write_text(json.dumps({'rank':rank,'ranks':P,'cases':stats,'status':'PASS'},indent=2)+'\n')
    comm.Barrier()
    if rank==0:print('RANK_LOCAL_CDCL PASS',P,flush=True)

if __name__=='__main__':main(sys.argv[1])
