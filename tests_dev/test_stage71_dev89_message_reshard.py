import pytest
from certified_intervals import CNFDEV,message_prefix_cdcl_dev,verify_message_prefix_cdcl_dev,reshard_message_prefix_cdcl_dev
from test_stage71_persistent import run

def test_message_reshard_restart(tmp_path):
    n=5;d=2
    clauses=[tuple(-(j+1) if x>>j&1 else j+1 for j in range(n)) for x in range(1<<n)]
    c=CNFDEV(n,clauses,clause_count=len(clauses));src=[tmp_path/f'a{i}' for i in range(3)];dst=[tmp_path/f'b{i}' for i in range(4)]
    a=run(3,lambda comm:message_prefix_cdcl_dev(c,src[comm.Get_rank()],depth=d,comm=comm,max_epochs=1,max_transitions=1),alltoall=True)[0]
    assert a.status=='LIMIT';before={p:p.read_bytes() for root in src for p in root.rglob('*.trail')};assert len(before)==3
    z=reshard_message_prefix_cdcl_dev(c,src,dst,depth=d);assert z.trails==3 and z.missing==1 and z.copied==3
    assert reshard_message_prefix_cdcl_dev(c,src,dst,depth=d).reused==3
    b=run(4,lambda comm:message_prefix_cdcl_dev(c,dst[comm.Get_rank()],depth=d,comm=comm,max_transitions=1),alltoall=True)[0]
    assert b.status=='UNSAT' and b.completed==4
    assert all(run(4,lambda comm:verify_message_prefix_cdcl_dev(c,dst[comm.Get_rank()],b,comm=comm),alltoall=True))
    assert before=={p:p.read_bytes() for root in src for p in root.rglob('*.trail')}
    back=[tmp_path/'back'];q=reshard_message_prefix_cdcl_dev(c,dst,back,depth=d);assert q.proofs==4
    b2=message_prefix_cdcl_dev(c,back[0],depth=d,max_epochs=0);assert b2.status=='UNSAT' and b2.dispatches==0
    assert verify_message_prefix_cdcl_dev(c,back[0],b2)
    bad=[tmp_path/'bad'];p=next(iter(before));p.write_bytes(before[p][:-1]+bytes([before[p][-1]^1]))
    with pytest.raises(ValueError):reshard_message_prefix_cdcl_dev(c,src,bad,depth=d)
    assert not bad[0].exists()
    p.write_bytes(before[p])
    with pytest.raises(ValueError,match='destination final proof conflicts'):reshard_message_prefix_cdcl_dev(c,src,dst,depth=d)
