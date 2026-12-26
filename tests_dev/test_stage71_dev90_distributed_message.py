from pathlib import Path
from hashlib import sha256
import struct
import pytest
from certified_intervals import (CNFDEV,message_prefix_cdcl_dev,verify_message_prefix_cdcl_dev,
    distributed_reshard_message_prefix_cdcl_dev,reshard_message_prefix_cdcl_dev)
from test_stage71_persistent import run


def fixture():
    n=6;d=3
    clauses=[tuple(-(j+1) if x>>j&1 else j+1 for j in range(n)) for x in range(1<<n)]
    return CNFDEV(n,clauses,clause_count=len(clauses)),d


def roots(base,n):return [base/str(i) for i in range(n)]
def local(roots,comm):return {i:roots[i] for i in range(comm.Get_rank(),len(roots),comm.Get_size())}
def files(roots):return {p:p.read_bytes() for r in roots for p in r.rglob('*.trail')}|{p:p.read_bytes() for r in roots for p in r.rglob('*.proof')}
def go(c,d,roots,epochs):return run(len(roots),lambda x:message_prefix_cdcl_dev(c,roots[x.Get_rank()],depth=d,comm=x,max_epochs=epochs,max_transitions=1),alltoall=True)[0]
def migrate(c,d,src,dst,R,b=2):
    z=run(R,lambda x:distributed_reshard_message_prefix_cdcl_dev(c,local(src,x),local(dst,x),source_ranks=len(src),destination_ranks=len(dst),depth=d,comm=x,batch_tasks=b),alltoall=True)
    assert all(q==z[0] for q in z);return z[0]


def test_distributed_reshard(tmp_path):
    c,d=fixture();src=roots(tmp_path/'src',3);dst=roots(tmp_path/'dst',5);reference=roots(tmp_path/'reference',5)
    assert go(c,d,src,1).status=='LIMIT';before=files(src);assert len(before)==3
    z=migrate(c,d,src,dst,4);assert (z.trails,z.missing,z.copied)==(3,5,3)
    assert migrate(c,d,src,dst,2).reused==3
    reshard_message_prefix_cdcl_dev(c,src,reference,depth=d)
    assert sorted(p.read_bytes() for p in files(dst))==sorted(p.read_bytes() for p in files(reference))
    q=go(c,d,dst,100);assert q.status=='UNSAT' and q.completed==8
    assert all(run(5,lambda x:verify_message_prefix_cdcl_dev(c,dst[x.Get_rank()],q,comm=x),alltoall=True))
    back=roots(tmp_path/'back',1);assert migrate(c,d,dst,back,3,1).proofs==8
    q=message_prefix_cdcl_dev(c,back[0],depth=d,max_epochs=0);assert q.status=='UNSAT' and q.dispatches==0 and verify_message_prefix_cdcl_dev(c,back[0],q)
    assert files(src)==before


def test_late_corruption_preflight(tmp_path):
    c,d=fixture();src=roots(tmp_path/'src',3);dst=roots(tmp_path/'dst',4);assert go(c,d,src,100).status=='UNSAT'
    p=next(p for p in files(src) if p.name=='0007.proof');a=p.read_bytes();p.write_bytes(a[:-1]+bytes([a[-1]^1]))
    with pytest.raises(ValueError):migrate(c,d,src,dst,2,1)
    assert not any(r.exists() for r in dst)
    p.write_bytes(a);assert migrate(c,d,src,dst,2,1).copied==8
    q=next(p for p in files(dst) if p.name=='0007.proof');a=q.read_bytes();q.write_bytes(a[:-1]+bytes([a[-1]^1]));before=files(dst)
    with pytest.raises(ValueError):migrate(c,d,src,dst,2,1)
    assert files(dst)==before


def test_semantically_forged_return_never_committed(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from test_stage71_optimization import _Group
    c,d=fixture();P=3;src=roots(tmp_path/'src',P);assert go(c,d,src,1).status=='LIMIT';before=files(src);g=_Group(P)
    def worker(rank):
        x=g.comm(rank);calls=0
        def exchange(out):
            nonlocal calls
            calls+=1
            if calls==2 and rank==0:
                t,kind,data=out[0];assert kind=='LIMIT';body=bytearray(data[32:]);n,num,K=struct.unpack_from('<IIQ',body,32);assert num>0
                w=max(1,(n+7)//8);start=48+2*w*K
                # Change first decision level to zero, with a valid checksum.
                struct.pack_into('<I',body,start+4,0xffffffff);out[0]=(t,kind,sha256(body).digest()+body)
            return [a[rank] for a in x.allgather(out)]
        x.alltoall=exchange
        with pytest.raises(ValueError):message_prefix_cdcl_dev(c,src[rank],depth=d,comm=x,max_epochs=1,max_transitions=1)
    with ThreadPoolExecutor(max_workers=P) as pool:list(pool.map(worker,range(P)))
    assert files(src)==before
    assert go(c,d,src,100).status=='UNSAT'


def test_real_mpi_distributed_reshard(tmp_path):
    import os
    if os.environ.get('CBI_STAGE71_MPI_TEST')!='1':pytest.skip('real MPI opt-in')
    from mpi4py import MPI
    x=MPI.COMM_WORLD;P=x.Get_size();r=x.Get_rank();c,d=fixture()
    src=tmp_path/'src';dst=tmp_path/'dst'
    a=message_prefix_cdcl_dev(c,src,depth=d,comm=x,max_epochs=1,max_transitions=1);assert a.status=='LIMIT'
    z=distributed_reshard_message_prefix_cdcl_dev(c,{r:src},{i:dst/str(i) for i in range(r,P+1,P)},source_ranks=P,destination_ranks=P+1,depth=d,comm=x,batch_tasks=2)
    assert z.trails>0 and z.copied==z.trails+z.proofs
