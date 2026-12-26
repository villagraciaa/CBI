from itertools import product
from pathlib import Path
import os
import tempfile
import shutil
import pytest
from certified_intervals import (DiskShardedModelDEV, RankOwnedModelDEV, TiledSATScanDEV,
    PagedShardedAsyncSearchDEV, DiskShardedAsyncSearchDEV, verify_disk_sharded_search_dev, verify_paged_sharded_search_dev, GraphCSRDEV)
from certified_intervals.disk_sharded_model_dev import _scan_batch
from certified_intervals.paged_search_dev import _block_location, _owned_bytes, _merge_scan

@pytest.mark.parametrize('n',[0,3,65,4096])
def test_tiles(tmp_path,n):
    clauses=[(),()] if n==0 else [(1,),(-1,n),(n,-n),(),(-n,),(1,-n)]
    m=DiskShardedModelDEV.create_cnf(tmp_path/'m',n,clauses,clause_count=len(clauses),block_bytes=max(2,2*((n+7)//8)),cache_bytes=4096)
    states=[(0,0)] if n==0 else [(a,b) for a,b in product((0,1,1<<(n-1)),repeat=2) if not a&b]
    ref=[tuple(x) for x in _scan_batch(m,states)]
    for rows in (1,2,3,10):
        scanner=TiledSATScanDEV(m,tile_rows=rows,batch=len(states));assert scanner(states)==ref
        with pytest.raises(ValueError):scanner(states+states)
    if n:
        with pytest.raises(ValueError):scanner([(1,1)])
    with pytest.raises(MemoryError):TiledSATScanDEV(m,max_workspace_bytes=m.logical_bytes)


def test_ownership():
    for count,rp,rb,p in product(range(20),range(1,6),(1,2,8),range(1,9)):
        nb=(count+rp-1)//rp;lengths=[_owned_bytes(count,rp,rb,r,p) for r in range(p)]
        assert sum(lengths)==count*rb and max(lengths)==lengths[0]
        seen=[0]*p
        for i in range(nb):
            r,off=_block_location(i,p,rp*rb);assert off==seen[r]
            seen[r]+=min(rp,count-i*rp)*rb
        assert seen==lengths


def test_merge_validation():
    a=[[10,10,10]];_merge_scan(a,[(2,0,1)],4,3);assert a==[[6,4,5]]
    with pytest.raises(ArithmeticError):_merge_scan(a,[(4,0,1)],4,3)
    with pytest.raises(ArithmeticError):_merge_scan(a,[],4,3)


def test_restart(tmp_path):
    c=[(1,2),(-1,),(-2,)];m=DiskShardedModelDEV.create_cnf(tmp_path/'m',2,c,clause_count=len(c));p=tmp_path/'proof';p.mkdir()
    DiskShardedAsyncSearchDEV().sat(m,p,depth=1,quantum=1,max_dispatches=1)
    r=PagedShardedAsyncSearchDEV().sat(m,p,depth=1,quantum=1)
    assert r.status==verify_paged_sharded_search_dev(m,p,depth=1).status=='UNSAT_PROOF_CHECKED_DEV'
    g=GraphCSRDEV(3,[(0,1),(1,2)],edge_count=2,directed=False);gm=DiskShardedModelDEV.create_graph(tmp_path/'g',g);q=tmp_path/'graphproof';q.mkdir()
    r=PagedShardedAsyncSearchDEV().clique(gm,q);assert r.lower==r.upper==2
    with pytest.raises(ValueError,match='GPU graph'):PagedShardedAsyncSearchDEV(backend='gpu').clique(gm,q)


def test_gpu_tiles(tmp_path):
    cp=pytest.importorskip('cupy')
    if not cp.cuda.is_available():pytest.skip('CUDA unavailable')
    n=65;c=[(1,65),(-1,),(65,-65),(-65,),()];m=DiskShardedModelDEV.create_cnf(tmp_path/'m',n,c,clause_count=len(c))
    states=[(0,0),(1,0),(0,1),(1<<64,0)]
    for rows in (1,2,3):assert TiledSATScanDEV(m,backend='gpu',tile_rows=rows)(states)==TiledSATScanDEV(m,tile_rows=rows)(states)
    p=tmp_path/'proof';p.mkdir();assert PagedShardedAsyncSearchDEV(backend='gpu').sat(m,p).status=='UNSAT_PROOF_CHECKED_DEV'


def test_real_mpi_owner():
    if os.environ.get('CBI_MPI_OWNER_TEST')!='1':pytest.skip('opt-in real MPI test')
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;rank=comm.rank
    if comm.size<2:pytest.skip('requires >=2 ranks')
    path=comm.bcast(tempfile.mkdtemp(dir=os.environ.get('CBI_SHARED_TMP')) if rank==0 else None,root=0);d=Path(path)
    try:
        if rank==0:
            DiskShardedModelDEV.create_cnf(d/'m',3,[(1,),(-1,),(2,3)],clause_count=3,block_bytes=2,cache_bytes=258);(d/'proof').mkdir()
            g=GraphCSRDEV(3,[(0,1),(1,2)],edge_count=2,directed=False);DiskShardedModelDEV.create_graph(d/'g',g,block_bytes=1,cache_bytes=257);(d/'gp').mkdir()
        comm.Barrier()
        with RankOwnedModelDEV(d/'m',comm=comm,cache_bytes=258) as m:
            assert comm.allreduce(m.owned_payload_bytes)==6
            assert list(m)==[(1,0),(0,1),(6,0)]
            r=PagedShardedAsyncSearchDEV(comm=comm).sat(m,d/'proof',depth=1,quantum=1)
            assert r.status==verify_paged_sharded_search_dev(m,d/'proof',depth=1,comm=comm).status=='UNSAT_PROOF_CHECKED_DEV'
        with RankOwnedModelDEV(d/'g',comm=comm,cache_bytes=257) as m:
            r=PagedShardedAsyncSearchDEV(comm=comm).clique(m,d/'gp',depth=1,quantum=1)
            assert r.lower==r.upper==2
    finally:
        comm.Barrier()
        if rank==0:shutil.rmtree(d)


def test_remote_block_logic_without_mpi(tmp_path):
    from collections import OrderedDict
    from types import SimpleNamespace
    m=DiskShardedModelDEV.create_cnf(tmp_path/'m',3,[(1,),(-1,),(2,3)],clause_count=3,block_bytes=2,cache_bytes=258)
    # Emulate only the byte transport, not MPI synchronization or progress.
    v=object.__new__(RankOwnedModelDEV)
    for attr in DiskShardedModelDEV.__slots__:
        object.__setattr__(v,attr,getattr(m,attr))
    data=[b'\x01\x00\x06\x00',b'\x00\x01']
    class Wire:
        def Get(self,dest,rank,target):
            off,n,_=target;dest[0][:]=data[rank][off:off+n]
        def Flush(self,rank):pass
    for a,b in [('_cache',OrderedDict()),('_used',0),('_rank',0),('_ranks',2),('_owned',bytearray(data[0])),('_MPI',SimpleNamespace(BYTE=object())),('_win',Wire()),('_closed',False),('_comm',object())]:object.__setattr__(v,a,b)
    assert list(v)==list(m);assert v.cache_used_bytes<=258
    data[1]=b'\x00\x00'
    with pytest.raises(ValueError,match='checksum'):v[1]
    with pytest.raises(ValueError,match='communicator'):verify_paged_sharded_search_dev(v,tmp_path)
