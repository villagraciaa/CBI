import os
import random
from pathlib import Path
import shutil
import tempfile
import pytest
from certified_intervals import (DiskShardedModelDEV, RootValidatedRankOwnedModelDEV,
    TiledGraphColorDEV, TiledGraphPagedSearchDEV, PagedShardedAsyncSearchDEV,
    verify_paged_sharded_search_dev, GraphCSRDEV)
from certified_intervals.combinatorial_dev import _color
from certified_intervals.disk_sharded_model_dev import _Adj


def graph(tmp,n,edges):
    return DiskShardedModelDEV.create_graph(tmp,GraphCSRDEV(n,edges,edge_count=len(edges),directed=False),block_bytes=max(1,(n+7)//8),cache_bytes=4096)

@pytest.mark.parametrize('n',[0,1,7,65,129])
def test_cpu_color(tmp_path,n):
    rng=random.Random(710+n);edges=[(i,j) for i in range(n) for j in range(i+1,n) if rng.random()<.2]
    m=graph(tmp_path/'g',n,edges);limit=(1<<n)-1
    masks=[0,limit]+[rng.getrandbits(n) for _ in range(16)]
    for independent in (False,True):
        adj=_Adj(m,independent);expected=[_color(p,adj) for p in masks]
        for r in (1,2,17,64,130):
            assert TiledGraphColorDEV(m,independent=independent,tile_rows=r,batch=len(masks))(masks)==expected
    with pytest.raises(ValueError):TiledGraphColorDEV(m,batch=1)([0,0])
    with pytest.raises(ValueError):TiledGraphColorDEV(m)([1<<n])
    with pytest.raises(MemoryError):TiledGraphColorDEV(m,max_workspace_bytes=m.logical_bytes)


def test_exhaustive_graphs_restart(tmp_path):
    rng=random.Random(72)
    for i in range(8):
        n=7;edges=[(u,v) for u in range(n) for v in range(u+1,n) if rng.random()<.5];m=graph(tmp_path/f'g{i}',n,edges)
        for independent in (False,True):
            a=_Adj(m,independent);best=max(p.bit_count() for p in range(1<<n) if all(not (p^(1<<v))&~a[v] for v in range(n) if p&(1<<v)))
            d=tmp_path/f'proof{i}-{independent}';d.mkdir()
            PagedShardedAsyncSearchDEV().clique(m,d,independent=independent,depth=1,quantum=1,max_dispatches=1)
            r=TiledGraphPagedSearchDEV().clique(m,d,independent=independent,depth=1,quantum=3)
            v=verify_paged_sharded_search_dev(m,d,kind='clique',independent=independent,depth=1)
            assert r.lower==r.upper==v.lower==v.upper==best


def test_sat_unchanged(tmp_path):
    m=DiskShardedModelDEV.create_cnf(tmp_path/'m',1,[(1,),(-1,)],clause_count=2);d=tmp_path/'p';d.mkdir()
    assert TiledGraphPagedSearchDEV().sat(m,d).status=='UNSAT_PROOF_CHECKED_DEV'


def test_root_validation_hook(tmp_path,monkeypatch):
    m=graph(tmp_path/'g',3,[(0,1),(1,2)]);calls=[];orig=DiskShardedModelDEV._validate_contents
    def check(self):calls.append(1);return orig(self)
    monkeypatch.setattr(DiskShardedModelDEV,'_validate_contents',check)
    for rank in (0,1):
        v=object.__new__(RootValidatedRankOwnedModelDEV);object.__setattr__(v,'_startup_rank',rank)
        DiskShardedModelDEV.__init__(v,m.directory,cache_bytes=4096,expected_digest=m.digest)
        assert v.digest==m.digest
    assert calls==[1]
    b=m.directory/'00000001.bin';b.write_bytes(b'\xff')
    v=object.__new__(RootValidatedRankOwnedModelDEV);object.__setattr__(v,'_startup_rank',0)
    with pytest.raises(ValueError,match='checksum'):DiskShardedModelDEV.__init__(v,m.directory,cache_bytes=4096)


def test_gpu_graph(tmp_path):
    cp=pytest.importorskip('cupy')
    if not cp.cuda.is_available():pytest.skip('CUDA unavailable')
    n=65;m=graph(tmp_path/'g',n,[(i,i+1) for i in range(n-1)]);masks=[0,(1<<n)-1,1<<64,(1<<64)|1,0x123456789abcdef]
    for independent in (False,True):
        for rows in (1,17,64,130):
            assert TiledGraphColorDEV(m,independent=independent,backend='gpu',tile_rows=rows)(masks)==TiledGraphColorDEV(m,independent=independent,tile_rows=rows)(masks)
    m=graph(tmp_path/'small',4,[(0,1),(1,2),(2,3)]);d=tmp_path/'p';d.mkdir()
    r=TiledGraphPagedSearchDEV(backend='gpu').clique(m,d);assert r.lower==r.upper==2


def test_real_mpi_root_owner():
    if os.environ.get('CBI_MPI_OWNER_TEST')!='1':pytest.skip('opt-in MPI test')
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;rank=comm.rank
    if comm.size<2:pytest.skip('requires >=2 ranks')
    path=comm.bcast(tempfile.mkdtemp(dir=os.environ.get('CBI_SHARED_TMP')) if rank==0 else None,root=0);d=Path(path)
    try:
        if rank==0:graph(d/'g',5,[(0,1),(1,2),(0,2),(3,4)]);(d/'p').mkdir()
        comm.Barrier()
        with RootValidatedRankOwnedModelDEV(d/'g',comm=comm,cache_bytes=4096) as m:
            assert comm.allreduce(m.owned_payload_bytes)==5
            r=TiledGraphPagedSearchDEV(comm=comm).clique(m,d/'p',depth=1,quantum=1)
            assert r.lower==r.upper==3
            v=verify_paged_sharded_search_dev(m,d/'p',kind='clique',depth=1,comm=comm);assert v.lower==v.upper==3
    finally:
        comm.Barrier()
        if rank==0:shutil.rmtree(d)
