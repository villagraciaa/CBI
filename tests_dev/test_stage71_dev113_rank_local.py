"""Actual MPI fixture: owner-only filesystem, exact disk-v1 replay, corruption."""
from pathlib import Path
import hashlib,json,shutil,sys
from certified_intervals import (DiskShardedModelDEV, RankLocalModelDEV,
    PagedShardedAsyncSearchDEV, verify_paged_sharded_search_dev, GraphCSRDEV)
from certified_intervals.disk_sharded_model_dev import _header


def main(out):
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;rank=comm.rank;P=comm.size
    out=Path(out).absolute()
    if rank==0:
        out.mkdir(parents=True)
        for name,clauses in [('unsat',[(1,),(-1,),(2,3),(3,-3),(2,),(-2,3),(1,2)]),('sat',[(1,2),(2,3),(3,)]) ,('empty',[])]:
            DiskShardedModelDEV.create_cnf(out/name,3,clauses,clause_count=len(clauses),block_bytes=4,cache_bytes=260)
        g=GraphCSRDEV(5,[(0,1),(1,2),(0,2),(2,3)],edge_count=4,directed=False)
        DiskShardedModelDEV.create_graph(out/'graph',g,block_bytes=2,cache_bytes=258)
        for name in ['unsat','sat','graph','independent']:
            (out/(name+'_proof')).mkdir()
        for case in ['bad_digest','bad_bits','bad_symmetry','bad_loop','bad_block','remote_bad_block','missing_block','different_manifest']:
            shutil.copytree(out/('graph' if case in ('bad_symmetry','bad_loop') else 'unsat'),out/case)
        for case in ['bad_digest','bad_bits','bad_symmetry','bad_loop']:
            d=out/case;p=d/'manifest.json';m=json.loads(p.read_text())
            if case=='bad_digest':m['digest']='0'*64
            else:
                f=d/'00000000.bin';raw=bytearray(f.read_bytes())
                if case=='bad_bits':raw[0]|=128
                elif case=='bad_loop':raw[0]|=1
                else:raw[0]^=2
                f.write_bytes(raw);m['hashes'][0]=hashlib.sha256(raw).hexdigest()
                h=hashlib.sha256(_header(m['kind'],m['n'],m['count']))
                for i in range(len(m['hashes'])):h.update((d/f'{i:08d}.bin').read_bytes())
                m['digest']=h.hexdigest()
            p.write_text(json.dumps(m))
    comm.Barrier()
    result={}
    for name in ['unsat','sat','empty','graph','bad_digest','bad_bits','bad_symmetry','bad_loop','bad_block','remote_bad_block','missing_block','different_manifest']:
        src=out/name;loc=out/f'rank{rank}'/name;loc.mkdir(parents=True)
        shutil.copyfile(src/'manifest.json',loc/'manifest.json');meta=json.loads((loc/'manifest.json').read_text());J=len(meta['hashes'])
        for i in range(rank,J,P):shutil.copyfile(src/f'{i:08d}.bin',loc/f'{i:08d}.bin')
        assert len(list(loc.glob('*.bin')))==len(range(rank,J,P))
        if name=='bad_block' and rank==0:(loc/'00000000.bin').write_bytes(b'bad')
        if name=='remote_bad_block' and rank==(J-1)%P:
            f=loc/f'{J-1:08d}.bin';raw=bytearray(f.read_bytes());raw[0]^=1;f.write_bytes(raw)
        if name=='missing_block' and rank==0:(loc/'00000000.bin').unlink()
        if name=='different_manifest' and rank==P-1:
            meta['digest']='1'*64;(loc/'manifest.json').write_text(json.dumps(meta))
        comm.Barrier()
        # Remove the canonical model files: constructor cannot fall back to them.
        if rank==0:shutil.rmtree(src)
        comm.Barrier()
        if name.startswith('bad_') or name in ('remote_bad_block','missing_block','different_manifest'):
            try:
                with RankLocalModelDEV(loc,comm=comm,cache_bytes=260):pass
            except ValueError as e:result[name]=str(e)
            else:raise AssertionError('corruption accepted: '+name)
            continue
        with RankLocalModelDEV(loc,comm=comm,cache_bytes=260,expected_digest=meta['digest']) as m:
            total=comm.allreduce(m.owned_payload_bytes)
            assert total==m.count*m.rowbytes
            assert m.cache_used_bytes<=260
            if name=='unsat':
                assert list(m)==[(1,0),(0,1),(6,0),(4,4),(2,0),(4,2),(3,0)]
                r=PagedShardedAsyncSearchDEV(comm=comm).sat(m,out/'unsat_proof',depth=1,quantum=1)
                v=verify_paged_sharded_search_dev(m,out/'unsat_proof',depth=1,comm=comm)
                assert r.status==v.status=='UNSAT_PROOF_CHECKED_DEV'
            elif name=='sat':
                r=PagedShardedAsyncSearchDEV(comm=comm).sat(m,out/'sat_proof',depth=1,quantum=1)
                v=verify_paged_sharded_search_dev(m,out/'sat_proof',depth=1,comm=comm)
                assert r.status==v.status and r.status.startswith('SAT')
            elif name=='graph':
                assert list(m)==[6,5,11,4,0]
                r=PagedShardedAsyncSearchDEV(comm=comm).clique(m,out/'graph_proof',depth=1,quantum=1)
                v=verify_paged_sharded_search_dev(m,out/'graph_proof',kind='clique',depth=1,comm=comm)
                assert r.lower==r.upper==v.lower==v.upper==3
                r=PagedShardedAsyncSearchDEV(comm=comm).clique(m,out/'independent_proof',independent=True,depth=1,quantum=1)
                v=verify_paged_sharded_search_dev(m,out/'independent_proof',kind='clique',independent=True,depth=1,comm=comm)
                assert r.lower==r.upper==v.lower==v.upper==3
            else:assert list(m)==[]
            result[name]={'owned_bytes':m.owned_payload_bytes,'aggregate_bytes':total,'local_blocks':len(range(rank,J,P)),'blocks':J,'digest':m.digest}
    (out/f'rank-{rank}.json').write_text(json.dumps({'rank':rank,'ranks':P,'cases':result},indent=2)+'\n')
    comm.Barrier()
    if rank==0:print(f'RANK_LOCAL_MODEL: PASS {P} ranks')


if __name__=='__main__':main(sys.argv[1])
