"""Fixed single-rank CPU diagnostic. Not MPI performance certification."""
import json,time,tempfile,statistics,platform
from pathlib import Path
from certified_intervals import CNFDEV,solve_watched_cdcl_dev,shard_rup_proof_dev,verify_partitioned_cnf_rup_dev
from certified_intervals.stage71_persistent_dev import _identity
n=8;cs=[tuple(j+1 if not x>>j&1 else -j-1 for j in range(n)) for x in range(1<<n)]
c=CNFDEV(n,cs,clause_count=len(cs));z=solve_watched_cdcl_dev(c);assert z.status=='UNSAT';K=len(z.proof);key=_identity(c,0)[0]
with tempfile.TemporaryDirectory() as d:
    path=shard_rup_proof_dev(c,z.proof,Path(d)/"proof",depth=0,task=0,ranks=1,proof_count=K)[0]
    def check(cache):return verify_partitioned_cnf_rup_dev(n,len(c.clauses),((j,*row) for j,row in enumerate(c.clauses)),path,model_sha256=key,depth=0,task=0,proof_count=K,block_records=16,cache_proof=cache)
    for cache in (False,True):assert check(cache)
    samples={False:[],True:[]}
    for _ in range(3):
        for cache in (False,True):
            t=time.perf_counter();assert check(cache);samples[cache].append(time.perf_counter()-t)
    result={'n':n,'clauses':len(cs),'proof_additions':K,'block_records':16,'repetitions':3,'streamed_seconds':samples[False],'cached_seconds':samples[True],'streamed_median_seconds':statistics.median(samples[False]),'cached_median_seconds':statistics.median(samples[True]),'median_speedup':statistics.median(samples[False])/statistics.median(samples[True]),'python':platform.python_version(),'platform':platform.platform()}
    print(json.dumps(result,indent=2))
