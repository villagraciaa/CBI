"""Single-rank end-to-end owner-local CPU proof benchmark, not MPI timing."""
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from certified_intervals import CNFDEV,shard_rup_proof_dev,verify_partitioned_round_rup_dev
from certified_intervals.stage71_persistent_dev import _identity

def main():
    n=1024;cs=[(1,),(-n,)]+[(-i,i+1) for i in range(1,n)]
    c=CNFDEV(n,cs,clause_count=len(cs));key=_identity(c,0)[0]
    with TemporaryDirectory() as t:
        p=shard_rup_proof_dev(c,[(0,0)],Path(t)/'proof',depth=0,task=0,ranks=1,proof_count=1)[0]
        def run(backend):return verify_partitioned_round_rup_dev(n,len(cs),((i,*row) for i,row in enumerate(c.clauses)),p,model_sha256=key,depth=0,task=0,proof_count=1,backend=backend)
        out={}
        for backend in ('cpu','cpu_frontier'):
            run(backend);times=[]
            for _ in range(5):
                start=perf_counter_ns();z=run(backend);times.append((perf_counter_ns()-start)/1e6)
                assert z.status=='VERIFIED'
            out[backend]={'median_ms':median(times),'times_ms':times,'clause_visits':z.clause_visits,'rounds':z.propagation_rounds,'local_rows':z.max_local_rows}
        out['speedup']=out['cpu']['median_ms']/out['cpu_frontier']['median_ms'];print(json.dumps(out,indent=2))
if __name__=='__main__':main()
