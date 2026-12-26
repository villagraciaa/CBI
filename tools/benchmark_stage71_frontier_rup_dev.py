"""Five timed CPU repetitions after warmup; includes complete proof replay."""
import json,statistics,time
from certified_intervals import CNFDEV,round_rup_verify_dev,frontier_round_rup_verify_dev
from certified_intervals.stage71_proof_search_dev import CDCLDEVResult

def main():
    n=1024;cs=[(1,)]+[(-i,i+1) for i in range(1,n)]+[(-n,)];c=CNFDEV(n,cs,clause_count=len(cs));p=CDCLDEVResult('UNSAT',None,((0,0),),0)
    a={}
    for fn in (round_rup_verify_dev,frontier_round_rup_verify_dev):
        z=fn(c,p);assert z.status=='VERIFIED';ts=[]
        for _ in range(5):
            t=time.perf_counter_ns();v=fn(c,p);ts.append((time.perf_counter_ns()-t)/1e6);assert v==z
        a[fn.__name__]={'median_ms':statistics.median(ts),'samples_ms':ts,'result':str(z)}
    print(json.dumps(a,indent=2))

if __name__=='__main__':main()
