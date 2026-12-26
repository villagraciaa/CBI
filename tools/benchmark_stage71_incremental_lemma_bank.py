"""Isolated repeated-packet benchmark, not whole-solver speed certification."""
import json,time,statistics,platform
from certified_intervals import CNFDEV,solve_watched_cdcl_dev
import certified_intervals.stage71_async_lemmas_dev as mod
n=6;rows=[tuple(i+1 if not x>>i&1 else -i-1 for i in range(n)) for x in range(1<<n)]
c=CNFDEV(n,rows,clause_count=len(rows));z=solve_watched_cdcl_dev(c);assert z.status=='UNSAT'
chain=tuple(dict.fromkeys(cl for cl in z.proof if cl!=(0,0) and cl not in c.clauses))[:32]
assert len(chain)>1
packets=[chain[:i] for i in range(1,len(chain)+1)]+[chain]*64
orig=mod._rup
visits=0
def counted(db,cl,n,tick):
    def step():
        global visits
        visits+=1;tick()
    return orig(db,cl,n,step)
mod._rup=counted

def run(incremental):
    global visits
    visits=0;t=time.perf_counter();old=();bank=mod._VerifiedRUPBank(c,max_clauses=32) if incremental else None
    for p in packets:
        old=bank.merge(p) if incremental else mod.merge_global_rup_dev(c,old,p,max_clauses=32)
    dt=time.perf_counter()-t
    assert old==chain
    return dt,visits
samples={False:[],True:[]}
for _ in range(5):
    for x in (False,True):samples[x].append(run(x))
mod._rup=orig
old=statistics.median(t for t,v in samples[False]);new=statistics.median(t for t,v in samples[True]);a=samples[False][0][1];b=samples[True][0][1]
assert all(v==a for t,v in samples[False]) and all(v==b for t,v in samples[True]) and b<a
print(json.dumps(dict(n=n,clauses=len(rows),bank_size=len(chain),packets=len(packets),repeats=5,baseline_samples=samples[False],incremental_samples=samples[True],baseline_visits=a,incremental_visits=b,visit_reduction=1-b/a,visit_speedup=a/b,baseline_median_seconds=old,incremental_median_seconds=new,wall_speedup=old/new,python=platform.python_version(),platform=platform.platform()),indent=2))
