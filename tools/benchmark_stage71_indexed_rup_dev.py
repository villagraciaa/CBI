from certified_intervals.combinatorial_dev import CNFDEV
from certified_intervals.stage71_proof_search_dev import CDCLDEVResult,verify_cdcl_dev,_rup
from certified_intervals.stage71_indexed_rup_dev import indexed_rup_verify_dev
from time import perf_counter
from statistics import median
n=1024
for label,c in [('favorable_scan',[[-n]]+[[-i,i+1] for i in range(n-1,0,-1)]+[[1]]),('reverse_dependency',[[-(n-1),n],[-(n-1),-n]]+[[-i,i+1] for i in range(n-2,0,-1)]+[[1]])]:
 cnf=CNFDEV(n,c,clause_count=len(c));p=CDCLDEVResult('UNSAT',None,((0,0),),0);visits=0
 def tick():
  global visits;visits+=1
 assert _rup(cnf.clauses,(0,0),n,tick);r=indexed_rup_verify_dev(cnf,p);print(label,'full_scan_visits',visits,'indexed_visits',r.clause_visits)
 for name,f in [('full_scan',lambda:verify_cdcl_dev(cnf,p)),('indexed',lambda:indexed_rup_verify_dev(cnf,p).status=='VERIFIED')]:
  assert f();times=[]
  for _ in range(5):
   t=perf_counter();assert f();times.append((perf_counter()-t)*1000)
  print(name,'ms',times,'median',median(times))
