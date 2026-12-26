"""Sparse synchronous RUP with a falsified-literal frontier. Exact CPU DEV."""
from dataclasses import dataclass
from .combinatorial_dev import CNFDEV,_bits,_nat,_guard,_CAP
from .stage71_proof_search_dev import CDCLDEVResult

@dataclass(frozen=True,slots=True)
class FrontierRoundRUPDEVResult:
    status:str
    checked_additions:int
    propagation_rounds:int
    clause_visits:int
    occurrence_visits:int
    indexed_occurrences:int

class _Limit(Exception):pass

def frontier_round_rup_verify_dev(cnf,result,*,max_work=100_000_000,max_learned=100_000,max_occurrences=2_000_000,max_workspace_bytes=_CAP):
    """Sequential inductive replay with simultaneous unit propagation per round.
    Only units/empty clauses and clauses containing newly falsified literals
    are inspected. No acceptance from a partial run. CPU reference, not CUDA.
    Logical budget counts indexing, assignment events, occurrence edges,
    candidate scans and round initialization; not Python big-int word cost.
    """
    if not isinstance(cnf,CNFDEV) or not isinstance(result,CDCLDEVResult):raise TypeError('CNFDEV and CDCLDEVResult required')
    limit=_nat(max_work,1);K=_nat(max_learned,1);O=_nat(max_occurrences,0);cap=_nat(max_workspace_bytes,1)
    n=cnf.n;full=(1<<n)-1;work=checked=rounds=visits=edges=occ=0
    def ret(status):return FrontierRoundRUPDEVResult(status,checked,rounds,visits,edges,occ)
    def tick(c=1):
        nonlocal work
        work+=c
        if work>limit:raise _Limit
    if result.status!='UNSAT' or result.assignment is not None or not len(result.proof):return ret('INVALID')
    if len(result.proof)>K:return ret('LIMIT')
    base=cnf.logical_bytes+65536+512*n+(len(cnf.clauses)+len(result.proof))*(512+4*((n+7)//8))
    _guard(cap,base)
    db=[];positive=[[] for _ in range(n)];negative=[[] for _ in range(n)];units=[]
    def add(p,q):
        nonlocal occ
        tick()
        if p&q:return # tautological original is irrelevant
        count=(p|q).bit_count();tick(count)
        if occ+count>O:raise _Limit
        _guard(cap,base+64*(occ+count));i=len(db);db.append((p,q));occ+=count
        if count<=1:units.append(i)
        for v in _bits(p):positive[v].append(i)
        for v in _bits(q):negative[v].append(i)
    def frontier(t,f):
        nonlocal edges
        ids=set()
        for mask,idx in ((t,negative),(f,positive)):
            for v in _bits(mask):
                q=idx[v];tick(1+len(q));edges+=len(q);ids.update(q)
        return ids
    try:
        for p,q in cnf.clauses:add(p,q)
        for i,(p,q) in enumerate(result.proof):
            p=_nat(p,0,full);q=_nat(q,0,full)
            if p&q or (not(p|q) and i!=len(result.proof)-1):return ret('INVALID')
            t,f=q,p;active=frontier(t,f);tick(len(units));active.update(units);conflict=False
            for _ in range(n+1):
                tick();rounds+=1;ut=uf=0
                for j in active:
                    tick();visits+=1;a,b=db[j]
                    if a&t or b&f:continue
                    u=(a|b)&~(t|f)
                    if not u:conflict=True;break
                    if not u&(u-1):
                        if a&u:ut|=u
                        else:uf|=u
                if conflict or ut&uf:conflict=True;break
                if not (ut|uf):break
                t|=ut;f|=uf;active=frontier(ut,uf)
            checked+=1
            if not conflict:return ret('INVALID')
            add(p,q)
        return ret('VERIFIED' if result.proof[-1]==(0,0) else 'INVALID')
    except (TypeError,ValueError):return ret('INVALID')
    except (_Limit,MemoryError):return ret('LIMIT')
