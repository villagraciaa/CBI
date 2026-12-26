"""DEV95 bounded scan-first independent proof replay."""
from dataclasses import dataclass
from .combinatorial_dev import CNFDEV,_nat,_guard,_CAP,verify_sat_assignment_dev
from .stage71_proof_search_dev import CDCLDEVResult,_rup
from .stage71_indexed_rup_dev import indexed_rup_verify_dev

@dataclass(frozen=True,slots=True)
class AdaptiveRUPDEVResult:
    status:str
    backend:str
    clause_visits:int
    occurrences:int

class _PilotLimit(Exception):pass


def adaptive_rup_verify_dev(cnf,result,*,max_clause_visits=100_000_000,max_learned=100_000,max_occurrences=2_000_000,max_workspace_bytes=_CAP,pilot_passes=2):
    """Bounded scan pilot, then independently replay using occurrence index.
    Counts pilot work against the total visit budget; no proof acceptance
    from an interrupted pilot. Preserves explicit existing backends.
    """
    if not isinstance(cnf,CNFDEV) or not isinstance(result,CDCLDEVResult):raise TypeError('CNFDEV and CDCLDEVResult required')
    lim=_nat(max_clause_visits,1);K=_nat(max_learned,1);O=_nat(max_occurrences,0);p=_nat(pilot_passes,0,16);cap=_nat(max_workspace_bytes,1)
    visits=0
    def ret(status,backend='scan',occ=0):return AdaptiveRUPDEVResult(status,backend,visits,occ)
    if result.status=='SAT':
        try:return ret('VERIFIED' if verify_sat_assignment_dev(cnf,result.assignment) else 'INVALID')
        except (TypeError,ValueError):return ret('INVALID')
    if result.status!='UNSAT' or result.assignment is not None or not len(result.proof):return ret('INVALID')
    if len(result.proof)>K:return ret('LIMIT')
    mask=(1<<cnf.n)-1
    budget=min(lim,p*(len(cnf.clauses)+len(result.proof)))
    def tick():
        nonlocal visits
        if visits>=budget:raise _PilotLimit
        visits+=1
    try:
        _guard(cap,cnf.logical_bytes+16384+256*cnf.n+len(result.proof)*(256+4*((cnf.n+7)//8)))
        db=list(cnf.clauses)
        for i,(a,b) in enumerate(result.proof):
            a=_nat(a,0,mask);b=_nat(b,0,mask)
            if a&b or (not(a|b) and i!=len(result.proof)-1) or not _rup(db,(a,b),cnf.n,tick):return ret('INVALID')
            db.append((a,b))
        return ret('VERIFIED' if db[-1]==(0,0) else 'INVALID')
    except _PilotLimit:pass
    except MemoryError:return ret('LIMIT')
    except (TypeError,ValueError):return ret('INVALID')
    if visits>=lim:return ret('LIMIT')
    del db
    try:r=indexed_rup_verify_dev(cnf,result,max_clause_visits=lim-visits,max_learned=K,max_occurrences=O,max_workspace_bytes=cap)
    except MemoryError:return ret('LIMIT','indexed')
    visits+=min(r.clause_visits,lim-visits)
    return ret(r.status,'indexed',r.occurrences)
