"""Independent occurrence-indexed exact RUP; DEV CPU only."""
from dataclasses import dataclass
from .combinatorial_dev import CNFDEV,_nat,_guard,_CAP,_bits,verify_sat_assignment_dev
from .stage71_proof_search_dev import CDCLDEVResult

@dataclass(frozen=True,slots=True)
class IndexedRUPDEVResult:
    status:str
    clause_visits:int
    occurrences:int


def indexed_rup_verify_dev(cnf,result,*,max_clause_visits=100_000_000,max_learned=100_000,max_occurrences=2_000_000,max_workspace_bytes=_CAP):
    """Check proof additions in order using per-literal occurrence lists.
    INVALID is a failed proof; LIMIT is inconclusive. No solver state reused.
    Each newly falsified literal triggers only clauses containing it; units
    and empty clauses are replayed on every addition. Exact integer masks.
    """
    if not isinstance(cnf,CNFDEV) or not isinstance(result,CDCLDEVResult):raise TypeError('CNFDEV and CDCLDEVResult required')
    cap=_nat(max_workspace_bytes,1);lim=_nat(max_clause_visits,1);K=_nat(max_learned,1);O=_nat(max_occurrences,0)
    visits=occ=0
    def ret(status):return IndexedRUPDEVResult(status,visits,occ)
    if result.status=='SAT':
        try:return ret('VERIFIED' if verify_sat_assignment_dev(cnf,result.assignment) else 'INVALID')
        except (TypeError,ValueError):return ret('INVALID')
    if result.status!='UNSAT' or result.assignment is not None or not 1<=len(result.proof)<=K:return ret('INVALID')
    n=cnf.n;full=(1<<n)-1;w=(n+7)//8
    _guard(cap,cnf.logical_bytes+16384+512*n+256*(len(cnf.clauses)+len(result.proof))+4*w*len(result.proof))
    db=[];pos=[[] for _ in range(n)];neg=[[] for _ in range(n)];units=[];empty=False
    def add(p,q):
        nonlocal occ,empty
        if p&q:return True
        count=(p|q).bit_count()
        if occ+count>O:return False
        _guard(cap,cnf.logical_bytes+16384+512*n+256*(len(cnf.clauses)+len(result.proof))+4*w*len(result.proof)+64*(occ+count))
        i=len(db);db.append((p,q));occ+=count
        if not count:empty=True
        elif count==1:units.append((p,q))
        else:
            for j in _bits(p):pos[j].append(i)
            for j in _bits(q):neg[j].append(i)
        return True
    try:
        for p,q in cnf.clauses:
            if not add(p,q):return ret('LIMIT')
        for i,(p,q) in enumerate(result.proof):
            p=_nat(p,0,full);q=_nat(q,0,full)
            if p&q or (not(p|q) and i!=len(result.proof)-1):return ret('INVALID')
            t,f=q,p;queue=[(j,True) for j in _bits(t)]+[(j,False) for j in _bits(f)];conflict=empty
            if not conflict:
                for a,b in units:
                    visits+=1
                    if visits>lim:return ret('LIMIT')
                    if a&f or b&t:conflict=True;break
                    if not (a&t or b&f):
                        t|=a;f|=b;queue.append(((a|b).bit_length()-1,bool(a)))
            j=0
            while not conflict and j<len(queue):
                var,truth=queue[j];j+=1
                for ci in (neg[var] if truth else pos[var]):
                    visits+=1
                    if visits>lim:return ret('LIMIT')
                    a,b=db[ci]
                    if a&t or b&f:continue
                    u=(a|b)&~(t|f)
                    if not u:conflict=True;break
                    if not u&(u-1):
                        truth2=bool(a&u)
                        if truth2:t|=u
                        else:f|=u
                        queue.append((u.bit_length()-1,truth2))
            if not conflict:return ret('INVALID')
            if not add(p,q):return ret('LIMIT')
        return ret('VERIFIED' if result.proof[-1]==(0,0) else 'INVALID')
    except (TypeError,ValueError):return ret('INVALID')
    except MemoryError:return ret('LIMIT')
