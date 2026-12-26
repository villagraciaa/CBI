"""Bounded globally verified RUP lemma chains for asynchronous prefix CDCL.
Trusted transport; each receiver checks RUP on the original, unconditioned CNF.
"""
from itertools import islice
from .combinatorial_dev import CNFDEV,_nat,_guard,_CAP
from .stage71_paged_cnf_dev import _new_clause_db,_original_seen,_already_original
from .stage71_proof_search_dev import _rup,_Limit
from .stage71_message_reshard_dev import _validate_trail
from .trail_cdcl_dev import CDCLTrailCheckpointDEV,resume_trail_cdcl_dev


def lift_prefix_rup_dev(cnf,depth,task,proof,*,max_clauses=10000):
    """Lift C under prefix A to (not A or C); remove tautologies and empty clauses.
    This constructs candidates only. The global RUP replay is authoritative.
    """
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    d=_nat(depth,0,min(12,cnf.n));t=_nat(task,0,(1<<d)-1);k=_nat(max_clauses,0,100000)
    m=(1<<d)-1;mask=(1<<cnf.n)-1;out=[];seen=set()
    for a,b in islice(iter(proof),k):
        p=_nat(a,0,mask)|(m^t);q=_nat(b,0,mask)|t
        if p&q or not p|q or (p,q) in seen:continue
        out.append((p,q));seen.add((p,q))
    return tuple(out)


def merge_global_rup_dev(cnf,bank,incoming,*,max_clauses=64,max_clause_visits=100000000,max_workspace_bytes=_CAP):
    """Verify old and incoming chains from the original CNF; bounded append-only.
    Reject an invalid admitted clause; stop at the capacity, with no evictions.
    """
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    k=_nat(max_clauses,0,100000);v=_nat(max_clause_visits,1);mask=(1<<cnf.n)-1
    _guard(max_workspace_bytes,cnf.logical_bytes+16384+512*cnf.n+k*(1024+16*((cnf.n+7)//8)))
    old=tuple(islice(iter(bank),k+1));new=tuple(islice(iter(incoming),k+1))
    if len(old)>k or len(new)>k:raise ValueError('lemma packet limit')
    db=_new_clause_db(cnf);out=[];seen=_original_seen(cnf);used=0
    def tick():
        nonlocal used
        used+=1
        if used>v:raise _Limit
    try:
        for chain in (old,new):
            for a,b in chain:
                p,q=_nat(a,0,mask),_nat(b,0,mask)
                if p&q or not p|q:raise ValueError('invalid global lemma geometry')
                cl=(p,q)
                if cl in seen or _already_original(cnf,cl):continue
                if len(out)==k:return tuple(out)
                if not _rup(db,cl,cnf.n,tick):raise ValueError('global lemma is not RUP')
                out.append(cl);seen.add(cl);db.append(cl)
    except _Limit as exc:raise ValueError('global lemma replay budget exhausted') from exc
    return tuple(out)


class _VerifiedRUPBank:
    """Internal rank-local cache, never deserialized or trusted across ranks.

    Database is fixed to the immutable original CNF and successfully admitted
    clauses. A packet is transactional: errors roll back every new admission.
    Budget counts only new RUP visits; geometry and packet bounds still apply
    to duplicates. The public stateless replay API is unchanged.
    """
    __slots__ = ('_cnf', '_k', '_v', '_mask', '_db', '_seen', '_snapshot', 'last_visits')

    def __init__(self, cnf, *, max_clauses=64, max_clause_visits=100000000,
                 max_workspace_bytes=_CAP):
        if not isinstance(cnf, CNFDEV):
            raise TypeError('CNFDEV required')
        k = _nat(max_clauses, 0, 100000)
        v = _nat(max_clause_visits, 1)
        _guard(max_workspace_bytes, cnf.logical_bytes+16384+512*cnf.n+k*(1024+16*((cnf.n+7)//8)))
        self._cnf, self._k, self._v = cnf, k, v
        self._mask = (1 << cnf.n)-1
        self._db = _new_clause_db(cnf)
        self._seen = _original_seen(cnf)
        self._snapshot = ()
        self.last_visits = 0

    @property
    def snapshot(self):
        return self._snapshot

    def merge(self, incoming):
        new = tuple(islice(iter(incoming), self._k+1))
        if len(new) > self._k:
            raise ValueError('lemma packet limit')
        start = len(self._db)
        used = 0
        def tick():
            nonlocal used
            used += 1
            if used > self._v:
                raise _Limit
        try:
            for a, b in new:
                p, q = _nat(a, 0, self._mask), _nat(b, 0, self._mask)
                if p&q or not p|q:
                    raise ValueError('invalid global lemma geometry')
                cl = (p, q)
                if cl in self._seen or _already_original(self._cnf,cl):
                    continue
                if len(self._snapshot)+len(self._db)-start == self._k:
                    break
                if not _rup(self._db, cl, self._cnf.n, tick):
                    raise ValueError('global lemma is not RUP')
                self._db.append(cl)
                self._seen.add(cl)
            if len(self._db) != start:
                self._snapshot += tuple(self._db[start:])
            return self._snapshot
        except BaseException as exc:
            for cl in self._db[start:]:
                self._seen.discard(cl)
            del self._db[start:]
            if isinstance(exc, _Limit):
                raise ValueError('global lemma replay budget exhausted') from exc
            raise
        finally:
            self.last_visits = used


def resume_shared_trail_dev(model,checkpoint,bank,*,max_learned=10000,max_verify_visits=100000000,max_workspace_bytes=_CAP,**kwargs):
    """Inject checked RUP lemmas into the task proof, preserving a valid live trail.
    If a new clause is unit/conflicting under that trail, restart propagation at
    root with the full proof prefix. No unverified clauses become input axioms.
    Returns (solver result, number injected, whether a live trail reset).
    """
    k=_nat(max_learned,1,100000);rv=_nat(max_verify_visits,1);cap=max_workspace_bytes
    prior=() if checkpoint is None else checkpoint.proof
    seen=set(prior)|_original_seen(model);extra=[]
    for cl in islice(iter(bank),k):
        if len(prior)+len(extra)>=k-1:break
        if cl not in seen and not _already_original(model,cl):extra.append(cl);seen.add(cl)
    kw=dict(max_learned=k,max_verify_visits=rv,max_workspace_bytes=cap,**kwargs)
    if not extra:return resume_trail_cdcl_dev(model,checkpoint,**kw),0,False
    proof=prior+tuple(extra);reset=False
    if checkpoint is not None:
        # Validate old trail before any reset; model identity is checked by the codec
        # and again explicitly here for direct callers.
        from .stage71_persistent_dev import _identity
        if checkpoint.model_digest!=_identity(model,0)[0] or len(checkpoint.trail)>model.n:raise ValueError('invalid checkpoint identity or length')
        _validate_trail(model,checkpoint,k,rv,cap)
        t=f=0
        for l,_,_ in checkpoint.trail:
            if l&1:f|=1<<(l//2)
            else:t|=1<<(l//2)
        reset=any(not (p&t or q&f) and ((p|q)&~(t|f)).bit_count()<2 for p,q in extra)
        if not reset:
            cp=CDCLTrailCheckpointDEV(checkpoint.model_digest,proof,checkpoint.trail)
            return resume_trail_cdcl_dev(model,cp,**kw),len(extra),False
    return resume_trail_cdcl_dev(model,None,seed_proof=proof,**kw),len(extra),reset
