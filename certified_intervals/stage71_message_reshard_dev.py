"""Offline, bounded migration of DEV88 home-owned live checkpoints and proofs.
Source/destination roots must be locally accessible, exclusively controlled and
quiescent. No rank-loss recovery or distributed transaction claim.
"""
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
from itertools import islice
from .combinatorial_dev import CNFDEV,_nat,_guard,_CAP
from .stage71_paged_cnf_dev import _new_clause_db
from .stage71_persistent_dev import _identity,_read_proof
from .stage71_acceleration_dev import _prefix_cnf
from .stage71_proof_search_dev import verify_cdcl_dev
from .stage71_recovery_dev import _validate_partial
from .trail_cdcl_dev import read_cdcl_trail_checkpoint_dev
from .stage71_message_search_dev import _read_bounded,_commit

@dataclass(frozen=True,slots=True)
class MessageReshardDEVResult:
    model_digest:str
    depth:int
    source_ranks:int
    destination_ranks:int
    proofs:int
    trails:int
    missing:int
    copied:int
    reused:int


def _validate_trail(c,cp,k,visits,cap):
    _validate_partial(c,cp.proof,k,visits,cap)
    db=_new_clause_db(c,cp.proof);t=f=level=0
    if len(db)+len(cp.trail)>visits:raise ValueError('trail semantic replay budget')
    for l,d,why in cp.trail:
        l=_nat(l,0,2*c.n-1);d=_nat(d,0,c.n);bit=1<<(l//2)
        if (t|f)&bit:raise ValueError('duplicate trail variable')
        if why is None:
            if d!=level+1:raise ValueError('invalid decision level')
            level=d
        else:
            why=_nat(why,0,len(db)-1);p,q=db[why]
            if d!=level or p&q or p&t or q&f or (p|q)&~(t|f)!=bit or bool(p&bit)==bool(l&1):raise ValueError('invalid implication reason')
        if l&1:f|=bit
        else:t|=bit
    for p,q in db:
        if p&q or p&t or q&f:continue
        free=(p|q)&~(t|f)
        if free.bit_count()<2:raise ValueError('checkpoint not at propagation fixpoint')


def reshard_message_prefix_cdcl_dev(cnf,source_roots,destination_roots,*,depth=2,max_learned=10000,max_verify_visits=100000000,max_workspace_bytes=_CAP):
    """Migrate one record at a time. Preflight all source semantics and destination
    conflicts before publishing any bytes. Source records remain unchanged;
    partial destination publication after I/O failure is restartable. A final
    proof takes precedence over its superseded live trail. No source deletion.
    """
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    d=_nat(depth,0,min(cnf.n,12));k=_nat(max_learned,1,100000);rv=_nat(max_verify_visits,1)
    src=tuple(Path(x).resolve() for x in islice(iter(source_roots),4097));dst=tuple(Path(x).resolve() for x in islice(iter(destination_roots),4097))
    P=_nat(len(src),1,4096);Q=_nat(len(dst),1,4096);key,w=_identity(cnf,d);T=1<<d
    B=max(80+2*w*k+12*cnf.n,77+max(w,2*w*k))
    _guard(max_workspace_bytes,65536+8*cnf.logical_bytes+2048*cnf.n+2048*len(cnf.clauses)+k*(4096+32*w)+8*B+2048*(P+Q+T))
    def loc(roots,ranks,t,ext):
        rank=t%ranks;return roots[rank]/key/f'ranks-{ranks:04d}'/f'rank-{rank:04d}'/f'{t:04x}.{ext}'
    plan=[];proofs=trails=missing=reused=copied=0
    for t in range(T):
        p=loc(src,P,t,'proof');q=loc(src,P,t,'trail');kind='proof' if p.is_file() else 'trail' if q.is_file() else None
        dp=loc(dst,Q,t,'proof');dt=loc(dst,Q,t,'trail')
        if kind is None:
            if dp.exists() or dt.exists():raise ValueError('destination has record absent from source')
            missing+=1;continue
        a=p if kind=='proof' else q;b=dp if kind=='proof' else dt
        c=_prefix_cnf(cnf,d,t,max_workspace_bytes)
        data=_read_bounded(a,B);digest=sha256(data).digest()
        if kind=='proof':
            z=_read_proof(a,key,t,w,cnf.n,k)
            if not verify_cdcl_dev(c,z,max_clause_visits=rv,max_learned=k,max_workspace_bytes=max_workspace_bytes):raise ValueError('invalid source proof')
            if z.status=='SAT' and z.assignment&((1<<d)-1)!=t:raise ValueError('wrong SAT prefix')
            proofs+=1
        else:
            cp=read_cdcl_trail_checkpoint_dev(c,a,max_learned=k,max_workspace_bytes=max_workspace_bytes);_validate_trail(c,cp,k,rv,max_workspace_bytes);trails+=1
            if dp.exists():raise ValueError('destination final proof conflicts with source trail')
        if b.exists():
            if _read_bounded(b,B)!=data:raise ValueError('destination record differs')
            reused+=1
        else:plan.append((a,b,digest))
    for a,b,digest in plan:
        data=_read_bounded(a,B)
        if sha256(data).digest()!=digest:raise ValueError('source changed during migration')
        b.parent.mkdir(parents=True,exist_ok=True)
        # Immutable publication for both record kinds; do not replace any
        # destination record. Exclusive migration before subsequent search.
        _commit(b,data,immutable=True);copied+=1
    return MessageReshardDEVResult(key,d,P,Q,proofs,trails,missing,copied,reused)
