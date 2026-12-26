"""DEV90 bounded collective migration between quiescent rank-local stores.
The transport communicator need not have either the source or destination
logical rank count. No shared filesystem or rank-failure recovery is assumed.
"""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from .combinatorial_dev import CNFDEV,_nat,_guard,_CAP
from .advanced_quantum_dev import _collective,_same
from .stage71_persistent_dev import _identity,_read_proof
from .stage71_acceleration_dev import _prefix_cnf
from .stage71_proof_search_dev import verify_cdcl_dev
from .trail_cdcl_dev import read_cdcl_trail_checkpoint_dev
from .stage71_message_search_dev import _read_bounded,_commit,_exchange,_gather
from .stage71_message_reshard_dev import MessageReshardDEVResult,_validate_trail


def distributed_reshard_message_prefix_cdcl_dev(cnf,source_roots,destination_roots,*,source_ranks,destination_ranks,depth=2,comm=None,batch_tasks=8,max_learned=10000,max_verify_visits=100000000,max_workspace_bytes=_CAP):
    """Each process supplies mappings from its assigned logical rank IDs to
    locally accessible roots: logical rank j belongs to transport rank j%R.
    Two bounded passes exchange records. Pass one independently validates all
    source proof/trail semantics and all destination conflicts before any
    publication. Pass two checks the retained digest and publishes immutable
    records. Source and destination campaigns must be inactive and exclusively
    controlled. Partial publication after I/O failure is resumable, not atomic
    across ranks. MPI peers are trusted; object transport is not adversarial.
    """
    rank=0 if comm is None else comm.Get_rank(); R=1 if comm is None else comm.Get_size()
    def admit():
        if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
        P=_nat(source_ranks,1,4096);Q=_nat(destination_ranks,1,4096);_nat(R,1,4096);_nat(rank,0,R-1)
        d=_nat(depth,0,min(12,cnf.n));k=_nat(max_learned,1,100000);rv=_nat(max_verify_visits,1);b=_nat(batch_tasks,1,64)
        key,w=_identity(cnf,d);T=1<<d;B=max(80+2*w*k+12*cnf.n,77+max(w,2*w*k))
        _guard(max_workspace_bytes,65536+8*cnf.logical_bytes+2048*cnf.n+2048*len(cnf.clauses)+k*(4096+32*w)+(8*b+8)*B+2048*(P+Q+T)+512*R)
        def roots(mapping,count):
            if set(mapping)!=set(range(rank,count,R)):raise ValueError('wrong local logical rank ownership')
            return {j:Path(mapping[j]).resolve() for j in range(rank,count,R)}
        return P,Q,d,k,rv,b,key,w,T,B,roots(source_roots,P),roots(destination_roots,Q)
    P,Q,d,k,rv,b,key,w,T,B,src,dst=_collective(comm,admit)
    _same(comm,(P,Q,d,k,rv,b,key,max_workspace_bytes))
    def path(roots,N,t,kind):
        j=t%N;return roots[j]/key/f'ranks-{N:04d}'/f'rank-{j:04d}'/f'{t:04x}.{kind}'
    ledger={};proofs=trails=missing=copied=reused=0
    for phase in (0,1):
        for start in range(0,T,b):
            stop=min(T,start+b)
            def send():
                out=[[] for _ in range(R)]
                for t in range(start,stop):
                    if (t%P)%R!=rank:continue
                    p=path(src,P,t,'proof');q=path(src,P,t,'trail')
                    kind='proof' if p.is_file() else 'trail' if q.is_file() else None
                    data=None if kind is None else _read_bounded(p if kind=='proof' else q,B)
                    out[(t%Q)%R].append((t,kind,data))
                return out
            incoming=_exchange(comm,_collective(comm,send))
            def preflight():
                nonlocal proofs,trails,missing,reused
                seen=set();publish=[]
                for owner,packets in enumerate(incoming):
                    if not isinstance(packets,list) or len(packets)>b:raise ValueError('invalid migration batch')
                    for t,kind,data in packets:
                        if type(t) is not int or not start<=t<stop or (t%P)%R!=owner or (t%Q)%R!=rank or t in seen:raise ValueError('invalid task ownership')
                        seen.add(t);p=path(dst,Q,t,'proof');q=path(dst,Q,t,'trail')
                        if kind is None:
                            if data is not None or p.exists() or q.exists():raise ValueError('unexpected destination record')
                            if phase==0:ledger[t]=(None,None);missing+=1
                            elif ledger[t]!=(None,None):raise ValueError('source changed during migration')
                            continue
                        if kind not in ('proof','trail') or not isinstance(data,bytes) or len(data)>B:raise ValueError('invalid migration record')
                        digest=sha256(data).digest();target=p if kind=='proof' else q
                        if kind=='trail' and p.exists():raise ValueError('destination final proof conflicts with source trail')
                        exists=target.exists()
                        if exists and _read_bounded(target,B)!=data:raise ValueError('destination record differs')
                        if phase==0:
                            c=_prefix_cnf(cnf,d,t,max_workspace_bytes)
                            with TemporaryDirectory(prefix='cbi-migrate-check-') as td:
                                temp=Path(td)/'record';temp.write_bytes(data)
                                if kind=='proof':
                                    z=_read_proof(temp,key,t,w,cnf.n,k)
                                    if not verify_cdcl_dev(c,z,max_clause_visits=rv,max_learned=k,max_workspace_bytes=max_workspace_bytes):raise ValueError('invalid source proof')
                                    if z.status=='SAT' and z.assignment&((1<<d)-1)!=t:raise ValueError('wrong SAT prefix')
                                    proofs+=1
                                else:
                                    cp=read_cdcl_trail_checkpoint_dev(c,temp,max_learned=k,max_workspace_bytes=max_workspace_bytes)
                                    _validate_trail(c,cp,k,rv,max_workspace_bytes);trails+=1
                            ledger[t]=(kind,digest)
                        else:
                            if ledger[t]!=(kind,digest):raise ValueError('source changed during migration')
                            if exists:reused+=1
                            else:publish.append((target,data))
                if seen!={t for t in range(start,stop) if (t%Q)%R==rank}:raise ValueError('missing migration task record')
                return publish
            plan=_collective(comm,preflight)
            if phase==1:
                def commit():
                    nonlocal copied
                    for target,data in plan:
                        target.parent.mkdir(parents=True,exist_ok=True);_commit(target,data,immutable=True);copied+=1
                _collective(comm,commit)
            del incoming,plan
    totals=tuple(map(sum,zip(*_gather(comm,(proofs,trails,missing,copied,reused)))))
    if sum(totals[:3])!=T or sum(totals[3:])!=sum(totals[:2]):raise ArithmeticError('migration count inconsistency')
    return MessageReshardDEVResult(key,d,P,Q,*totals)
