"""DEV88 bounded, synchronized peer checkpoint migration; no shared filesystem.
Healthy ranks and fixed home mapping for restart. Object collectives assume trusted
MPI peers; checksums detect corruption, not malicious MPI participants.
"""
from collections import deque
from itertools import islice
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile
import os
from .combinatorial_dev import CNFDEV, _nat, _guard, _CAP, verify_sat_assignment_dev
from .advanced_quantum_dev import _collective, _same
from .stage71_persistent_dev import _identity, _read_proof, _publish
from .stage71_acceleration_dev import _prefix_cnf
from .stage71_proof_search_dev import verify_cdcl_dev
from .trail_cdcl_dev import (resume_trail_cdcl_dev, read_cdcl_trail_checkpoint_dev,
                             write_cdcl_trail_checkpoint_dev)

@dataclass(frozen=True, slots=True)
class MessagePrefixCDCLDEVResult:
    status: str
    assignment: int | None
    depth: int
    model_digest: str
    ranks: int
    completed: int
    epochs: int
    dispatches: int
    migrations: int
    migrated_live: int


def _gather(comm, x):
    return [x] if comm is None else comm.allgather(x)


def _exchange(comm, out):
    return out if comm is None else comm.alltoall(out)


def _schedule(offers):
    """One quantum per worker; local owner first, then deterministic surplus.
    Offers consist of at most P distinct pending task IDs per owner.
    """
    P = len(offers)
    work = [None] * P
    for r, tasks in enumerate(offers):
        if tasks:
            work[r] = (r, tasks[0])
    surplus = ((r, t) for r, tasks in enumerate(offers) for t in tasks[1:])
    for r in range(P):
        if work[r] is None:
            work[r] = next(surplus, None)
    return tuple(work)


def _read_bounded(path, limit):
    with path.open('rb') as f:
        b = f.read(limit + 1)
    if len(b) > limit:
        raise ValueError('checkpoint packet exceeds bound')
    return b


def _commit(path, data, *, immutable):
    name = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix='.msg-', delete=False) as f:
            name = f.name
            f.write(data); f.flush(); os.fsync(f.fileno())
        if immutable:
            os.link(name, path)
        else:
            os.replace(name, path); name = None
        fd = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
    finally:
        if name is not None: os.unlink(name)


def _admit(cnf, directory, depth, comm, k, rv, cap):
    rank = 0 if comm is None else comm.Get_rank()
    P = 1 if comm is None else comm.Get_size()
    if not isinstance(cnf, CNFDEV): raise TypeError('CNFDEV required')
    d = _nat(depth, 0, min(12, cnf.n)); k = _nat(k, 1, 100000); rv = _nat(rv, 1)
    _nat(P, 1, 4096); _nat(rank, 0, P-1)
    if comm is not None and not hasattr(comm, 'alltoall'):
        raise TypeError('MPI alltoall required')
    key, w = _identity(cnf, d)
    bound = max(80+2*w*k+12*cnf.n, 77+max(w,2*w*k))
    # Conservative logical allowance for simultaneous owner packets, transport
    # copies, decoded proof, solver state and metadata. Not an RSS guarantee.
    _guard(cap, 65536+8*cnf.logical_bytes+2048*cnf.n+2048*len(cnf.clauses)+
           k*(4096+32*w)+(8*P+8)*bound+512*(P*P+(1<<d)))
    folder = Path(directory)/key/f'ranks-{P:04d}'/f'rank-{rank:04d}'
    folder.mkdir(parents=True, exist_ok=True)
    return rank,P,d,k,rv,key,w,bound,folder


def _scan(cnf, folder, rank, P, d, k, rv, key, w, cap):
    done=0; witness=None; pending=deque()
    for t in range(rank,1<<d,P):
        path=folder/f'{t:04x}.proof'
        if not path.exists():
            pending.append(t); continue
        c=_prefix_cnf(cnf,d,t,cap)
        z=_read_proof(path,key,t,w,cnf.n,k)
        if not verify_cdcl_dev(c,z,max_clause_visits=rv,max_learned=k,max_workspace_bytes=cap):
            raise ValueError('invalid home proof')
        done+=1
        if z.status=='SAT':
            if z.assignment&((1<<d)-1)!=t: raise ValueError('wrong SAT prefix')
            witness=z.assignment
    return done,witness,pending


def message_prefix_cdcl_dev(cnf,directory,*,depth=2,comm=None,max_epochs=10000,
                            max_transitions=128,max_clause_visits=10000000,
                            max_learned=10000,max_verify_visits=100000000,
                            max_workspace_bytes=_CAP):
    """Persistent home-owned proof store with coordinator-free work migration.

    Each epoch offers pending task IDs, computes the same matching on every
    rank, sends one task to each assigned worker, and returns its checkpoint or
    proof to its home. No rank opens another rank's files. The original CNF is
    replicated. The same rank count and rank-local storage must be retained for
    restart; use a dedicated directory and exclusive campaign. No rank-loss
    recovery or asynchronous overlap. max_epochs=0 performs read-only replay.
    """
    a=_collective(comm,lambda:_admit(cnf,directory,depth,comm,max_learned,max_verify_visits,max_workspace_bytes))
    rank,P,d,k,rv,key,w,bound,folder=a
    epochs,q,v=_collective(comm,lambda:(_nat(max_epochs,0),_nat(max_transitions,1),_nat(max_clause_visits,1)))
    _same(comm,(P,d,k,rv,key,epochs,q,v,max_workspace_bytes))
    cap=max_workspace_bytes
    done,witness,pending=_collective(comm,lambda:_scan(cnf,folder,rank,P,d,k,rv,key,w,cap))
    completed=0; total_dispatch=total_move=total_live=used=0
    def summary():
        parts=_gather(comm,(done,witness))
        return sum(x[0] for x in parts),next((x[1] for x in parts if x[1] is not None),None)
    completed,found=summary()
    for _ in range(epochs):
        if found is not None or completed==1<<d:break
        offers=_gather(comm,tuple(islice(pending,P)))
        for h,ts in enumerate(offers):
            if len(ts)>P or len(set(ts))!=len(ts) or any(not 0<=t<1<<d or t%P!=h for t in ts):
                raise ValueError('invalid task offers')
        schedule=_schedule(offers)
        def send_tasks():
            out=[None]*P; migrated_live=0
            for r,s in enumerate(schedule):
                if s is None or s[0]!=rank:continue
                t=s[1]; p=folder/f'{t:04x}.trail'
                data=_read_bounded(p,bound) if p.exists() else None
                out[r]=(t,data)
                migrated_live+=int(r!=rank and data is not None)
            return out,migrated_live
        out,live=_collective(comm,send_tasks)
        incoming=_exchange(comm,out);del out
        def execute():
            s=schedule[rank]; outgoing=[None]*P
            if s is None:
                if any(x is not None for x in incoming):raise ValueError('unexpected task')
                return outgoing
            h,t=s
            if any(x is not None for i,x in enumerate(incoming) if i!=h):raise ValueError('multiple task owners')
            packet=incoming[h]
            if not isinstance(packet,tuple) or len(packet)!=2 or packet[0]!=t:raise ValueError('incorrect task packet')
            data=packet[1]
            c=_prefix_cnf(cnf,d,t,cap)
            with TemporaryDirectory(dir=folder,prefix='.worker-') as td:
                path=Path(td)/'record';cp=None
                if data is not None:
                    if not isinstance(data,bytes) or len(data)>bound:raise ValueError('invalid checkpoint packet')
                    path.write_bytes(data)
                    cp=read_cdcl_trail_checkpoint_dev(c,path,max_learned=k,max_workspace_bytes=cap)
                    path.unlink()
                z=resume_trail_cdcl_dev(c,cp,max_transitions=q,max_clause_visits=v,max_learned=k,max_verify_visits=rv,max_workspace_bytes=cap)
                if z.checkpoint is not None:
                    write_cdcl_trail_checkpoint_dev(c,z.checkpoint,path,max_learned=k,max_workspace_bytes=cap)
                    kind='LIMIT'
                else:
                    _publish(path,key,t,w,z.result);kind=z.result.status
                outgoing[h]=(t,kind,_read_bounded(path,bound))
            return outgoing
        out=_collective(comm,execute);del incoming
        incoming=_exchange(comm,out);del out
        def prevalidate():
            from .stage71_message_reshard_dev import _validate_trail
            plan=[]
            for r,packet in enumerate(incoming):
                s=schedule[r];expected=s is not None and s[0]==rank
                if not expected:
                    if packet is not None:raise ValueError('unexpected result')
                    continue
                t=s[1]
                if not isinstance(packet,tuple) or len(packet)!=3 or packet[0]!=t:raise ValueError('incorrect result packet')
                _,kind,data=packet
                if not isinstance(data,bytes) or len(data)>bound:raise ValueError('invalid result payload')
                c=_prefix_cnf(cnf,d,t,cap);assignment=None
                with TemporaryDirectory(dir=folder,prefix='.check-') as td:
                    path=Path(td)/'record';path.write_bytes(data)
                    if kind=='LIMIT':
                        cp=read_cdcl_trail_checkpoint_dev(c,path,max_learned=k,max_workspace_bytes=cap)
                        _validate_trail(c,cp,k,rv,cap)
                    elif kind in ('SAT','UNSAT'):
                        z=_read_proof(path,key,t,w,cnf.n,k)
                        if z.status!=kind or not verify_cdcl_dev(c,z,max_clause_visits=rv,max_learned=k,max_workspace_bytes=cap):raise ValueError('invalid returned proof')
                        assignment=z.assignment
                    else:raise ValueError('invalid result status')
                plan.append((t,kind,data,assignment))
            return plan
        # All ranks validate every returned record before any rank publishes.
        # This is validation atomicity, not a distributed I/O transaction.
        plan=_collective(comm,prevalidate);del incoming
        def accept():
            nonlocal done,witness
            for t,kind,data,assignment in plan:
                _commit(folder/f'{t:04x}.{"trail" if kind=="LIMIT" else "proof"}',data,immutable=kind!='LIMIT')
                if kind!='LIMIT':
                    done+=1
                    if kind=='SAT':witness=assignment
                pending.remove(t)
                if kind=='LIMIT':pending.append(t)
        _collective(comm,accept);del plan
        used+=1;total_dispatch+=sum(s is not None for s in schedule)
        total_move+=sum(s is not None and s[0]!=r for r,s in enumerate(schedule))
        total_live+=sum(_gather(comm,live));completed,found=summary()
    if found is not None and not verify_sat_assignment_dev(cnf,found):raise ValueError('invalid global SAT witness')
    return MessagePrefixCDCLDEVResult('SAT' if found is not None else 'UNSAT' if completed==1<<d else 'LIMIT',found,d,key,P,completed,used,total_dispatch,total_move,total_live)


def verify_message_prefix_cdcl_dev(cnf,directory,result,*,comm=None,max_learned=10000,
                                   max_verify_visits=100000000,max_workspace_bytes=_CAP):
    """Independent final certificate replay; ignores dispatch telemetry."""
    try:
        def admit():
            if not isinstance(result,MessagePrefixCDCLDEVResult):raise TypeError('message result required')
            a=_admit(cnf,directory,result.depth,comm,max_learned,max_verify_visits,max_workspace_bytes)
            if a[1]!=result.ranks or a[5]!=result.model_digest:raise ValueError('result identity mismatch')
            return a
        rank,P,d,k,rv,key,w,bound,folder=_collective(comm,admit)
        _same(comm,(result,key,k,rv,max_workspace_bytes))
        if result.status=='SAT':return all(_gather(comm,verify_sat_assignment_dev(cnf,result.assignment)))
        if result.status!='UNSAT' or result.assignment is not None or result.completed!=1<<d:return False
        done,witness,_=_collective(comm,lambda:_scan(cnf,folder,rank,P,d,k,rv,key,w,max_workspace_bytes))
        parts=_gather(comm,(done,witness))
        return all(x[1] is None for x in parts) and sum(x[0] for x in parts)==1<<d
    except (TypeError,ValueError,MemoryError,OSError):return False
