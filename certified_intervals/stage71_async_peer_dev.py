"""DEV asynchronous MPI home-owned prefix tasks with bounded work stealing.
Healthy trusted MPI ranks, fixed P, rank-local durable stores, exclusive campaign.
No per-quantum collective. No rank failure recovery. Optional bounded RUP sharing.
"""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from .combinatorial_dev import _nat, _guard, _CAP, verify_sat_assignment_dev
from .advanced_quantum_dev import _collective, _same
from .stage71_message_search_dev import (_admit, _scan, _read_bounded, _commit,
    MessagePrefixCDCLDEVResult, verify_message_prefix_cdcl_dev)
from .stage71_persistent_dev import _read_proof, _publish
from .stage71_acceleration_dev import _prefix_cnf
from .stage71_proof_search_dev import verify_cdcl_dev
from .stage71_message_reshard_dev import _validate_trail
from .stage71_async_lemmas_dev import lift_prefix_rup_dev,_VerifiedRUPBank,resume_shared_trail_dev
from .trail_cdcl_dev import (resume_trail_cdcl_dev, read_cdcl_trail_checkpoint_dev,
                             write_cdcl_trail_checkpoint_dev)


@dataclass(frozen=True, slots=True)
class AsyncPeerPrefixDEVResult:
    status: str
    assignment: int | None
    depth: int
    model_digest: str
    ranks: int
    completed: int
    dispatches: int
    migrations: int
    migrated_live: int
    steal_requests: int
    lemma_received: int = 0
    lemma_injected: int = 0
    lemma_resets: int = 0
    proactive_packets: int = 0
    proactive_admissions: int = 0
    proactive_clause_items: int = 0


def async_peer_prefix_cdcl_dev(cnf,directory,*,comm,depth=2,max_quanta_per_task=10000,
                               max_steal_requests=4096,max_transitions=128,
                               max_clause_visits=10000000,max_learned=10000,
                               max_verify_visits=100000000,max_workspace_bytes=_CAP,share_limit=0,proactive_share=False):
    """Run finite per-task quantum budgets, persist each verified home result.
    No shared filesystem required. One outstanding steal request per worker.
    An owner leases each task exclusively until its result returns. Termination
    uses two nonblocking barriers: all homes retired, then all requests drained.
    SAT is returned after draining, not through immediate global cancellation.
    Optional proactive_share exchanges acknowledged verified bank suffixes even while busy.
    One acknowledged proactive packet per rank may be in flight.
    Trusted peers only; MPI/runtime process loss is outside the contract.
    """
    from mpi4py import MPI
    if comm is None: raise TypeError('explicit MPI communicator required')
    rank,P,d,k,rv,key,w,bound,folder=_collective(comm,lambda:_admit(cnf,directory,depth,comm,max_learned,max_verify_visits,max_workspace_bytes))
    budget,steal,q,v=_collective(comm,lambda:(_nat(max_quanta_per_task,0),_nat(max_steal_requests,0),_nat(max_transitions,1),_nat(max_clause_visits,1)))
    cap=max_workspace_bytes
    sh=_collective(comm,lambda:_nat(share_limit,0,min(k-1,4096)))
    def admit_proactive():
        if type(proactive_share) is not bool or (proactive_share and not sh):
            raise ValueError("proactive_share requires a positive share_limit and a bool flag")
        return proactive_share
    proactive=_collective(comm,admit_proactive)
    # Reserve conservative additional logical storage for bounded chain copies.
    _collective(comm,lambda:_guard(cap,65536+8*cnf.logical_bytes+2048*cnf.n+2048*len(cnf.clauses)+k*(4096+32*w)+(8*P+8)*bound+512*(P*P+(1<<d))+(8*P+16)*sh*(1024+16*w)+(4*sh*(1024+16*w)+512*P if proactive else 0)))
    _same(comm,(P,d,k,rv,key,budget,steal,q,v,cap,sh,proactive))
    bank=();received=injected=resets=0
    bank_state=_collective(comm,lambda:_VerifiedRUPBank(cnf,max_clauses=sh,max_clause_visits=rv,max_workspace_bytes=cap)) if sh else None
    done,witness,pending=_collective(comm,lambda:_scan(cnf,folder,rank,P,d,k,rv,key,w,cap))
    counts={t:0 for t in pending}; leases={}; errors=[]
    if not budget: pending.clear()
    # Isolated context, no conflict with user traffic or other CBI protocols.
    c=comm.Dup(); REQ,JOB,RESULT,LEMMA,ACK=11,12,13,14,15
    sends=[]; result_send=None; requested=None; retirement=None; drain=None
    retired=False; stopping=False; requests=dispatches=migrations=live_moves=0
    victim=(rank+1)%P
    sent_lengths=[0]*P if proactive else []
    received_lengths=[0]*P if proactive else []
    proactive_pending=None; proactive_cursor=(rank+1)%P
    proactive_packets=proactive_admissions=proactive_clause_items=0

    def report(exc):
        # Retain bounded diagnostic only; every error fails the whole campaign.
        if not errors: errors.append(f'{type(exc).__name__}: {exc}'[:1024])

    def send(data,dest,tag):
        req=c.isend(data,dest=dest,tag=tag); sends.append(req); return req

    def merge(chain,remote=False):
        nonlocal bank,received
        if not sh:return
        old=len(bank)
        bank=bank_state.merge(chain)
        if remote:received+=len(bank)-old

    def learn(t,proof):
        if sh and len(bank)<sh:
            merge(lift_prefix_rup_dev(cnf,d,t,proof,max_clauses=sh))

    def take(worker):
        if not pending: return None
        t=pending.popleft(); counts[t]+=1
        try:
            path=folder/f'{t:04x}.trail'; data=_read_bounded(path,bound) if path.exists() else None
            leases[t]=worker
            return t,data
        except Exception as exc:
            report(exc); return None

    def execute(packet):
        nonlocal injected,resets
        t,data=packet
        try:
            if data is not None and (not isinstance(data,bytes) or len(data)>bound): raise ValueError('invalid task checkpoint')
            model=_prefix_cnf(cnf,d,t,cap)
            with TemporaryDirectory(dir=folder,prefix='.async-worker-') as td:
                path=Path(td)/'record'; cp=None
                if data is not None:
                    path.write_bytes(data)
                    cp=read_cdcl_trail_checkpoint_dev(model,path,max_learned=k,max_workspace_bytes=cap)
                    path.unlink()
                kw=dict(max_transitions=q,max_clause_visits=v,max_learned=k,max_verify_visits=rv,max_workspace_bytes=cap)
                if sh:
                    z,added,reset=resume_shared_trail_dev(model,cp,bank,**kw);injected+=added;resets+=int(reset)
                    learn(t,z.result.proof)
                else:z=resume_trail_cdcl_dev(model,cp,**kw)
                if z.checkpoint is not None:
                    write_cdcl_trail_checkpoint_dev(model,z.checkpoint,path,max_learned=k,max_workspace_bytes=cap);kind='LIMIT'
                else:
                    _publish(path,key,t,w,z.result);kind=z.result.status
                return t,kind,_read_bounded(path,bound)
        except Exception as exc:
            report(exc); return t,'ERROR',b''

    def accept(worker,packet):
        nonlocal done,witness
        t,kind,data=packet
        if leases.get(t)!=worker: raise RuntimeError('unexpected async lease result')
        del leases[t]
        try:
            if not isinstance(data,bytes) or len(data)>bound: raise ValueError('invalid result payload')
            model=_prefix_cnf(cnf,d,t,cap); assignment=None
            with TemporaryDirectory(dir=folder,prefix='.async-check-') as td:
                path=Path(td)/'record';path.write_bytes(data)
                if kind=='LIMIT':
                    cp=read_cdcl_trail_checkpoint_dev(model,path,max_learned=k,max_workspace_bytes=cap)
                    _validate_trail(model,cp,k,rv,cap)
                    learn(t,cp.proof)
                elif kind in ('SAT','UNSAT'):
                    z=_read_proof(path,key,t,w,cnf.n,k)
                    if z.status!=kind or not verify_cdcl_dev(model,z,max_clause_visits=rv,max_learned=k,max_workspace_bytes=cap):raise ValueError('invalid async proof')
                    learn(t,z.proof)
                    assignment=z.assignment
                    if kind=='SAT' and (assignment&((1<<d)-1)!=t or not verify_sat_assignment_dev(cnf,assignment)):raise ValueError('invalid SAT prefix')
                else: raise ValueError('peer execution failed')
            _commit(folder/f'{t:04x}.{"trail" if kind=="LIMIT" else "proof"}',data,immutable=kind!='LIMIT')
            if kind=='LIMIT':
                if counts[t]<budget:pending.append(t)
            else:
                done+=1
                if kind=='SAT':witness=assignment
        except Exception as exc:report(exc)

    # Bounded outstanding replies: a peer cannot request again before receipt.
    # A worker cannot start another quantum until its previous result send ends.
    while True:
        progress=False
        sends[:]=[s for s in sends if not s.Test()]
        if result_send is not None and result_send.Test():result_send=None
        # Service results first to release home leases; never block on a peer.
        for tag in (RESULT,REQ):
            status=MPI.Status()
            for _ in range(P):
                if not c.Iprobe(source=MPI.ANY_SOURCE,tag=tag,status=status):break
                src=status.Get_source(); packet=c.recv(source=src,tag=tag);progress=True
                if tag==RESULT:accept(src,packet)
                else:
                    if sh:
                        try:merge(packet,True)
                        except Exception as exc:report(exc)
                        job=take(src);send((job,bank),src,JOB)
                    else:send(take(src),src,JOB)
        # Independent bounded sharing. An ACK denotes receipt and completed local
        # validation (or recorded fatal error), not agreement on the bank order.
        if proactive:
            status=MPI.Status()
            for _ in range(P):
                if not c.Iprobe(source=MPI.ANY_SOURCE,tag=LEMMA,status=status):break
                src=status.Get_source();packet=c.recv(source=src,tag=LEMMA);progress=True
                ack=-1
                try:
                    start,end,chain=packet
                    if type(start) is not int or type(end) is not int or not isinstance(chain,tuple) or not 0<=start<end<=sh or end-start!=len(chain) or start!=received_lengths[src]:
                        raise ValueError('invalid proactive lemma suffix')
                    old=len(bank);merge(chain,True);proactive_admissions+=len(bank)-old
                    received_lengths[src]=end;ack=end
                except Exception as exc:report(exc)
                send(ack,src,ACK)
            if proactive_pending is not None:
                peer,length=proactive_pending
                if c.Iprobe(source=peer,tag=ACK):
                    ack=c.recv(source=peer,tag=ACK);progress=True
                    if ack!=length:report(ValueError('invalid proactive lemma acknowledgement'))
                    sent_lengths[peer]=length;proactive_pending=None
        if requested is not None and c.Iprobe(source=requested,tag=JOB):
            home=requested;packet=c.recv(source=home,tag=JOB);requested=None;progress=True
            if sh:
                packet,chain=packet
                try:merge(chain,True)
                except Exception as exc:report(exc)
            if packet is not None:
                t,data=packet
                if t%P!=home:raise RuntimeError('unexpected async task owner')
                dispatches+=1;migrations+=1;live_moves+=int(data is not None)
                result_send=send(execute(packet),home,RESULT)
        # Home retirement is monotonic: no queued work and no leased tasks.
        if not retired and not pending and not leases:
            retirement=c.Ibarrier();retired=True;progress=True
        if retired and not stopping and retirement.Test():stopping=True;progress=True
        if proactive and not stopping and not errors and P>1 and bank and proactive_pending is None:
            # The receiver acknowledged every earlier entry: it admitted it,
            # already had it, or is permanently full (no eviction). Thus only
            # the new suffix needs transmission. No mutable bank state is sent.
            for _ in range(P):
                peer=proactive_cursor;proactive_cursor=(peer+1)%P
                if peer!=rank and sent_lengths[peer]<len(bank):
                    start=sent_lengths[peer];end=len(bank)
                    send((start,end,bank[start:end]),peer,LEMMA);proactive_pending=(peer,end)
                    proactive_packets+=1;proactive_clause_items+=end-start;progress=True;break
        if stopping:
            # Continue replying to pre-existing steals until everyone drains.
            if drain is None and requested is None and result_send is None and not sends and proactive_pending is None:
                drain=c.Ibarrier();progress=True
            if drain is not None and drain.Test():
                for s in sends:s.Wait()
                break
        elif requested is None and result_send is None:
            if pending:
                packet=take(rank);progress=True
                if packet is not None:
                    dispatches+=1;accept(rank,execute(packet))
            elif P>1 and requests<steal:
                send(bank if sh else None,victim,REQ);requested=victim;requests+=1;progress=True
                victim=(victim+1)%P
                if victim==rank:victim=(victim+1)%P
        if not progress:sleep(0.0001)
    c.Free()
    # Re-read independently from durable records; never trust scheduler counts.
    _collective(comm,lambda: (_ for _ in ()).throw(ValueError(errors[0])) if errors else None)
    done,witness,_=_collective(comm,lambda:_scan(cnf,folder,rank,P,d,k,rv,key,w,cap))
    rows=comm.allgather((done,witness,dispatches,migrations,live_moves,requests,received,injected,resets,proactive_packets,proactive_admissions,proactive_clause_items))
    total=sum(x[0] for x in rows);found=next((x[1] for x in rows if x[1] is not None),None)
    if found is not None and not verify_sat_assignment_dev(cnf,found):raise ValueError('invalid global SAT witness')
    return AsyncPeerPrefixDEVResult('SAT' if found is not None else 'UNSAT' if total==1<<d else 'LIMIT',found,d,key,P,total,*[sum(x[i] for x in rows) for i in range(2,12)])


def verify_async_peer_prefix_cdcl_dev(cnf,directory,result,*,comm,max_learned=10000,max_verify_visits=100000000,max_workspace_bytes=_CAP):
    """Use inherited independent durable proof verifier, not scheduler state."""
    if not all(comm.allgather(isinstance(result,AsyncPeerPrefixDEVResult))):return False
    _same(comm,result)
    z=MessagePrefixCDCLDEVResult(result.status,result.assignment,result.depth,result.model_digest,result.ranks,result.completed,0,result.dispatches,result.migrations,result.migrated_live)
    return verify_message_prefix_cdcl_dev(cnf,directory,z,comm=comm,max_learned=max_learned,max_verify_visits=max_verify_visits,max_workspace_bytes=max_workspace_bytes)
