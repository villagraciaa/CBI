"""Bounded peer-to-peer ring transport of independently RUP-valid global lemmas.
Healthy dedicated communicator. No shared filesystem, asynchronous search or
MPI fault recovery. Banks are suitable for resumable_prefix_cdcl_dev.
"""
from hashlib import sha256
from itertools import islice
from struct import pack,unpack
from .combinatorial_dev import CNFDEV,_CAP,_guard,_nat
from .stage71_persistent_dev import _identity
from .stage71_proof_search_dev import _rup,_Limit
from .advanced_quantum_dev import _collective,_same


def exchange_rup_lemmas_dev(cnf,local_proof,*,comm=None,max_per_rank=256,max_bank=4096,max_clause_visits=100000000,max_workspace_bytes=_CAP):
    """Ring sendrecv, one bounded packed proof packet per rank per hop. Each
    origin chain must be independently RUP-valid against the original CNF,
    without empty clauses. Final bank sorted by origin, retaining dependency
    order and deduplicating. All ranks receive the same valid bank. Synchronous
    exchange boundary only, not a decentralized task scheduler.
    """
    r=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def admit():
        if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
        _nat(P,1,4096);k=_nat(max_per_rank,0,100000);cap=_nat(max_bank,0,100000);limit=_nat(max_clause_visits,1)
        if P*k>cap:raise ValueError('global lemma bank admission')
        if P>1 and not hasattr(comm,'sendrecv'):raise TypeError('sendrecv required')
        key,w=_identity(cnf,0);_guard(max_workspace_bytes,65536+4*cnf.logical_bytes+512*P+(cap+2*k)*(512+8*w))
        return k,cap,limit,bytes.fromhex(key),w
    k,cap,limit,key,w=_collective(comm,admit);_same(comm,(k,cap,limit,key,max_workspace_bytes))
    full=(1<<cnf.n)-1;visits=0
    def validate(rows):
        nonlocal visits
        db=list(cnf.clauses)
        def tick():
            nonlocal visits
            visits+=1
            if visits>limit:raise _Limit
        try:
            for p,q in rows:
                if p&q or not p|q or not _rup(db,(p,q),cnf.n,tick):raise ValueError('invalid global RUP lemma chain')
                db.append((p,q))
        except _Limit as exc:raise ValueError('lemma replay work budget') from exc
    def initial():
        rows=tuple((_nat(p,0,full),_nat(q,0,full)) for p,q in islice(iter(local_proof),k+1))
        if len(rows)>k:raise ValueError('local lemma count cap')
        validate(rows)
        body=key+pack('<II',r,len(rows))+b''.join(p.to_bytes(w,'little')+q.to_bytes(w,'little') for p,q in rows)
        return sha256(body).digest()+body,rows
    packet,rows=_collective(comm,initial);banks={r:rows}
    for hop in range(1,P):
        packet=comm.sendrecv(packet,dest=(r+1)%P,sendtag=71,source=(r-1)%P,recvtag=71)
        def receive():
            if not isinstance(packet,bytes) or not 72<=len(packet)<=72+2*w*k or sha256(packet[32:]).digest()!=packet[:32] or packet[32:64]!=key:raise ValueError('lemma packet checksum/model/size')
            origin,count=unpack('<II',packet[64:72])
            if origin!=(r-hop)%P or count>k or len(packet)!=72+2*w*count:raise ValueError('lemma packet identity/count')
            rows=tuple((_nat(int.from_bytes(packet[i:i+w],'little'),0,full),_nat(int.from_bytes(packet[i+w:i+2*w],'little'),0,full)) for i in range(72,len(packet),2*w))
            validate(rows);return origin,rows
        origin,rows=_collective(comm,receive);banks[origin]=rows
    # Monotonic RUP: adding previously proved clauses cannot invalidate an
    # independent chain, and duplicate removal preserves all dependencies.
    return tuple(dict.fromkeys(cl for origin in range(P) for cl in banks[origin]))
