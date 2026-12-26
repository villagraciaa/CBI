"""DEV80 propagation-fixpoint checkpoints for watched CDCL. Adapted from
stage71_acceleration_dev.solve_watched_cdcl_dev (DEV76). No live MPI/GPU.
"""
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
from tempfile import NamedTemporaryFile
import os,struct
from .combinatorial_dev import CNFDEV,_nat,_guard,_bits,_CAP
from .stage71_paged_cnf_dev import _new_clause_db
from .stage71_watch_templates_dev import _watch_seed_rows
from .stage71_proof_search_dev import CDCLDEVResult,_Limit,verify_cdcl_dev
from .stage71_recovery_dev import _validate_partial
from .stage71_persistent_dev import _identity

@dataclass(frozen=True,slots=True)
class CDCLTrailCheckpointDEV:
    model_digest:str
    proof:tuple
    trail:tuple  # (literal index, decision level, reason clause index or None)

@dataclass(frozen=True,slots=True)
class TrailCDCLDEVResult:
    result:CDCLDEVResult
    checkpoint:CDCLTrailCheckpointDEV|None

def resume_trail_cdcl_dev(cnf,checkpoint=None,*,max_transitions=1000,max_clause_visits=10_000_000,max_learned=10000,max_verify_visits=100_000_000,max_workspace_bytes=_CAP,seed_proof=()):
    """Resume a fully propagated live trail. Revalidate RUP prefix, implication
    reasons, level sequence and complete propagation before rebuilding watches.
    Quantum measured in decisions/conflict transitions; a hard visit exhaustion
    raises, leaving the caller's prior checkpoint intact. Final proof is replayed.
    """
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    n=cnf.n;k=_nat(max_learned,1,100000);limit=_nat(max_clause_visits,1);quantum=_nat(max_transitions,1);rv=_nat(max_verify_visits,1);key,_=_identity(cnf,0)
    _guard(max_workspace_bytes,4*cnf.logical_bytes+65536+2048*n+1024*len(cnf.clauses)+k*(2048+16*((n+7)//8)))
    if checkpoint is not None:
        if not isinstance(checkpoint,CDCLTrailCheckpointDEV) or checkpoint.model_digest!=key:raise ValueError('wrong checkpoint identity')
        if len(checkpoint.trail)>n:raise ValueError('trail count limit')
        _validate_partial(cnf,checkpoint.proof,k,rv,max_workspace_bytes)
    from itertools import islice
    seed=tuple(islice(iter(seed_proof),k+1))
    if seed:
        if checkpoint is not None:raise ValueError("seed proof requires root restart")
        _validate_partial(cnf,seed,k,rv,max_workspace_bytes)
    db=_new_clause_db(cnf);proof=list(seed) if checkpoint is None else list(checkpoint.proof);db.extend(proof);watch=[None]*len(db);lists=[[] for _ in range(2*n)]
    trail=[];levels=[0]*n;reason=[None]*n;t=f=0;level=head=visits=0;full=(1<<n)-1
    def tick():
        nonlocal visits
        visits+=1
        if visits>limit:raise _Limit
    def lit(j,p):return 2*j+(0 if p else 1)
    def truth(l):
        b=1<<(l//2)
        return 1 if (f if l&1 else t)&b else -1 if (t if l&1 else f)&b else 0
    def assign(l,why):
        nonlocal t,f
        j=l//2;b=1<<j;levels[j]=level;reason[j]=why;trail.append(l)
        if l&1:f|=b
        else:t|=b
    def register(ci,a,b):
        watch[ci]=[a,b];lists[a].append(ci)
        if a!=b:lists[b].append(ci)
    def learn(cl):
        if len(proof)>=k:raise _Limit
        proof.append(cl);db.append(cl);watch.append(None);return len(db)-1
    def propagate():
        nonlocal head
        while head<len(trail):
            dead=trail[head]^1;head+=1;bucket=lists[dead];i=0
            while i<len(bucket):
                tick();ci=bucket[i];a,b=watch[ci];other=b if a==dead else a
                if truth(other)==1:i+=1;continue
                p,q=db[ci];exclude=(1<<(dead//2))|(1<<(other//2))
                pp=p&~f&~exclude;qq=q&~t&~exclude
                if pp or qq:
                    bit=(pp&-pp) if pp else (qq&-qq);new=lit(bit.bit_length()-1,bool(pp))
                    if a==dead:watch[ci][0]=new
                    else:watch[ci][1]=new
                    bucket[i]=bucket[-1];bucket.pop();lists[new].append(ci);continue
                z=truth(other)
                if z<0:return ci
                if z==0:assign(other,ci)
                i+=1
        return None
    def backjump(target):
        nonlocal t,f,head,level
        while trail and levels[trail[-1]//2]>target:
            l=trail.pop();j=l//2;b=1<<j;t&=~b;f&=~b;levels[j]=0;reason[j]=None
        head=min(head,len(trail));level=target
    def done(status,assignment):
        r=CDCLDEVResult(status,assignment,tuple(proof),visits)
        if not verify_cdcl_dev(cnf,r,max_clause_visits=rv,max_learned=k,max_workspace_bytes=max_workspace_bytes):raise ArithmeticError('final independent replay failed')
        return TrailCDCLDEVResult(r,None)
    def snapshot():
        c=CDCLTrailCheckpointDEV(key,tuple(proof),tuple((l,levels[l//2],reason[l//2]) for l in trail))
        return TrailCDCLDEVResult(CDCLDEVResult('LIMIT',None,tuple(proof),visits),c)
    transitions=0
    try:
        conflict=None
        if checkpoint is not None:
            for l,d,why in checkpoint.trail:
                tick();l=_nat(l,0,2*n-1);d=_nat(d,0,n)
                if truth(l)!=0:raise ValueError('duplicate trail variable')
                if why is None:
                    if d!=level+1:raise ValueError('invalid decision level')
                    level=d
                else:
                    why=_nat(why,0,len(db)-1)
                    if d!=level:raise ValueError('invalid implication level')
                    p,q=db[why];bit=1<<(l//2)
                    if p&q or p&t or q&f or (p|q)&~(t|f)!=bit or bool(p&bit)==bool(l&1):raise ValueError('invalid implication reason')
                assign(l,why)
            # A fresh watch structure for the same propagated assignment. Prefer
            # two nonfalse literals; if only a true literal remains, pair with
            # the false literal at the greatest decision level.
            for ci,(p,q) in enumerate(_watch_seed_rows(db,t,f)):
                tick()
                if p&q:continue
                z=p|q;live=(p&~f)|(q&~t);a0=live&-live
                if not a0:raise ValueError('conflicting checkpoint')
                j=a0.bit_length()-1;a=lit(j,bool(p&a0));other=live^a0
                if other:
                    b0=other&-other;register(ci,a,lit(b0.bit_length()-1,bool(p&b0)))
                else:
                    if truth(a)!=1:raise ValueError('checkpoint not at propagation fixpoint')
                    dead=z^a0
                    if dead:
                        j=max(_bits(dead),key=lambda x:levels[x]);register(ci,a,lit(j,bool(p&(1<<j))))
                    else:register(ci,a,a)
            head=len(trail)
        else:
            for ci,(p,q) in enumerate(_watch_seed_rows(db)):
                tick()
                if p&q:continue
                if not p|q:conflict=ci;break
                z=p|q;j=(z&-z).bit_length()-1;a=lit(j,bool(p>>j&1));z&=~(1<<j)
                if not z:
                    register(ci,a,a)
                    if truth(a)<0:conflict=ci;break
                    if truth(a)==0:assign(a,ci)
                else:
                    j=(z&-z).bit_length()-1;register(ci,a,lit(j,bool(p>>j&1)))
        while True:
            if conflict is None:conflict=propagate()
            if conflict is not None:
                if level==0:
                    learn((0,0));return done('UNSAT',None)
                p,q=db[conflict];current=sum(1<<j for j in _bits(p|q) if levels[j]==level)
                for l in reversed(trail):
                    if not current&(current-1):break
                    j=l//2;b=1<<j
                    if not current&b:continue
                    tick();ci=reason[j]
                    if ci is None:raise RuntimeError('invalid implication graph')
                    a,c=db[ci];p=(p|a)&~b;q=(q|c)&~b
                    if p&q:raise RuntimeError('tautological resolvent')
                    current=sum(1<<j for j in _bits(p|q) if levels[j]==level)
                if not current:raise RuntimeError('missing asserting literal')
                j=current.bit_length()-1;a=lit(j,bool(p&current));rest=(p|q)&~current
                h=max(_bits(rest),key=lambda x:levels[x],default=None);target=0 if h is None else levels[h]
                ci=learn((p,q));backjump(target);register(ci,a,a if h is None else lit(h,bool(p>>h&1)))
                if truth(a)!=0:raise RuntimeError('nonasserting learned clause')
                assign(a,ci);conflict=None;transitions+=1;continue
            free=full&~(t|f)
            if not free:return done('SAT',t)
            if transitions>=quantum:return snapshot()
            level+=1;assign(lit((free&-free).bit_length()-1,True),None);transitions+=1
    except _Limit as exc:raise ValueError('trail quantum exceeded clause-visit or learned-clause budget; prior checkpoint unchanged') from exc


def write_cdcl_trail_checkpoint_dev(cnf,checkpoint,path,*,max_learned=10000,max_workspace_bytes=_CAP):
    """Atomic checksum-protected checkpoint. Semantic validation on resume.
    Exclusive writer, shared POSIX semantics, no authenticated rollback defense.
    """
    if not isinstance(cnf,CNFDEV) or not isinstance(checkpoint,CDCLTrailCheckpointDEV):raise TypeError('CNFDEV and trail checkpoint required')
    key,w=_identity(cnf,0);n=cnf.n;k=_nat(len(checkpoint.proof),0,_nat(max_learned,1,100000));t=_nat(len(checkpoint.trail),0,n)
    if checkpoint.model_digest!=key:raise ValueError('checkpoint model mismatch')
    _guard(max_workspace_bytes,65536+4*(80+2*w*k+12*t));mask=(1<<n)-1
    body=bytearray(bytes.fromhex(key)+struct.pack('<IIQ',n,t,k))
    for p,q in checkpoint.proof:
        body.extend(_nat(p,0,mask).to_bytes(w,'little'));body.extend(_nat(q,0,mask).to_bytes(w,'little'))
    for l,d,r in checkpoint.trail:body.extend(struct.pack('<III',_nat(l,0,2*n-1),_nat(d,0,n),0 if r is None else 1+_nat(r,0,len(cnf.clauses)+k-1)))
    path=Path(path);tmp=None
    try:
        with NamedTemporaryFile(dir=path.parent,prefix='.trail-',delete=False) as f:
            tmp=f.name;f.write(sha256(body).digest());f.write(body);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path);tmp=None
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        if tmp is not None:os.unlink(tmp)
    return sha256(body).hexdigest()


def read_cdcl_trail_checkpoint_dev(cnf,path,*,max_learned=10000,max_workspace_bytes=_CAP):
    """Read bounded binary checkpoint and check SHA and model identity.
    Full RUP and implication semantics checked by resume_trail_cdcl_dev.
    """
    if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
    key,w=_identity(cnf,0);n=cnf.n;k=_nat(max_learned,1,100000);limit=80+2*w*k+12*n
    _guard(max_workspace_bytes,65536+4*limit+k*(256+4*w)+256*n)
    with Path(path).open('rb') as f:z=f.read(limit+1)
    if not 80<=len(z)<=limit or sha256(z[32:]).digest()!=z[:32] or z[32:64]!=bytes.fromhex(key):raise ValueError('checkpoint checksum, size or identity')
    nn,t,K=struct.unpack('<IIQ',z[64:80]);end=80+2*w*K
    if nn!=n or t>n or K>k or len(z)!=end+12*t:raise ValueError('checkpoint geometry')
    proof=tuple((int.from_bytes(z[i:i+w],'little'),int.from_bytes(z[i+w:i+2*w],'little')) for i in range(80,end,2*w))
    trail=tuple((l,d,None if r==0 else r-1) for l,d,r in struct.iter_unpack('<III',z[end:]))
    return CDCLTrailCheckpointDEV(key,proof,trail)


def _dispatch_trail_tasks(wire,rank,P,pending,work,budget,any_source):
    """Coordinator-owned FIFO of disjoint prefix tasks. Worker errors drain
    outstanding commands before stop. Does not tolerate MPI rank loss.
    Returns (error,dispatches) on root, None elsewhere.
    """
    from collections import deque
    if P==1:
        q=deque(pending);count=0
        while q and count<budget:
            t=q.popleft();count+=1
            try:status=work(t)
            except Exception as exc:return (f'{type(exc).__name__}: {exc}',count)
            if status=='SAT':break
            if status=='LIMIT':q.append(t)
        return None,count
    if rank==0:
        q=deque(pending);active={};count=0;stop=False;err=None
        def send(r):
            nonlocal count
            if q and not stop and count<budget:
                t=q.popleft();active[r]=t;count+=1;wire.send(t,dest=r,tag=1)
            else:wire.send(None,dest=r,tag=1)
        for r in range(1,P):send(r)
        while active:
            r,t,status,error=wire.recv(source=any_source,tag=2)
            if r not in active or active[r]!=t:raise RuntimeError('invalid worker protocol')
            del active[r]
            if error is not None:err=error if err is None else err;stop=True
            elif status=='SAT':stop=True
            elif status=='LIMIT':q.append(t)
            elif status!='UNSAT':err='invalid worker result';stop=True
            send(r)
        return err,count
    while True:
        t=wire.recv(source=0,tag=1)
        if t is None:break
        try:status=work(t);error=None
        except Exception as exc:status=None;error=f'{type(exc).__name__}: {exc}'
        wire.send((rank,t,status,error),dest=0,tag=2)
    return None


def async_trail_prefix_cdcl_dev(cnf,directory,*,depth=2,comm=None,max_dispatches=10000,max_transitions=128,max_clause_visits=10_000_000,max_learned=10000,max_verify_visits=100_000_000,max_word_work=1_000_000_000,block_records=1024,max_workspace_bytes=_CAP):
    """Asynchronous coordinator dispatch with persisted fixpoint trails.
    Shared POSIX filesystem and exclusive campaign; one task owner at a time.
    Reuses DEV77 completed proof files, verifies them independently by streaming.
    No peer-to-peer stealing, no rank-loss recovery, no real MPI certification.
    """
    from .advanced_quantum_dev import _collective,_same
    from .stage71_acceleration_dev import _prefix_cnf
    from .stage71_persistent_dev import PersistentPrefixCDCLDEVResult,_publish
    from .streamed_rup_dev import verify_streamed_prefix_cdcl_dev
    from .combinatorial_dev import verify_sat_assignment_dev
    rank=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    def admit():
        if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
        d=_nat(depth,0,min(12,cnf.n));budget=_nat(max_dispatches,1);q=_nat(max_transitions,1);k=_nat(max_learned,1,100000);v=_nat(max_clause_visits,1);rv=_nat(max_verify_visits,1);ww=_nat(max_word_work,1);b=_nat(block_records,1,65536)
        key,w=_identity(cnf,d);_guard(max_workspace_bytes,65536+8*cnf.logical_bytes+2048*cnf.n+2048*len(cnf.clauses)+k*(4096+32*w)+512*((1<<d)+P)+8*b*w)
        folder=Path(directory)/key;folder.mkdir(parents=True,exist_ok=True)
        return d,budget,q,k,v,rv,ww,b,key,w,folder
    d,budget,q,k,v,rv,ww,b,key,w,folder=_collective(comm,admit);_same(comm,(key,d,budget,q,k,v,rv,ww,b,max_workspace_bytes))
    def work(t):
        final=folder/f'{t:04x}.proof';trail=folder/f'{t:04x}.trail';c=_prefix_cnf(cnf,d,t,max_workspace_bytes)
        if final.exists():raise ValueError('task already published')
        cp=read_cdcl_trail_checkpoint_dev(c,trail,max_learned=k,max_workspace_bytes=max_workspace_bytes) if trail.exists() else None
        r=resume_trail_cdcl_dev(c,cp,max_transitions=q,max_clause_visits=v,max_learned=k,max_verify_visits=rv,max_workspace_bytes=max_workspace_bytes)
        if r.checkpoint is not None:
            write_cdcl_trail_checkpoint_dev(c,r.checkpoint,trail,max_learned=k,max_workspace_bytes=max_workspace_bytes)
        else:_publish(final,key,t,w,r.result)
        return r.result.status
    pending=_collective(comm,lambda:tuple(t for t in range(1<<d) if not (folder/f'{t:04x}.proof').exists()) if rank==0 else ())
    if P==1:receipt=_dispatch_trail_tasks(None,0,1,pending,work,budget,-1)
    else:
        from mpi4py import MPI
        wire=comm.Dup()
        try:receipt=_dispatch_trail_tasks(wire,rank,P,pending,work,budget,MPI.ANY_SOURCE)
        finally:wire.Free()
        receipt=comm.bcast(receipt,root=0)
    if receipt[0] is not None:raise ValueError('async CDCL worker: '+receipt[0])
    def final_local():
        done=0;witness=None
        for t in range(rank,1<<d,P):
            path=folder/f'{t:04x}.proof'
            if not path.exists():continue
            if not verify_streamed_prefix_cdcl_dev(cnf,directory,depth=d,task=t,block_records=b,max_learned=k,max_word_work=ww,max_workspace_bytes=max_workspace_bytes):raise ValueError('invalid persisted proof')
            done+=1
            with path.open('rb') as f:
                hdr=f.read(77)
                if hdr[68]==1:
                    x=int.from_bytes(f.read(w),'little')
                    if not verify_sat_assignment_dev(cnf,x) or x&((1<<d)-1)!=t:raise ValueError('invalid witness')
                    witness=x
        return done,witness
    pair=_collective(comm,final_local);parts=[pair] if comm is None else comm.allgather(pair)
    done=sum(x[0] for x in parts);witness=next((x[1] for x in parts if x[1] is not None),None)
    return PersistentPrefixCDCLDEVResult('SAT' if witness is not None else 'UNSAT' if done==1<<d else 'LIMIT',witness,d,key,done)
