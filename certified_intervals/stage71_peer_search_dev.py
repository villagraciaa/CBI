"""Coordinator-free persistent prefix search via shared POSIX advisory locks.
Healthy MPI ranks, reliable shared filesystem with flock, no MPI fault recovery.
"""
from pathlib import Path
from tempfile import NamedTemporaryFile
import os
from .combinatorial_dev import CNFDEV,_nat,_guard,_CAP,verify_sat_assignment_dev
from .advanced_quantum_dev import _collective,_same
from .stage71_persistent_dev import _identity,_publish,PersistentPrefixCDCLDEVResult
from .stage71_acceleration_dev import _prefix_cnf
from .trail_cdcl_dev import read_cdcl_trail_checkpoint_dev,write_cdcl_trail_checkpoint_dev,resume_trail_cdcl_dev
from .streamed_rup_dev import verify_streamed_prefix_cdcl_dev


def peer_trail_prefix_cdcl_dev(cnf,directory,*,depth=2,comm=None,max_dispatches_per_rank=10000,max_scan_attempts=1000000,max_transitions=128,max_clause_visits=10000000,max_learned=10000,max_verify_visits=100000000,max_word_work=1000000000,block_records=1024,max_workspace_bytes=_CAP):
    """Each worker scans its own cyclic tasks first, then peers' unfinished
    tasks and steals exclusive leases via nonblocking flock. No coordinator
    or per-quantum collective. Shared directory and working advisory locks
    required. Lock files persist; the OS releases leases on descriptor close.
    Final independently verified coverage determines SAT/UNSAT/LIMIT.
    """
    import fcntl
    r=0 if comm is None else comm.Get_rank();P=1 if comm is None else comm.Get_size()
    gather=lambda x:[x] if comm is None else comm.allgather(x)
    def admit():
        if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
        d=_nat(depth,0,min(12,cnf.n));q=_nat(max_transitions,1);budget=_nat(max_dispatches_per_rank,1);scan=_nat(max_scan_attempts,1);k=_nat(max_learned,1,100000);v=_nat(max_clause_visits,1);rv=_nat(max_verify_visits,1);ww=_nat(max_word_work,1);b=_nat(block_records,1,65536)
        key,w=_identity(cnf,d);_guard(max_workspace_bytes,65536+8*cnf.logical_bytes+2048*cnf.n+2048*len(cnf.clauses)+k*(4096+32*w)+512*((1<<d)+P)+8*b*w)
        folder=(Path(directory)/key).resolve();folder.mkdir(parents=True,exist_ok=True)
        return d,q,budget,scan,k,v,rv,ww,b,key,w,folder
    d,q,budget,scan,k,v,rv,ww,b,key,w,folder=_collective(comm,admit);_same(comm,(key,d,q,budget,scan,k,v,rv,ww,b,max_workspace_bytes,str(folder)))
    # Visibility probe, not a proof of network-filesystem locking semantics.
    def create_probe():
        if r:return None
        with NamedTemporaryFile(dir=folder,prefix='.visibility-',delete=False) as f:
            z=os.urandom(32);f.write(z);f.flush();os.fsync(f.fileno());return (f.name,z)
    probe=gather(_collective(comm,create_probe))[0]
    try:
        def visible():
            if Path(probe[0]).read_bytes()!=probe[1]:raise ValueError('shared filesystem visibility failed')
        _collective(comm,visible)
    finally:
        if r==0:Path(probe[0]).unlink(missing_ok=True)
    # Exclusive campaign across all existing schedulers is caller responsibility.
    def search():
        attempts=used=0;N=1<<d
        order=tuple(t for offset in range(P) for t in range((r+offset)%P,N,P))
        while used<budget and attempts<scan:
            progressed=False
            for t in order:
                if used>=budget or attempts>=scan:break
                attempts+=1;final=folder/f'{t:04x}.proof';trail=folder/f'{t:04x}.trail'
                if final.exists():continue
                with (folder/f'{t:04x}.lease').open('a+b') as lease:
                    try:fcntl.flock(lease.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    if final.exists():continue
                    c=_prefix_cnf(cnf,d,t,max_workspace_bytes)
                    cp=read_cdcl_trail_checkpoint_dev(c,trail,max_learned=k,max_workspace_bytes=max_workspace_bytes) if trail.exists() else None
                    z=resume_trail_cdcl_dev(c,cp,max_transitions=q,max_clause_visits=v,max_learned=k,max_verify_visits=rv,max_workspace_bytes=max_workspace_bytes)
                    if z.checkpoint is not None:write_cdcl_trail_checkpoint_dev(c,z.checkpoint,trail,max_learned=k,max_workspace_bytes=max_workspace_bytes)
                    else:_publish(final,key,t,w,z.result)
                    used+=1;progressed=True
                    if z.result.status=='SAT':return
            if not progressed:break
    _collective(comm,search)
    def final_local():
        done=0;witness=None
        for t in range(r,1<<d,P):
            path=folder/f'{t:04x}.proof'
            if not path.exists():continue
            if not verify_streamed_prefix_cdcl_dev(cnf,directory,depth=d,task=t,block_records=b,max_learned=k,max_word_work=ww,max_workspace_bytes=max_workspace_bytes):raise ValueError('invalid persisted proof')
            done+=1
            with path.open('rb') as f:
                h=f.read(77)
                if h[68]==1:
                    x=int.from_bytes(f.read(w),'little')
                    if not verify_sat_assignment_dev(cnf,x) or x&((1<<d)-1)!=t:raise ValueError('invalid witness')
                    witness=x
        return done,witness
    parts=gather(_collective(comm,final_local));done=sum(a for a,_ in parts);witness=next((x for _,x in parts if x is not None),None)
    return PersistentPrefixCDCLDEVResult('SAT' if witness is not None else 'UNSAT' if done==1<<d else 'LIMIT',witness,d,key,done)
