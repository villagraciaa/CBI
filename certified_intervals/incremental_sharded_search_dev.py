"""DEV69 incremental proof storage. Shared POSIX filesystem, one job per key.
No runtime certification; model replication and full replay remain.
"""
from __future__ import annotations
import json, os
from hashlib import sha256
from tempfile import NamedTemporaryFile
from pathlib import Path
from .advanced_quantum_dev import _collective, _same
from .combinatorial_dev import _nat, _guard
from .distributed_search_dev import _best
from .adaptive_search_dev import _children
from .sharded_search_dev import _ShardModel, ShardedAsyncSearchDEV, _summary, _result, _CAP

class _IncrementalModel(_ShardModel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._cursor=None
        # DEV68 filecap is per whole proof; each new segment is separately bounded.
        self.segcap=self.filecap+4096+(self.n+3)//4

    def _prefix(self,t):
        return f'{self.key}.{t:05d}.seg.'

    def _taskdir(self,directory,t):
        return directory/(self._prefix(t)+'d')

    def _segments(self,directory,t):
        prefix=self._prefix(t)
        paths=[]
        taskdir=self._taskdir(directory,t)
        for p in taskdir.glob(prefix+'*'):
            suffix=p.name[len(prefix):]
            if len(suffix)!=8 or not suffix.isascii() or not suffix.isdecimal():
                raise ValueError('invalid segment filename')
            paths.append(p)
            if len(paths)>self.mr+1:raise ValueError('segment cap')
        paths.sort()
        for i,p in enumerate(paths):
            if p.name!=prefix+f'{i:08d}':raise ValueError('missing proof segment')
        return paths

    def read(self,directory,t):
        # Explicitly reject mixed formats. Original DEV68 verifier stays available.
        if self.path(directory,t).exists():raise ValueError('legacy proof present; use a separate incremental directory')
        records=[];best=0;x=None;pending=self.initial(t);nid=1;prev='0'*64
        paths=self._segments(directory,t)
        for seq,p in enumerate(paths):
            if x is not None:raise ValueError('segment after SAT witness')
            with p.open('rb') as f:raw=f.read(self.segcap+1)
            _guard(self.segcap,len(raw));digest,body=raw.split(b'\n',1)
            h=sha256(body).hexdigest()
            if digest!=h.encode():raise ValueError('segment checksum mismatch')
            obj=json.loads(body)
            if (type(obj) is not dict or set(obj)!={'schema','key','task','seq','prev','start','best','assignment','delta'}
                or type(obj['schema']) is not int or obj['schema']!=2 or obj['key']!=self.key
                or type(obj['task']) is not int or obj['task']!=t or type(obj['seq']) is not int or obj['seq']!=seq
                or obj['prev']!=prev or type(obj['start']) is not int or obj['start']!=len(records)):
                raise ValueError('segment identity/chain mismatch')
            b=self.valid_best(obj['best']);a=obj['assignment'];delta=obj['delta']
            if _best(best,b)!=b:raise ValueError('incumbent regression')
            if a is not None:self.valid_sat(t,a)
            if type(delta) is not list or len(records)+len(delta)>self.mr or (not delta and a is None):
                raise ValueError('invalid segment delta')
            for rec in delta:
                if type(rec) is not list or len(rec)!=2:raise ValueError('bad proof record')
                i=_nat(rec[0],0,2*self.mr)
                if i not in pending:raise ValueError('missing or duplicate proof node')
                children=_children(self.model,self.kind,self.adj,pending.pop(i),rec[1],b.bit_count())
                for state in children:pending[nid]=state;nid+=1
                records.append((i,rec[1]))
            best,x,prev=b,a,h
        self._cursor=(directory,t,len(paths),prev,len(records),best,x)
        return records,best,x,pending,nid

    def write(self,directory,t,records,best,x):
        if self._cursor is None:raise ValueError('read before append')
        d,task,seq,prev,start,old_best,old_x=self._cursor
        if d!=directory or task!=t or old_x is not None or not start<=len(records)<=self.mr:
            raise ValueError('stale or invalid append cursor')
        best=self.valid_best(best)
        if _best(old_best,best)!=best:raise ValueError('incumbent regression')
        if x is not None:self.valid_sat(t,x)
        delta=records[start:]
        if not delta and x is None:return
        body=json.dumps(dict(schema=2,key=self.key,task=t,seq=seq,prev=prev,start=start,best=best,assignment=x,delta=delta),separators=(',',':'),sort_keys=True).encode()
        h=sha256(body).hexdigest();raw=h.encode()+b'\n'+body;_guard(self.segcap,len(raw))
        taskdir=self._taskdir(directory,t)
        taskdir.mkdir(exist_ok=True)
        # Persist creation of the per-task directory before publishing a segment.
        fd=os.open(directory,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
        try:os.fsync(fd)
        finally:os.close(fd)
        target=taskdir/(self._prefix(t)+f'{seq:08d}');tmp=None
        try:
            with NamedTemporaryFile(dir=taskdir,prefix='.cbi-segment-',delete=False) as f:
                tmp=f.name;f.write(raw);f.flush();os.fsync(f.fileno())
            # Atomic create, never overwrite. Stale competing writer fails closed.
            os.link(tmp,target)
            fd=os.open(taskdir,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
            try:os.fsync(fd)
            finally:os.close(fd)
        finally:
            if tmp is not None:os.unlink(tmp)
        self._cursor=(directory,t,seq+1,h,len(records),best,x)

class IncrementalShardedAsyncSearchDEV(ShardedAsyncSearchDEV):
    """Same asynchronous CPU/GPU/MPI search, append-only proof segments.
    Requires a new proof directory, exclusive job ownership and POSIX hard links.
    """
    _model_class=_IncrementalModel
    certified=False

def verify_incremental_sharded_search_dev(model,directory,*,kind='sat',independent=False,depth=0,comm=None,max_records=10_000,max_workspace_bytes=_CAP):
    """Independent distributed replay of committed segments, never production certified."""
    def prepare():
        m=_IncrementalModel(model,kind,independent,depth,_nat(max_workspace_bytes,1),max_records,1,1 if comm is None else comm.Get_size())
        d=Path(directory).resolve(strict=True)
        if not d.is_dir():raise ValueError('shared proof directory required')
        return m,d
    m,d=_collective(comm,prepare);_same(comm,(m.key,str(d),m.mr,m.cap,'incremental-v2'))
    return _result(m,d,_summary(m,d,comm),0,0)
