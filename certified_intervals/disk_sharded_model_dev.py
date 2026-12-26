"""DEV70 immutable shared-filesystem model blocks and bounded CPU cache.
No MPI/GPU runtime certification. Model writers are single-owner; readers never
modify files. SHA-256 protects integrity, not authentication or hostile writers.
"""
from __future__ import annotations
from collections import OrderedDict
from hashlib import sha256
from pathlib import Path
import json
import os
from .combinatorial_dev import _nat, _guard, _bits, _color
from .graph_theory_dev import GraphCSRDEV
from .advanced_quantum_dev import _collective, _same
from .incremental_sharded_search_dev import _IncrementalModel, IncrementalShardedAsyncSearchDEV
from .sharded_search_dev import _CAP, _summary, _result

_MAX_ROWS=1_000_000
_MAX_BLOCK=4*1024**2
_MAX_MANIFEST=16*1024**2


def _header(kind,n,count):
    return b'CBI-disk-model-v1\0'+kind.encode()+b'\0'+n.to_bytes(8,'little')+count.to_bytes(8,'little')


def _syncdir(path):
    fd=os.open(path,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
    try:os.fsync(fd)
    finally:os.close(fd)


def _write(path,data):
    with path.open('xb') as f:
        f.write(data);f.flush();os.fsync(f.fileno())


def _read(path,n):
    with path.open('rb') as f:data=f.read(n+1)
    if len(data)!=n:raise ValueError('wrong model block size')
    return data


class DiskShardedModelDEV:
    """Fixed-width content-addressed SAT clauses or undirected graph rows.

    `create_cnf` accepts a streaming literal source; `create_graph` accepts an
    already canonical undirected GraphCSRDEV on the writer only. Graph weights
    are intentionally discarded: clique and independent set are unweighted.
    Open verifies every block, the model digest and graph symmetry. Workers keep
    only a bounded raw-byte LRU. Every cache miss rechecks the block digest.
    Shared filesystem required. Logical cap is not a process RSS guarantee.
    """
    certified=False
    __slots__=('directory','kind','n','count','width','rowbytes','rows_per_block',
               'hashes','digest','cache_bytes','max_workspace_bytes','logical_bytes',
               '_cache','_used','_sealed')
    def __setattr__(self,k,v):
        if getattr(self,'_sealed',False):raise AttributeError('immutable model descriptor')
        object.__setattr__(self,k,v)
    def __delattr__(self,k):raise AttributeError('immutable model descriptor')

    @classmethod
    def create_cnf(cls,directory,n,clauses,*,clause_count,max_literals=1_000_000,
                   block_bytes=65536,cache_bytes=4*1024**2,max_workspace_bytes=_CAP):
        n=_nat(n,0,4096);count=_nat(clause_count,0,_MAX_ROWS);lim=_nat(max_literals,0)
        from operator import index
        def rows():
            seen=0
            for clause in clauses:
                p=q=0
                for lit in clause:
                    if isinstance(lit,bool):raise TypeError('integer literal required')
                    lit=index(lit);seen+=1
                    if seen>lim or not 1<=abs(lit)<=n:raise ValueError('literal limit or invalid literal')
                    if lit>0:p|=1<<(lit-1)
                    else:q|=1<<(-lit-1)
                yield p,q
        return cls._create(directory,'sat',n,count,rows(),block_bytes,cache_bytes,max_workspace_bytes)

    @classmethod
    def create_graph(cls,directory,graph,*,block_bytes=65536,cache_bytes=4*1024**2,max_workspace_bytes=_CAP):
        if not isinstance(graph,GraphCSRDEV) or graph.directed:raise ValueError('undirected GraphCSRDEV required')
        n=_nat(graph.n,0,4096)
        def rows():
            for u in range(n):
                r=0
                for v,_ in graph.neighbors(u):r|=1<<v
                yield (r,)
        return cls._create(directory,'clique',n,n,rows(),block_bytes,cache_bytes,max_workspace_bytes)

    @classmethod
    def _create(cls,directory,kind,n,count,rows,block_bytes,cache_bytes,cap):
        w=max(1,(n+7)//8);rb=w*(2 if kind=='sat' else 1)
        block_bytes=_nat(block_bytes,rb,_MAX_BLOCK);rp=block_bytes//rb
        cache_bytes=_nat(cache_bytes,block_bytes);cap=_nat(cap,1)
        nb=(count+rp-1)//rp
        _guard(cap,cache_bytes+4*block_bytes+512*nb+16384)
        if 80*nb+1024>_MAX_MANIFEST:raise ValueError('model manifest limit')
        d=Path(directory).absolute();d.mkdir() # exclusive; partial creation never opens
        _syncdir(d.parent);h=sha256(_header(kind,n,count));hashes=[];it=iter(rows)
        for i in range(nb):
            data=bytearray();nr=min(rp,count-i*rp)
            for _ in range(nr):
                row=next(it,None)
                if row is None:raise ValueError('too few model rows')
                for val in row:data.extend(_nat(val,0,(1<<n)-1).to_bytes(w,'little'))
            if len(data)!=nr*rb:raise ValueError('invalid model row width')
            h.update(data);hashes.append(sha256(data).hexdigest());_write(d/f'{i:08d}.bin',data)
        if next(it,None) is not None:raise ValueError('too many model rows')
        obj=dict(schema=1,kind=kind,n=n,count=count,rows_per_block=rp,hashes=hashes,digest=h.hexdigest())
        data=json.dumps(obj,sort_keys=True,separators=(',',':')).encode()
        _write(d/'.manifest.tmp',data);os.link(d/'.manifest.tmp',d/'manifest.json');_syncdir(d)
        (d/'.manifest.tmp').unlink();_syncdir(d)
        return cls(d,cache_bytes=cache_bytes,max_workspace_bytes=cap,expected_digest=h.hexdigest())

    def __init__(self,directory,*,cache_bytes=4*1024**2,max_workspace_bytes=_CAP,expected_digest=None):
        self.directory=Path(directory).resolve(strict=True);cap=_nat(max_workspace_bytes,1)
        p=self.directory/'manifest.json';size=p.stat().st_size
        _guard(min(cap,_MAX_MANIFEST),size*8+4096)
        obj=json.loads(_read(p,size))
        if type(obj) is not dict or set(obj)!={'schema','kind','n','count','rows_per_block','hashes','digest'} or type(obj['schema']) is not int or obj['schema']!=1 or obj['kind'] not in ('sat','clique'):raise ValueError('invalid model manifest')
        self.kind=obj['kind'];self.n=_nat(obj['n'],0,4096);self.count=_nat(obj['count'],0,_MAX_ROWS)
        if self.kind=='clique' and self.count!=self.n:raise ValueError('invalid graph row count')
        self.width=max(1,(self.n+7)//8);self.rowbytes=self.width*(2 if self.kind=='sat' else 1)
        self.rows_per_block=_nat(obj['rows_per_block'],1,_MAX_BLOCK//self.rowbytes)
        nb=(self.count+self.rows_per_block-1)//self.rows_per_block;bs=self.rows_per_block*self.rowbytes
        def hexhash(s):return type(s) is str and len(s)==64 and all(c in '0123456789abcdef' for c in s)
        if type(obj['hashes']) is not list or len(obj['hashes'])!=nb or not all(hexhash(s) for s in obj['hashes']) or not hexhash(obj['digest']):raise ValueError('invalid model hashes')
        self.hashes=tuple(obj['hashes']);self.digest=obj['digest'];self.cache_bytes=_nat(cache_bytes,bs)
        self.max_workspace_bytes=cap;self.logical_bytes=self.cache_bytes+4*bs+512*nb+16384
        _guard(cap,self.logical_bytes+size*8);self._cache=OrderedDict();self._used=0
        if expected_digest is not None and self.digest!=expected_digest:raise ValueError('unexpected model digest')
        self._validate_contents()
        self._sealed=True

    def _validate_contents(self):
        nb=len(self.hashes)
        h=sha256(_header(self.kind,self.n,self.count));mask=(1<<self.n)-1
        for i in range(nb):
            data=self._block(i);h.update(data)
            for j in range(0,len(data),self.rowbytes):
                for k in range(j,j+self.rowbytes,self.width):
                    val=int.from_bytes(data[k:k+self.width],'little')
                    if val&~mask:raise ValueError('model bits out of range')
                if self.kind=='clique' and int.from_bytes(data[j:j+self.width],'little')&(1<<(i*self.rows_per_block+j//self.rowbytes)):raise ValueError('graph self loop')
        if h.hexdigest()!=self.digest:raise ValueError('model digest mismatch')
        if self.kind=='clique':
            # Verify symmetry in blocks, retaining at most two raw blocks plus LRU.
            rp=self.rows_per_block
            for i in range(nb):
                a=self._block(i);na=len(a)//self.width
                for j in range(i,nb):
                    b=self._block(j);nj=len(b)//self.width
                    # Both directions compared; weights deliberately irrelevant.
                    w=self.width
                    for u in range(na):
                        ub,us=divmod(i*rp+u,8);start=u+1 if i==j else 0
                        for v in range(start,nj):
                            vb,vs=divmod(j*rp+v,8)
                            if ((a[u*w+vb]>>vs)&1)!=((b[v*w+ub]>>us)&1):raise ValueError('asymmetric graph')

    def _block(self,i):
        if i in self._cache:
            self._cache.move_to_end(i);return self._cache[i]
        n=min(self.rows_per_block,self.count-i*self.rows_per_block)*self.rowbytes
        # Account cache entries as well as payload. A block too large for cache
        # including entry overhead is returned uncached; working block budget covers it.
        data=_read(self.directory/f'{i:08d}.bin',n)
        if sha256(data).hexdigest()!=self.hashes[i]:raise ValueError('model block checksum mismatch')
        cost=n+256
        if cost<=self.cache_bytes:
            while self._used+cost>self.cache_bytes:
                _,old=self._cache.popitem(last=False);object.__setattr__(self,'_used',self._used-len(old)-256)
            self._cache[i]=data;object.__setattr__(self,'_used',self._used+cost)
        return data

    def __len__(self):return self.count
    def __getitem__(self,i):
        i=_nat(i,0,self.count-1);b,j=divmod(i,self.rows_per_block);data=self._block(b);s=j*self.rowbytes
        a=int.from_bytes(data[s:s+self.width],'little')
        if self.kind=='clique':return a
        return a,int.from_bytes(data[s+self.width:s+2*self.width],'little')
    def __iter__(self):
        w=self.width;rb=self.rowbytes
        for b in range(len(self.hashes)):
            data=self._block(b)
            for s in range(0,len(data),rb):
                a=int.from_bytes(data[s:s+w],'little')
                yield a if self.kind=='clique' else (a,int.from_bytes(data[s+w:s+2*w],'little'))
    @property
    def clauses(self):
        if self.kind!='sat':raise AttributeError('not CNF')
        return self
    @property
    def cache_used_bytes(self):return self._used


class _Adj:
    def __init__(self,model,ind):self.model=model;self.ind=ind;self.mask=(1<<model.n)-1
    def __getitem__(self,v):
        r=self.model[v]
        return self.mask^r^(1<<v) if self.ind else r


class _DiskModel(_IncrementalModel):
    def __init__(self,model,kind,ind,depth,cap,records,batch,size):
        if not isinstance(model,DiskShardedModelDEV) or model.kind!=kind or type(ind) is not bool or (kind=='sat' and ind):raise ValueError('matching disk model required')
        self.model=model;self.kind=kind;self.ind=ind;self.n=model.n
        self.depth=_nat(depth,0,min(16,self.n));self.tasks=1<<self.depth
        self.cap=min(cap,model.max_workspace_bytes);self.mr=_nat(records,1,1_000_000)
        w=64+(self.n+7)//8
        _guard(self.cap,model.logical_bytes+16384+(self.n+1)*(384+8*w)+(self.mr+1)*(1024+8*w)+batch*(1024+8*w)+self.tasks*128+size*(2048+4*w+(self.tasks+7)//8))
        self.adj=None if kind=='sat' else _Adj(model,ind);self.mask=(1<<self.n)-1
        self.digest=model.digest;self.key=f'disk-v1-{kind}-{int(ind)}-{self.depth}-{self.digest}'
        self.filecap=4096+96*self.mr;self.segcap=self.filecap+4096+(self.n+3)//4;self._cursor=None
    def valid_best(self,b):
        b=_nat(b,0,self.mask)
        if self.kind=='sat':
            if b:raise ValueError('SAT incumbent must be zero')
        else:
            for v in _bits(b):
                if (b^(1<<v))&~self.adj[v]:raise ValueError('invalid clique incumbent')
        return b
    def valid_sat(self,t,x):
        x=_nat(x,0,self.mask)
        if self.kind!='sat' or x&(self.tasks-1)!=t or not all((p&x) or (q&~x) for p,q in self.model):raise ValueError('invalid SAT witness')
        return x


def _scan_batch(model,states):
    # Clause-major scan: load each block once per batch rather than once per node.
    m=model.count;states=list(states);out=[[m,m,m] for _ in states];active=list(range(len(states)))
    for i,(p,q) in enumerate(model):
        if p&q:continue
        next_active=[]
        for j in active:
            a,b=states[j];r=out[j]
            if p&a or q&b:next_active.append(j);continue
            free=(p|q)&~(a|b)
            if not free:r[:]=[i,m,m];continue
            if r[2]==m:r[2]=i
            if r[1]==m and not free&(free-1):r[1]=i
            next_active.append(j)
        active=next_active
        if not active:break
    return out


class DiskShardedAsyncSearchDEV(IncrementalShardedAsyncSearchDEV):
    """CPU/MPI scheduler with shared disk-backed immutable model blocks.
    GPU is explicitly unavailable: no hidden full-model materialization.
    """
    _model_class=_DiskModel
    def _make_worker(self,m,b):
        if m.kind=='sat':return lambda states:_scan_batch(m.model,states)
        return lambda ps:[_color(p,m.adj) for p in ps]
    def _run(self,*args,**kwargs):
        def check():
            if self.backend!='cpu':raise NotImplementedError('disk model GPU backend pending')
        _collective(self.comm,check)
        return super()._run(*args,**kwargs)


def verify_disk_sharded_search_dev(model,directory,*,kind='sat',independent=False,depth=0,comm=None,max_records=10_000,max_workspace_bytes=_CAP):
    """Independent CPU/MPI proof replay over checked disk blocks."""
    def prepare():
        m=_DiskModel(model,kind,independent,depth,_nat(max_workspace_bytes,1),max_records,1,1 if comm is None else comm.Get_size())
        d=Path(directory).resolve(strict=True)
        if not d.is_dir():raise ValueError('shared proof directory required')
        return m,d
    m,d=_collective(comm,prepare);_same(comm,(m.key,str(d),m.mr,m.cap,'disk-v1'))
    return _result(m,d,_summary(m,d,comm),0,0)
