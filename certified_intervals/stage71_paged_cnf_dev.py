"""Internal lazy CNF view for owner-local immutable model blocks.
Original clauses are never collected into a Python list or set in the CDCL path.
Watch indices and learned clauses remain rank-local. Model must stay open.
"""
from dataclasses import dataclass
from itertools import chain
from collections import OrderedDict
from hashlib import sha256
from struct import pack

_CACHE_RESERVE=98304
_DIGEST_SLOTS=16
_MEMBER_SLOTS=32

class _ModelScanCache:
    """Private, invocation-scoped caches for a validated immutable model."""
    __slots__=("model","hashes","members")
    def __init__(self,model):
        self.model=model;self.hashes=OrderedDict();self.members=OrderedDict()
    @staticmethod
    def put(cache,key,value,limit):
        cache[key]=value;cache.move_to_end(key)
        if len(cache)>limit:cache.popitem(last=False)

from .combinatorial_dev import CNFDEV, _nat, _guard

@dataclass(frozen=True, slots=True)
class _PrefixRows:
    model: object
    depth: int
    task: int
    def __len__(self): return self.model.count+self.depth
    def _unit(self,j):
        b=1<<j
        return (b,0) if self.task&b else (0,b)
    def __iter__(self):
        yield from self.model
        for j in range(self.depth): yield self._unit(j)
    def __getitem__(self,i):
        i=_nat(i,0,len(self)-1)
        return self.model[i] if i<self.model.count else self._unit(i-self.model.count)

class _PagedCNF(CNFDEV):
    __slots__=('_model','_scan_cache','_frontier')
    def __init__(self,model,depth=0,task=0,*,cap,_cache=None,_frontier=None):
        if model.kind!='sat' or model._closed: raise ValueError('open rank-local CNF required')
        self.n=_nat(model.n,0,4096)
        depth=_nat(depth,0,min(12,self.n));task=_nat(task,0,(1<<depth)-1)
        _nat(model.count+depth,0,1_000_000)
        self._model=model
        self.clauses=_PrefixRows(model,depth,task)
        self.max_workspace_bytes=min(_nat(cap,1),model.max_workspace_bytes)
        self._scan_cache=None
        self._frontier=_frontier
        if _frontier is not None and _frontier.model is not model:raise ValueError("frontier model mismatch")
        if self.max_workspace_bytes>=self.logical_bytes+_CACHE_RESERVE:
            self._scan_cache=_cache if _cache is not None else _ModelScanCache(model)
            if self._scan_cache.model is not model:raise ValueError("cache model mismatch")
        _guard(self.max_workspace_bytes,self.logical_bytes)
        self._sealed=True
    @property
    def logical_bytes(self):return self._model.logical_bytes+4096+512*self.clauses.depth+(self._frontier.logical_bytes if self._frontier is not None else 0)+(_CACHE_RESERVE if self._scan_cache is not None else 0)
    def prefix(self,depth,task,cap):
        if self.clauses.depth:raise ValueError('nested paged prefix unsupported')
        return _PagedCNF(self._model,depth,task,cap=cap,_cache=self._scan_cache,_frontier=self._frontier)
    def _prefix_identity(self,d):
        model=self._model
        if model._closed:raise ValueError("closed MPI model")
        w=model.width;key=(d,len(self.clauses));cache=self._scan_cache
        h=cache.hashes.get(key) if cache is not None else None
        if h is None:
            h=sha256(b"CBI-CDCL-PREFIX-1"+pack("<IIQ",self.n,d,len(self.clauses)))
            for i in range(len(model.hashes)):h.update(model._block(i))
            if cache is not None:cache.put(cache.hashes,key,h,_DIGEST_SLOTS)
        else:cache.hashes.move_to_end(key)
        h=h.copy()
        for j in range(self.clauses.depth):
            p,q=self.clauses._unit(j);h.update(p.to_bytes(w,"little"));h.update(q.to_bytes(w,"little"))
        return h.hexdigest(),w
    def _contains_original(self,cl):
        model=self._model
        if model._closed:raise ValueError("closed MPI model")
        if any(cl==self.clauses._unit(j) for j in range(self.clauses.depth)):return True
        cache=self._scan_cache
        if cache is not None and cl in cache.members:
            cache.members.move_to_end(cl);return cache.members[cl]
        found=cl in model
        if cache is not None:cache.put(cache.members,cl,found,_MEMBER_SLOTS)
        return found

class _PagedClauseDB:
    """Indexed immutable base with mutable bounded learned suffix."""
    __slots__=('base','suffix','m','frontier')
    def __init__(self,base,proof=(),frontier=None):self.base=base;self.m=len(base);self.suffix=list(proof);self.frontier=frontier
    def rup_rows(self,state):
        if self.frontier is None:yield from self
        else:
            from .stage71_block_frontier_dev import _frontier_rows
            yield from _frontier_rows(self.base,self.frontier,state)
            yield from self.suffix
    def __len__(self):return self.m+len(self.suffix)
    def __iter__(self):return chain(self.base,self.suffix)
    def __getitem__(self,i):
        if isinstance(i,slice):
            start,stop,step=i.indices(len(self))
            if start<self.m or step!=1:raise ValueError('only learned suffix slices supported')
            return self.suffix[start-self.m:stop-self.m]
        if i<0:i+=len(self)
        if not 0<=i<len(self):raise IndexError(i)
        return self.base[i] if i<self.m else self.suffix[i-self.m]
    def append(self,cl):self.suffix.append(cl)
    def extend(self,clauses):self.suffix.extend(clauses)
    def __delitem__(self,i):
        if not isinstance(i,slice) or i.step not in (None,1) or i.stop is not None or i.start<self.m:raise ValueError('only learned suffix rollback supported')
        del self.suffix[i.start-self.m:]

def _new_clause_db(cnf,proof=()):
    if isinstance(cnf,_PagedCNF):return _PagedClauseDB(cnf.clauses,proof,cnf._frontier)
    db=list(cnf.clauses);db.extend(proof);return db

def _original_seen(cnf):
    return set() if isinstance(cnf,_PagedCNF) else set(cnf.clauses)

def _already_original(cnf,cl):
    # Exact membership; no unbounded hash index of the original clauses.
    return isinstance(cnf,_PagedCNF) and cnf._contains_original(cl)
