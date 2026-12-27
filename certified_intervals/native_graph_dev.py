"""Independent Python CSR graph and bounded DPLL candidates."""
from __future__ import annotations
from functools import lru_cache
from importlib import resources
from pathlib import Path
import os,sys,subprocess,tempfile
from time import monotonic
from .graph_theory_dev import GraphCSRDEV,GraphPathsDEV,graph_dijkstra_dev,graph_bfs_dev
from .combinatorial_dev import CNFDEV,SATSearchDEVResult,_assume,_nat,_guard,_deadline,solve_sat_dev

_CAP=256*1024**2
_INF=(1<<64)-1

def build_native_graph_dev(output,*,compiler='c++'):
    """Retired compatibility entry point; CPU execution needs no library."""
    raise NotImplementedError("CBI C++ builder retired; construct the Python backend without a library")

class NativeGraphDEV:
    """Independent Python CSR traversal, retaining the legacy constructor."""
    certified=False
    def __init__(self,library=None,*,max_workspace_bytes=_CAP):
        self.cap=_nat(max_workspace_bytes,1)
    def paths(self,g,source,*,weighted=False,overflow='raise'):
        if not isinstance(g,GraphCSRDEV) or not isinstance(weighted,bool) or overflow not in ('raise','exact'):raise ValueError('invalid graph/options')
        s=g._vertex(source)
        _guard(min(self.cap,g.max_workspace_bytes),g.storage_bytes+256*g.n+4096)
        result=graph_dijkstra_dev(g,s) if weighted else graph_bfs_dev(g,s)
        if weighted and overflow=='raise':
            for u,v,w in g.arcs():
                d=result.distances[u]
                if d is not None and d+w>=_INF:raise OverflowError('uint64 path overflow or reserved sentinel; select exact fallback')
        return result

class NativeCNFDEV:
    certified=False
    def __init__(self,cnf,library=None,*,max_workspace_bytes=_CAP):
        if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
        self.cnf=cnf;self.cap=min(cnf.max_workspace_bytes,_nat(max_workspace_bytes,1))
        _guard(self.cap,cnf.logical_bytes+4096)
    def solve(self,*,assumptions=(),max_steps=100_000,max_clause_visits=10_000_000,max_proof_tokens=100_000,seconds=None):
        return solve_sat_dev(self.cnf,assumptions=assumptions,max_steps=max_steps,max_clause_visits=max_clause_visits,max_proof_tokens=max_proof_tokens,seconds=seconds,max_workspace_bytes=self.cap)
