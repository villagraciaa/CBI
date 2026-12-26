"""Stage 71R-A native CPU graph and DPLL candidate kernels. Explicit DEV only.
No implicit compilation, no automatic proof promotion; native paths have exact reference verifiers.
"""
from __future__ import annotations
import ctypes as ct
from functools import lru_cache
from importlib import resources
from pathlib import Path
import os,sys,subprocess,tempfile
from time import monotonic
from .graph_theory_dev import GraphCSRDEV,GraphPathsDEV,graph_dijkstra_dev
from .combinatorial_dev import CNFDEV,SATSearchDEVResult,_assume,_nat,_guard,_deadline

_CAP=256*1024**2
_INF=(1<<64)-1

def build_native_graph_dev(output,*,compiler='c++'):
    """Explicit C++17 POSIX build, atomic output replacement; no binary shipped."""
    if os.name!='posix':raise RuntimeError('POSIX build required')
    dest=Path(output).expanduser().resolve();dest.parent.mkdir(parents=True,exist_ok=True)
    src=resources.files('certified_intervals').joinpath('native','graph_combinatorial_dev.cpp')
    with resources.as_file(src) as p,tempfile.TemporaryDirectory(dir=dest.parent) as td:
        out=Path(td)/dest.name
        subprocess.run([compiler,'-std=c++17','-O3','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared',str(p),'-o',str(out)],check=True)
        os.replace(out,dest)
    return dest

@lru_cache(maxsize=8)
def _load(path):
    lib=ct.CDLL(path);lib.cbi_graph_dev_abi.argtypes=[];lib.cbi_graph_dev_abi.restype=ct.c_int
    if lib.cbi_graph_dev_abi()!=1:raise RuntimeError('native graph ABI mismatch')
    u,p=ct.c_uint64,ct.c_void_p
    for w in (32,64):
        for name,args in [('bfs',[u,p,p,u,p,p,p]),('dijkstra',[u,p,p,p,u,p,p,p,p])]:
            fn=getattr(lib,'cbi_'+name+str(w));fn.argtypes=args;fn.restype=ct.c_int
    lib.cbi_cnf_scan.argtypes=[u,u,p,p,p,u,p];lib.cbi_cnf_scan.restype=ct.c_int
    return lib

def _ptr(a):return ct.c_void_p(a.ctypes.data)

class NativeGraphDEV:
    """Zero-copy immutable CSR input; O(V) packed scratch and reference-compatible output.
    The library path must identify a trusted, explicitly built ABI-1 shared library.
    """
    certified=False
    def __init__(self,library,*,max_workspace_bytes=_CAP):
        import numpy as np
        self.np=np;self.lib=_load(str(Path(library).expanduser().resolve()));self.cap=_nat(max_workspace_bytes,1)
    def paths(self,g,source,*,weighted=False,overflow='raise'):
        if not isinstance(g,GraphCSRDEV) or not isinstance(weighted,bool) or overflow not in ('raise','exact'):raise ValueError('invalid graph/options')
        s=g._vertex(source);n=g.n;np=self.np
        _guard(min(self.cap,g.max_workspace_bytes),g.storage_bytes+256*n+4096)
        # No CSR widening/copy. Index dtype matches the source memoryview width.
        dtype=np.uint32 if g.indptr.itemsize==4 else np.uint64
        ptr=np.frombuffer(g.indptr,dtype=dtype);dst=np.frombuffer(g.indices,dtype=dtype)
        d=np.empty(n,dtype=np.uint64);p=np.empty(n,dtype=np.int64);heap=np.empty(n,dtype=np.uint64)
        width=8*g.indptr.itemsize
        if weighted:
            wt=np.frombuffer(g.weights,dtype=np.int64)
            # min reduction avoids an edge-sized boolean temporary, including disconnected negative edges.
            if wt.size and int(wt.min())<0:raise ValueError('Dijkstra requires nonnegative weights')
            pos=np.empty(n,dtype=np.int64)
            rc=getattr(self.lib,'cbi_dijkstra'+str(width))(n,_ptr(ptr),_ptr(dst),_ptr(wt),s,_ptr(d),_ptr(p),_ptr(heap),_ptr(pos))
        else:rc=getattr(self.lib,'cbi_bfs'+str(width))(n,_ptr(ptr),_ptr(dst),s,_ptr(d),_ptr(p),_ptr(heap))
        if rc==1:
            if overflow=='exact' and weighted:
                del d,p,heap,pos,ptr,dst,wt
                return graph_dijkstra_dev(g,s)
            raise OverflowError('uint64 path overflow or reserved sentinel; select exact fallback')
        if rc:raise ArithmeticError('native graph kernel rejected input/state: '+str(rc))
        return GraphPathsDEV(s,tuple(None if int(x)==_INF else int(x) for x in d),tuple(map(int,p)),weighted)

class NativeCNFDEV:
    """Cached uint64 clause masks and native scan kernel used by bounded DPLL.
    Original immutable CNF is retained for independent Python proof replay.
    Time limits are cooperative between scans; each scan has a strict visit cap.
    """
    certified=False
    def __init__(self,cnf,library,*,max_workspace_bytes=_CAP):
        import numpy as np
        if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
        self.cnf=cnf;self.cap=min(cnf.max_workspace_bytes,_nat(max_workspace_bytes,1));self.np=np
        self.words=max(1,(cnf.n+63)//64);m=len(cnf.clauses)
        self.mask_bytes=16*m*self.words
        _guard(self.cap,cnf.logical_bytes+2*self.mask_bytes+4096+32*self.words)
        self.lib=_load(str(Path(library).expanduser().resolve()))
        masks=np.empty((m,2,self.words),dtype=np.uint64)
        for i,(p,q) in enumerate(cnf.clauses):
            for j,x in enumerate((p,q)):
                for k in range(self.words):masks[i,j,k]=(x>>(64*k))&_INF
        self._masks=np.frombuffer(masks.tobytes(),dtype=np.uint64)
        del masks
    def solve(self,*,assumptions=(),max_steps=100_000,max_clause_visits=10_000_000,max_proof_tokens=100_000,seconds=None):
        cnf=self.cnf;n=cnf.n;w=64+(n+7)//8
        ms=_nat(max_steps,1);mv=_nat(max_clause_visits,1,2**63-1);mp=_nat(max_proof_tokens,1)
        _guard(self.cap,cnf.logical_bytes+self.mask_bytes+4096+32*self.words+(n+1)*(160+4*w)+96*mp)
        stack=[_assume(cnf,assumptions)];proof=[];steps=visits=0;end=_deadline(seconds)
        np=self.np;tbuf=np.empty(self.words,dtype=np.uint64);fbuf=np.empty_like(tbuf);result=np.empty(5,dtype=np.int64)
        while stack:
            if steps>=ms or len(proof)>=mp or monotonic()>=end:return SATSearchDEVResult('LIMIT',None,(),steps,visits)
            t,f=stack.pop();steps+=1
            for k in range(self.words):tbuf[k]=(t>>(64*k))&_INF;fbuf[k]=(f>>(64*k))&_INF
            rc=self.lib.cbi_cnf_scan(len(cnf.clauses),self.words,_ptr(self._masks),_ptr(tbuf),_ptr(fbuf),mv-visits,_ptr(result))
            visits+=int(result[4])
            if rc==1 or monotonic()>=end:return SATSearchDEVResult('LIMIT',None,(),steps,visits)
            if rc:raise ArithmeticError('native CNF scan rejected')
            conflict,unit,lit,branch=map(int,result[:4])
            if conflict>=0:proof.append(n+1+conflict);continue
            if unit>=0:
                b=1<<(abs(lit)-1);proof.append(-unit-1);stack.append((t|b,f) if lit>0 else (t,f|b));continue
            if not branch:return SATSearchDEVResult('SAT_CANDIDATE',t,(),steps,visits)
            b=1<<(branch-1);proof.append(branch);stack.append((t,f|b));stack.append((t|b,f))
        return SATSearchDEVResult('UNSAT_CANDIDATE',None,tuple(proof),steps,visits)
