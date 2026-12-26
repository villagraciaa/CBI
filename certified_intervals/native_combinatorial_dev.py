"""Explicit Stage71R-A2 C++17 kernels; all results remain DEV candidates.
Trusted shared library only. Existing Python verifiers are independent.
"""
from __future__ import annotations
import ctypes as ct
from functools import lru_cache
from importlib import resources
from pathlib import Path
import os,sys,subprocess,tempfile
from time import monotonic
from .native_graph_dev import _ptr
from .graph_theory_dev import GraphCSRDEV
from .combinatorial_dev import (_adj,_bits,_nat,_guard,_deadline,_weights,
    CliqueSearchDEVResult,SubsetSumDEVResult,MaxFlowDEVResult)

_CAP=256*1024**2
_MASK=(1<<64)-1

def build_native_combinatorial_dev(output,*,compiler='c++'):
    """Explicit atomic POSIX build; no prebuilt binaries or implicit fallback."""
    if os.name!='posix':raise RuntimeError('POSIX build required')
    dest=Path(output).expanduser().resolve();dest.parent.mkdir(parents=True,exist_ok=True)
    src=resources.files('certified_intervals').joinpath('native','combinatorial_extra_dev.cpp')
    with resources.as_file(src) as p,tempfile.TemporaryDirectory(dir=dest.parent) as td:
        out=Path(td)/dest.name
        subprocess.run([compiler,'-std=c++17','-O3','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared',str(p),'-o',str(out)],check=True)
        os.replace(out,dest)
    return dest

@lru_cache(maxsize=8)
def _load(path):
    lib=ct.CDLL(path);lib.cbi_combinatorial_extra_abi.argtypes=[];lib.cbi_combinatorial_extra_abi.restype=ct.c_int
    if lib.cbi_combinatorial_extra_abi()!=1:raise RuntimeError('native combinatorial ABI mismatch')
    u,p=ct.c_uint64,ct.c_void_p
    for w in (32,64):
        for name,args in [('components',[u,p,p,p,p,p]),('flow',[u,u,p,p,p,u,u,u,p,p,p])]:
            fn=getattr(lib,'cbi_'+name+str(w));fn.argtypes=args;fn.restype=ct.c_int
    lib.cbi_clique_color.argtypes=[u,u,p,p,p,p];lib.cbi_clique_color.restype=ct.c_int
    lib.cbi_subset_first_reach.argtypes=[u,u,p,p,p];lib.cbi_subset_first_reach.restype=ct.c_int
    return lib

class NativeCombinatorialDEV:
    """Zero-copy CSR, native weak connectivity/flow, exact multiword bitsets.
    Clique DFS and proof tokens stay in Python; color bounds run in C++.
    Byte budgets are logical, excluding interpreter, caller and allocator overhead.
    """
    certified=False
    def __init__(self,library,*,max_workspace_bytes=_CAP):
        import numpy as np
        self.np=np;self.cap=_nat(max_workspace_bytes,1)
        self.lib=_load(str(Path(library).expanduser().resolve()))
    def _csr(self,g):
        np=self.np;dtype=np.uint32 if g.indptr.itemsize==4 else np.uint64
        return np.frombuffer(g.indptr,dtype=dtype),np.frombuffer(g.indices,dtype=dtype),8*g.indptr.itemsize
    def components(self,g):
        """Weak connectivity, including directed arcs treated as undirected."""
        if not isinstance(g,GraphCSRDEV):raise TypeError('GraphCSRDEV required')
        n=g.n;_guard(min(self.cap,g.max_workspace_bytes),g.storage_bytes+256*n+4096)
        ptr,dst,w=self._csr(g);np=self.np
        p=np.empty(n,dtype=np.uint64);sz=np.empty_like(p);labels=np.empty_like(p)
        rc=getattr(self.lib,'cbi_components'+str(w))(n,_ptr(ptr),_ptr(dst),_ptr(p),_ptr(sz),_ptr(labels))
        if rc:raise ArithmeticError('native connectivity failed')
        return tuple(map(int,labels))
    def clique(self,g,*,independent=False,max_nodes=100_000,max_proof_tokens=100_000,seconds=None):
        if not isinstance(g,GraphCSRDEV) or g.directed:raise ValueError('undirected GraphCSRDEV required')
        if not isinstance(independent,bool):raise TypeError('bool required')
        n=_nat(g.n,0,4096);words=max(1,(n+63)//64);limit=_nat(max_nodes,1);mp=_nat(max_proof_tokens,1)
        cap=min(self.cap,g.max_workspace_bytes);extra=8*n*words+32*words+96*mp
        adj=_adj(g,independent,cap,extra);np=self.np
        rows=np.empty((n,words),dtype=np.uint64)
        for i,x in enumerate(adj):
            for j in range(words):rows[i,j]=(x>>(64*j))&_MASK
        todo=np.empty(words,dtype=np.uint64);available=np.empty_like(todo);out=np.empty(1,dtype=np.uint64)
        def color(P):
            for j in range(words):todo[j]=(P>>(64*j))&_MASK
            if self.lib.cbi_clique_color(n,words,_ptr(rows),_ptr(todo),_ptr(available),_ptr(out)):raise ArithmeticError('native color rejected')
            return int(out[0])
        P=(1<<n)-1;end=_deadline(seconds);root=color(P);stack=[(0,P)];best=0;proof=[];nodes=0
        while stack:
            if nodes>=limit or len(proof)>=mp or monotonic()>=end:
                return CliqueSearchDEVResult('LIMIT',tuple(_bits(best)),best.bit_count(),root,(),nodes,independent)
            S,P=stack.pop();nodes+=1
            if S.bit_count()>best.bit_count():best=S
            bound=color(P)
            if monotonic()>=end:return CliqueSearchDEVResult('LIMIT',tuple(_bits(best)),best.bit_count(),root,(),nodes,independent)
            if S.bit_count()+bound<=best.bit_count():proof.append(0);continue
            b=P&-P;v=b.bit_length()-1;proof.append(v+1)
            Q=P^b;stack.append((S,Q));stack.append((S|b,Q&adj[v]))
        k=best.bit_count();return CliqueSearchDEVResult('OPTIMAL_CANDIDATE',tuple(_bits(best)),k,k,tuple(proof),nodes,independent)
    def subset_sum(self,values,target,*,max_bit_work=100_000_000_000):
        """One predecessor per newly reachable positive target, no prefix history."""
        n=_nat(len(values),0,100_000);t=_nat(target,0,10_000_000);words=t//64+1
        _guard(self.cap,4096+256*n+4*(t+1)+8*words+5*(128+((t+30)//30)*4))
        a,t=_weights(values,t,self.cap,False)
        if len(a)!=n:raise ValueError('length changed')
        if n*(t+1)>_nat(max_bit_work,1):return SubsetSumDEVResult('LIMIT',(),t)
        if t==0:return SubsetSumDEVResult('FEASIBLE_CANDIDATE',(),t)
        np=self.np;weights=np.asarray(a,dtype=np.uint64);bits=np.empty(words,dtype=np.uint64);pred=np.empty(t+1,dtype=np.uint32)
        rc=self.lib.cbi_subset_first_reach(n,t,_ptr(weights),_ptr(bits),_ptr(pred))
        if rc==1:return SubsetSumDEVResult('INFEASIBLE_CANDIDATE',(),t)
        if rc:raise ArithmeticError('native subset-sum failed')
        out=[];r=t;last=n
        while r:
            i=int(pred[r])
            if not 0<=i<last or not 0<a[i]<=r:raise ArithmeticError('invalid native predecessor')
            out.append(i);last=i;r-=a[i]
        return SubsetSumDEVResult('FEASIBLE_CANDIDATE',tuple(reversed(out)),t)
    def max_flow(self,g,source,sink,*,max_work=10_000_000):
        """Exact per-arc residuals; aggregate flow computed by Python integers.
        Work limit counts edge scans/augmentations; no wall-clock cutoff.
        """
        if not isinstance(g,GraphCSRDEV) or not g.directed:raise ValueError('directed GraphCSRDEV required')
        s=g._vertex(source);t=g._vertex(sink)
        if s==t:raise ValueError('distinct terminals required')
        n=g.n;m=g.arc_count;limit=_nat(max_work,1,_MASK)
        _guard(min(self.cap,g.max_workspace_bytes),g.storage_bytes+256*(n+1)+160*m+4096)
        ptr,dst,w=self._csr(g);np=self.np;wt=np.frombuffer(g.weights,dtype=np.int64)
        if wt.size and int(wt.min())<0:raise ValueError('negative capacity')
        flows=np.empty(m,dtype=np.uint64);side=np.empty(n,dtype=np.uint64);work=np.empty(1,dtype=np.uint64)
        rc=getattr(self.lib,'cbi_flow'+str(w))(n,m,_ptr(ptr),_ptr(dst),_ptr(wt),s,t,limit,_ptr(flows),_ptr(side),_ptr(work))
        if rc==3:raise MemoryError('native flow allocation failed')
        if rc not in (0,1):raise ArithmeticError('native flow rejected')
        f=tuple(map(int,flows));value=0
        for (u,v,_),amount in zip(g.arcs(),f):
            if u==s:value+=amount
            if v==s:value-=amount
        return MaxFlowDEVResult('OPTIMAL_CANDIDATE' if rc==0 else 'LIMIT',value,f,tuple(i for i in range(n) if side[i]) if rc==0 else (),int(work[0]))
