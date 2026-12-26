"""Explicit CUDA development candidates. No auto promotion or runtime certificate.
One GPU per call; independent CPU replay remains authoritative. Not coupled MPI.
"""
from __future__ import annotations
from functools import lru_cache
from importlib import resources
from itertools import islice
from time import monotonic
from .graph_theory_dev import GraphCSRDEV, GraphPathsDEV
from .combinatorial_dev import (CNFDEV,SATSearchDEVResult,SubsetSumDEVResult,
                                _nat,_guard,_assume,_deadline,_weights)

_CAP=256*1024**2
_U64=(1<<64)-1
_NAMES=('cbi_bfs_frontier','cbi_cnf_scan_gpu','cbi_subset_shift_gpu','cbi_intersection_count_gpu')


def _device(device):
    import numpy as np
    import cupy as cp
    n=cp.cuda.runtime.getDeviceCount()
    if device is None:
        if n!=1:raise ValueError('assign one visible GPU or specify gpu_device')
        device=0
    return np,cp,_nat(device,0,n-1)


@lru_cache(maxsize=8)
def _module(device):
    import cupy as cp
    with cp.cuda.Device(device):
        source=resources.files('certified_intervals').joinpath('gpu','graph_bitset_dev.cu').read_text()
        return cp.RawModule(code=source,options=('--std=c++14',),backend='nvrtc')


def _launch(kernel,n,args):
    if n:kernel(((n+255)//256,), (256,),args)


def _pack(np,buffer,row,words,value):
    for j in range(words):buffer[row,j]=(value>>(64*j))&_U64


class GPUGraphDEV:
    """Resident uint32 CSR, atomic first discovery BFS. Parent tie order is arbitrary.
    No dense adjacency. Single host scalar synchronization per BFS level.
    """
    certified=False
    def __init__(self,graph,*,gpu_device=None,max_workspace_bytes=_CAP):
        if not isinstance(graph,GraphCSRDEV):raise TypeError('GraphCSRDEV required')
        n=_nat(graph.n,0,2**31-1);e=_nat(graph.arc_count,0,2**32-1)
        if graph.indptr.itemsize!=4:raise ValueError('uint32 CSR required')
        self.cap=min(_nat(max_workspace_bytes,1),graph.max_workspace_bytes)
        _guard(self.cap,graph.storage_bytes+4*(n+1+e)+256*n+4096)
        self.graph=graph;np,cp,device=_device(gpu_device);self.np=np;self.cp=cp;self.device=device
        with cp.cuda.Device(device):
            self.ptr=cp.asarray(np.frombuffer(graph.indptr,dtype=np.uint32))
            self.dst=cp.asarray(np.frombuffer(graph.indices,dtype=np.uint32))
            # Complete host-to-device copies before returning from constructor.
            cp.cuda.get_current_stream().synchronize()
    def bfs(self,source,*,max_levels=10000,max_edge_visits=100_000_000):
        s=self.graph._vertex(source);n=self.graph.n;np,cp=self.np,self.cp
        lim=_nat(max_levels,1,2**31-1)
        if self.graph.arc_count>_nat(max_edge_visits,0):raise ValueError('conservative edge visit limit exceeded')
        with cp.cuda.Device(self.device):
            k=_module(self.device).get_function(_NAMES[0]);d=cp.full(n,-1,dtype=cp.int32);p=cp.full_like(d,-1)
            q=cp.empty(n,dtype=cp.uint32);nxt=cp.empty_like(q);cnt=cp.zeros(1,dtype=cp.uint32)
            d[s]=0;q[0]=s;size=1;level=0
            while size:
                if level>=lim:raise RuntimeError('BFS level limit; no complete result')
                cnt.fill(0);level+=1
                _launch(k,size,(self.ptr,self.dst,q,np.uint32(size),np.int32(level),d,p,nxt,cnt))
                size=int(cnt.item());q,nxt=nxt,q
                if size>n:raise ArithmeticError('frontier overflow')
            hd=cp.asnumpy(d);hp=cp.asnumpy(p)
        return GraphPathsDEV(s,tuple(None if int(x)==-1 else int(x) for x in hd),tuple(map(int,hp)),False)


class GPUCNFDEV:
    """Cache clause masks on device. Parallel full scans, CPU DPLL control.
    Earliest conflict/unit and unresolved clause via atomicMin. Proof checker unchanged.
    """
    certified=False
    def __init__(self,cnf,*,gpu_device=None,max_workspace_bytes=_CAP):
        if not isinstance(cnf,CNFDEV):raise TypeError('CNFDEV required')
        self.cnf=cnf;self.words=max(1,(cnf.n+63)//64);m=len(cnf.clauses);self.mask_bytes=16*m*self.words
        self.cap=min(cnf.max_workspace_bytes,_nat(max_workspace_bytes,1))
        _guard(self.cap,cnf.logical_bytes+2*self.mask_bytes+4096+64*self.words)
        np,cp,device=_device(gpu_device);self.np=np;self.cp=cp;self.device=device
        a=np.empty((2*m,self.words),dtype=np.uint64)
        for i,(p,q) in enumerate(cnf.clauses):
            _pack(np,a,2*i,self.words,p);_pack(np,a,2*i+1,self.words,q)
        with cp.cuda.Device(device):
            self.masks=cp.asarray(a);cp.cuda.get_current_stream().synchronize()
    def solve(self,*,assumptions=(),max_steps=100_000,max_clause_visits=10_000_000,max_proof_tokens=100_000,seconds=None):
        cnf=self.cnf;n=cnf.n;m=len(cnf.clauses);w=64+(n+7)//8;L=self.words
        ms=_nat(max_steps,1);mv=_nat(max_clause_visits,1);mp=_nat(max_proof_tokens,1)
        _guard(self.cap,cnf.logical_bytes+self.mask_bytes+4096+64*L+(n+1)*(160+4*w)+96*mp)
        stack=[_assume(cnf,assumptions)];proof=[];steps=visits=0;end=_deadline(seconds);np,cp=self.np,self.cp
        with cp.cuda.Device(self.device):
            k=_module(self.device).get_function(_NAMES[1]);host=np.empty((2,L),dtype=np.uint64)
            tf=cp.empty((2,L),dtype=cp.uint64);out=cp.empty(3,dtype=cp.int32)
            while stack:
                if steps>=ms or len(proof)>=mp or visits+m>mv or monotonic()>=end:return SATSearchDEVResult('LIMIT',None,(),steps,visits)
                t,f=stack.pop();steps+=1;visits+=m
                _pack(np,host,0,L,t);_pack(np,host,1,L,f);tf.set(host);out.fill(m)
                _launch(k,m,(self.masks,tf[0],tf[1],np.uint32(m),np.uint32(L),out))
                c,u,b=map(int,cp.asnumpy(out))
                if monotonic()>=end:return SATSearchDEVResult('LIMIT',None,(),steps,visits)
                if not all(0<=x<=m for x in (c,u,b)):raise ArithmeticError('invalid CUDA clause index')
                if c<m:
                    p,q=cnf.clauses[c]
                    if p&q or p&t or q&f or (p|q)&~(t|f):raise ArithmeticError('invalid conflict')
                    proof.append(n+1+c);continue
                if u<m:
                    p,q=cnf.clauses[u];a=(p|q)&~(t|f)
                    if p&q or p&t or q&f or not a or a&(a-1):raise ArithmeticError('invalid unit')
                    proof.append(-u-1);stack.append((t|a,f) if p&a else (t,f|a));continue
                if b==m:return SATSearchDEVResult('SAT_CANDIDATE',t,(),steps,visits)
                p,q=cnf.clauses[b];a=(p|q)&~(t|f)
                if p&q or p&t or q&f or not a:raise ArithmeticError('invalid branch')
                a&=-a;proof.append(a.bit_length());stack.append((t,f|a));stack.append((t|a,f))
        return SATSearchDEVResult('UNSAT_CANDIDATE',None,tuple(proof),steps,visits)


def gpu_subset_sum_dev(values,target,*,gpu_device=None,max_workspace_bytes=_CAP,max_bit_work=100_000_000_000):
    """Exact 0/1 subset sum; double-buffered shifts, first-reach predecessor indices.
    No per-weight host readback; complete DP before transferring result.
    """
    a,t=_weights(values,target,max_workspace_bytes,False);n=len(a);words=t//64+1
    _guard(max_workspace_bytes,4096+256*n+16*words+8*(t+1)+5*(128+4*((t+30)//30)))
    if n*(t+1)>_nat(max_bit_work,1):return SubsetSumDEVResult('LIMIT',(),t)
    if t==0:return SubsetSumDEVResult('FEASIBLE_CANDIDATE',(),t)
    np,cp,device=_device(gpu_device)
    with cp.cuda.Device(device):
        k=_module(device).get_function(_NAMES[2]);old=cp.zeros(words,dtype=cp.uint64);new=cp.empty_like(old)
        pred=cp.full(t+1,-1,dtype=cp.int32);old[0]=1
        for i,w in enumerate(a):
            if not 0<w<=t:continue
            _launch(k,words,(old,new,pred,np.uint32(words),np.uint32(t),np.uint32(w),np.int32(i)))
            old,new=new,old
        if not (int(old[t//64].item())>>(t%64))&1:return SubsetSumDEVResult('INFEASIBLE_CANDIDATE',(),t)
        hp=cp.asnumpy(pred)
    r=t;out=[];previous=n
    while r:
        i=int(hp[r])
        if not 0<=i<previous or not 0<a[i]<=r:raise ArithmeticError('invalid CUDA predecessor')
        r-=a[i];out.append(i);previous=i
    return SubsetSumDEVResult('FEASIBLE_CANDIDATE',tuple(reversed(out)),t)


def gpu_bitset_intersection_counts_dev(left,right,*,bits,gpu_device=None,max_workspace_bytes=_CAP,max_word_work=100_000_000):
    """Exact batched popcount of integer-mask intersections, useful clique bounds.
    CPU inputs are sized sequences; returned tuple has one count per pair.
    A bound primitive, not a GPU clique search controller.
    """
    bits=_nat(bits,0,4096);n=_nat(len(left),0,1_000_000)
    if len(right)!=n:raise ValueError('mismatched batch sizes')
    words=max(1,(bits+63)//64)
    _guard(max_workspace_bytes,4096+64*n+32*n*words)
    if n*words>_nat(max_word_work,1):raise ValueError('word work limit exceeded')
    if not n:return ()
    np,cp,device=_device(gpu_device);limit=(1<<bits)-1
    a=np.empty((n,words),dtype=np.uint64);b=np.empty_like(a)
    for rows,buf in ((left,a),(right,b)):
        count=0
        for i,x in enumerate(islice(iter(rows),n+1)):
            if i>=n:raise ValueError('length changed')
            _pack(np,buf,i,words,_nat(x,0,limit));count+=1
        if count!=n:raise ValueError('length changed')
    with cp.cuda.Device(device):
        k=_module(device).get_function(_NAMES[3]);da=cp.asarray(a);db=cp.asarray(b);c=cp.empty(n,dtype=cp.uint32)
        _launch(k,n,(da,db,np.uint32(n),np.uint32(words),c));return tuple(map(int,cp.asnumpy(c)))
