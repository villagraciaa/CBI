"""Independent Python exact combinatorial candidates."""
from __future__ import annotations
from functools import lru_cache
from importlib import resources
from pathlib import Path
import os,sys,subprocess,tempfile
from time import monotonic
from .graph_theory_dev import GraphCSRDEV,graph_components_dev
from .combinatorial_dev import (_adj,_bits,_nat,_guard,_deadline,_weights,
    CliqueSearchDEVResult,SubsetSumDEVResult,MaxFlowDEVResult,solve_max_clique_dev,max_flow_dev)

_CAP=256*1024**2
_MASK=(1<<64)-1

def build_native_combinatorial_dev(output,*,compiler='c++'):
    """Retired compatibility entry point; CPU execution needs no library."""
    raise NotImplementedError("CBI C++ builder retired; construct the Python backend without a library")

class NativeCombinatorialDEV:
    """Independent Python exact integer algorithms; legacy library ignored."""
    certified=False
    def __init__(self,library=None,*,max_workspace_bytes=_CAP):
        self.cap=_nat(max_workspace_bytes,1)
    def components(self,g):
        if not isinstance(g,GraphCSRDEV):raise TypeError('GraphCSRDEV required')
        _guard(min(self.cap,g.max_workspace_bytes),g.storage_bytes+256*g.n+4096)
        return graph_components_dev(g)
    def clique(self,g,*,independent=False,max_nodes=100_000,max_proof_tokens=100_000,seconds=None):
        return solve_max_clique_dev(g,independent=independent,max_nodes=max_nodes,max_proof_tokens=max_proof_tokens,seconds=seconds,max_workspace_bytes=self.cap)
    def subset_sum(self,values,target,*,max_bit_work=100_000_000_000):
        from array import array
        n=_nat(len(values),0,100_000);t=_nat(target,0,10_000_000)
        _guard(self.cap,4096+256*n+4*(t+1)+5*(128+((t+30)//30)*4))
        a,t=_weights(values,t,self.cap,False)
        if len(a)!=n:raise ValueError('length changed')
        if n*(t+1)>_nat(max_bit_work,1):return SubsetSumDEVResult('LIMIT',(),t)
        if t==0:return SubsetSumDEVResult('FEASIBLE_CANDIDATE',(),t)
        mask=(1<<(t+1))-1;reach=1;pred=array('I',[0])*(t+1)
        for i,x in enumerate(a):
            if not 0<x<=t:continue
            new=((reach<<x)&mask)&~reach
            reach|=new
            for r in _bits(new):pred[r]=i
            if (reach>>t)&1:break
        if not (reach>>t)&1:return SubsetSumDEVResult('INFEASIBLE_CANDIDATE',(),t)
        out=[];r=t;last=n
        while r:
            i=pred[r]
            if not 0<=i<last or not 0<a[i]<=r:raise ArithmeticError('invalid predecessor')
            out.append(i);last=i;r-=a[i]
        return SubsetSumDEVResult('FEASIBLE_CANDIDATE',tuple(reversed(out)),t)
    def max_flow(self,g,source,sink,*,max_work=10_000_000):
        return max_flow_dev(g,source,sink,max_work=max_work,max_workspace_bytes=self.cap)
