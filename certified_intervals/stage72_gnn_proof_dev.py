"""Sparse rational GNN dual witnesses and adaptive midpoint partitions.
Uses DEV134's constraint checker, never a dense expanded graph matrix.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from .combinatorial_dev import _CAP, _guard, _nat
from .stage72_relu_dev import _checked, _q
from .stage72_gnn_dev import _prepare
from .stage72_affine_proof_dev import _Rows, _Budget, _pair, _add, _partition, _ERRORS

@dataclass(frozen=True, slots=True)
class GNNAffineProofDEVResult:
    preactivation_proofs: tuple
    objective_proofs: tuple
    bounds: tuple

@dataclass(frozen=True, slots=True)
class GNNPartitionProofDEVResult:
    splits: tuple
    leaves: tuple
    bounds: tuple
    attained_bounds: tuple
    tolerance: F
    status: str


def _model(n,edges,layers,box,obj,cap,work,terms):
    expanded,b,o,d,nnz=_prepare(n,edges,layers,box,obj,False,cap,work)
    budget=_Budget(cap,work,terms)
    widths=len(b)+sum(len(rows) for _,rows in expanded)
    nt=sum(map(len,o))
    # Logical reserve includes graph expansion, constraint rows and working vectors.
    # Charge sparse slots before expansion in inherited _prepare; retain a
    # conservative reserve for original input, expansion and proof rows here.
    slots=sum((n+len(edges))*len(S)*len(S[0]) for S,M,bias in layers)
    budget.base=65536+4096*(12*slots+64*widths+8*nt+8*(n+len(edges)))
    _guard(cap,budget.base);budget.tick(8*slots+widths+nt)
    return expanded,b,o,budget


def _forms(rows,offset,budget):
    out=[]
    for row,k in rows:
        budget.tick(len(row)+1);out.append(({offset+j:w for j,w in row},k))
    return out


def _leaf(expanded,box,obj,budget,proof=None):
    if proof is not None:
        if type(proof) is not GNNAffineProofDEVResult:raise ValueError('invalid GNN proof')
        if type(proof.preactivation_proofs) is not tuple or len(proof.preactivation_proofs)!=len(expanded)-1:raise ValueError('invalid hidden proofs')
        if type(proof.objective_proofs) is not tuple or len(proof.objective_proofs)!=len(obj):raise ValueError('invalid objective proofs')
    sys=_Rows(box,budget);offset=0;pre=[]
    for t,(_,rows) in enumerate(expanded[:-1]):
        forms=_forms(rows,offset,budget);pairs=[];ivs=[]
        supplied=None if proof is None else proof.preactivation_proofs[t]
        if proof is not None and (type(supplied) is not tuple or len(supplied)!=len(rows)):raise ValueError('invalid hidden width')
        for i,(a,k) in enumerate(forms):
            if proof is not None and type(supplied[i]) is not tuple:raise ValueError('invalid hidden proof pair')
            iv,p=_pair(sys,a,k,None if proof is None else supplied[i],hidden=True);ivs.append(iv);pairs.append(p)
        offset=len(sys.vars)
        for (a,k),(l,u) in zip(forms,ivs):sys.relu(a,k,l,u)
        pre.append(tuple(pairs))
    rows=expanded[-1][1];out=[];bounds=[]
    for i,c in enumerate(obj):
        a={};k=F(0)
        for j,v in c:
            row,r=rows[j];budget.tick(len(row)+1);k=_checked(k+_checked(v*r))
            for h,w in row:_add(a,offset+h,_checked(v*w))
        if proof is not None and type(proof.objective_proofs[i]) is not tuple:raise ValueError('invalid objective proof pair')
        iv,p=_pair(sys,a,k,None if proof is None else proof.objective_proofs[i]);bounds.append(iv);out.append(p)
    result=GNNAffineProofDEVResult(tuple(pre),tuple(out),tuple(bounds))
    if proof is not None and result!=proof:raise ValueError('inconsistent claimed GNN bounds')
    return result


def certify_gnn_affine_proof_dev(node_count,edges,layers,box,objectives,*,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    """Generate sparse nonnegative rational dual witnesses."""
    return _leaf(*_model(node_count,edges,layers,box,objectives,max_workspace_bytes,max_work,max_proof_terms))


def verify_gnn_affine_proof_dev(node_count,edges,layers,box,objectives,result,*,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    if type(result) is not GNNAffineProofDEVResult:return False
    try:
        _leaf(*_model(node_count,edges,layers,box,objectives,max_workspace_bytes,max_work,max_proof_terms),result);return True
    except _ERRORS:return False


def _value(expanded,obj,x,budget):
    for i,(_,rows) in enumerate(expanded):
        vals=[]
        for row,k in rows:
            budget.tick(len(row)+1)
            for j,w in row:k=_checked(k+_checked(w*x[j]))
            vals.append(max(F(0),k) if i+1<len(expanded) else k)
        x=tuple(vals)
    out=[]
    for c in obj:
        k=F(0);budget.tick(len(c)+1)
        for j,w in c:k=_checked(k+_checked(w*x[j]))
        out.append(k)
    return tuple(out)


def _samples(expanded,b,obj,budget,cert):
    vals=tuple(_value(expanded,obj,x,budget) for x in (tuple(l for l,u in b),tuple(u for l,u in b),tuple(_checked((l+u)/2) for l,u in b)))
    if any(not l<=v<=u for x in vals for v,(l,u) in zip(x,cert.bounds)):raise ValueError('sample outside proof')
    return vals


def _summary(leaves,samples,obj,tol,budget):
    budget.tick(len(leaves)*len(obj)*8)
    bounds=tuple((min(c.bounds[j][0] for c in leaves.values()),max(c.bounds[j][1] for c in leaves.values())) for j in range(len(obj)))
    attained=tuple((min(v[j] for vs in samples.values() for v in vs),max(v[j] for vs in samples.values() for v in vs)) for j in range(len(obj)))
    status='TOLERANCE' if max(max(a-l,u-c) for (l,u),(a,c) in zip(bounds,attained))<=tol else 'LIMIT'
    return bounds,attained,status


def _reserve_partition(expanded,box,obj,budget,count):
    hidden=sum(len(rows) for _,rows in expanded[:-1]);budget.base+=4096*count*(2*len(box)+8*len(obj)+8*hidden+16);_guard(budget.cap,budget.base)


def certify_gnn_partition_proof_dev(node_count,edges,layers,box,objectives,*,max_leaves=32,tolerance=0,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    """Adaptive split search; LIMIT retains a valid full-domain proof.
    Resource errors raise rather than returning a partially verified partition.
    """
    cap=_nat(max_leaves,1,512);tol=_q(tolerance)
    if tol<0:raise ValueError('negative tolerance')
    e,b,o,budget=_model(node_count,edges,layers,box,objectives,max_workspace_bytes,max_work,max_proof_terms)
    _reserve_partition(e,b,o,budget,cap)
    boxes={1:b};leaves={1:_leaf(e,b,o,budget)};samples={1:_samples(e,b,o,budget,leaves[1])};splits=[]
    widths=tuple(u-l for l,u in b)
    while True:
        bounds,attained,status=_summary(leaves,samples,o,tol,budget)
        if status=='TOLERANCE' or len(leaves)>=cap:break
        candidates=[]
        for p,bb in boxes.items():
            budget.tick(len(bb)+len(o))
            if p.bit_length()>32:continue
            axes=[( (u-l)/widths[j],-j) for j,(l,u) in enumerate(bb) if u>l]
            if not axes:continue
            gap=max(max(a-l,u-c) for (l,u),(a,c) in zip(leaves[p].bounds,attained))
            if gap>tol:candidates.append((gap,-p,max(axes)[1]))
        if not candidates:break
        _,pp,aa=max(candidates);p=-pp;axis=-aa;bb=boxes.pop(p);l,u=bb[axis];m=_q(_checked((l+u)/2));splits.append((p,axis))
        del leaves[p];del samples[p]
        for child,iv in ((2*p,(l,m)),(2*p+1,(m,u))):
            cb=bb[:axis]+(iv,)+bb[axis+1:];boxes[child]=cb;leaves[child]=_leaf(e,cb,o,budget);samples[child]=_samples(e,cb,o,budget,leaves[child])
    return GNNPartitionProofDEVResult(tuple(splits),tuple(sorted(leaves.items())),bounds,attained,tol,status)


def verify_gnn_partition_proof_dev(node_count,edges,layers,box,objectives,result,*,tolerance=0,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    """Replay only supplied coverage and linear dual witnesses, not search."""
    if type(result) is not GNNPartitionProofDEVResult:return False
    try:
        tol=_q(tolerance)
        if tol<0:return False
        e,b,o,budget=_model(node_count,edges,layers,box,objectives,max_workspace_bytes,max_work,max_proof_terms)
        if type(result.splits) is not tuple or len(result.splits)>511:return False
        _reserve_partition(e,b,o,budget,len(result.splits)+1)
        part=_partition(b,result.splits,budget)
        if type(result.leaves) is not tuple or len(result.leaves)!=len(part):return False
        leaves={};samples={}
        for (p,bb),(pid,cert) in zip(part,result.leaves):
            if type(pid) is not int or p!=pid or type(cert) is not GNNAffineProofDEVResult:return False
            leaves[p]=_leaf(e,bb,o,budget,cert);samples[p]=_samples(e,bb,o,budget,cert)
        bounds,attained,status=_summary(leaves,samples,o,tol,budget)
        return result==GNNPartitionProofDEVResult(result.splits,tuple(sorted(leaves.items())),bounds,attained,tol,status)
    except _ERRORS:return False
