"""Sparse exact rational message-passing GNN bounds, CPU DEV.
Edges are (source,destination,weight); fixed directed topology, signed weights.
Each layer uses shared self/message matrices and bias. Hidden ReLU, affine final.
Box flattened node-major, objectives sparse triples (node,channel,coefficient).
No assertion about floating-point execution, training, or uncertain topology.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from .combinatorial_dev import _CAP, _guard, _nat
from .stage72_relu_dev import _q, _checked, _sum

@dataclass(frozen=True, slots=True)
class GNNMessagePassingDEVResult:
    interval_bounds: tuple
    affine_bounds: tuple
    bounds: tuple
    objectives: tuple
    node_count: int
    output_channels: int
    expanded_nonzeros: int
    stable_affine: bool


def _add(d,j,v):
    if v:
        t=_checked(d.get(j,F(0))+_checked(v))
        if t:d[j]=t
        elif j in d:del d[j]


def _prepare(n,edges,layers,box,objectives,stable,cap,work):
    n=_nat(n,1,4096);e=_nat(len(edges),0,262144)
    if type(stable) is not bool:raise TypeError('stable_affine must be bool')
    depth=_nat(len(layers),1,32)
    if len(box)%n:raise ValueError('node-major input shape')
    d=_nat(len(box)//n,1,64);sizes=[d];slots=0;params=0
    for S,M,b in layers:
        m=_nat(len(b),1,64)
        if len(S)!=m or len(M)!=m or any(len(row)!=d for row in S) or any(len(row)!=d for row in M):
            raise ValueError('incompatible message matrices')
        slots+=(n+e)*m*d;params+=2*m*d+m;d=m;sizes.append(d)
    no=_nat(len(objectives),1,256);out=n*d;nt=0
    for obj in objectives:nt+=_nat(len(obj),0,out)
    widths=[n*d for d in sizes];nin=widths[0];peak=max(widths)
    # Logical admission before copying rational input or expanding sparse rows.
    reserve=65536+4096*(slots+params+8*sum(widths)+4*nt+8*peak+4*(n+e))
    if stable:reserve+=8192*nin*peak
    _guard(cap,reserve)
    score=(8+4*no+(2*nin if stable else 0))*slots+16*no*sum(widths)+nt
    if score>_nat(work,1):raise ValueError('GNN work admission exceeded')
    incoming=[{} for _ in range(n)]
    for src,dst,w in edges:
        src=_nat(src,0,n-1);dst=_nat(dst,0,n-1)
        if src in incoming[dst]:raise ValueError('duplicate directed edge')
        incoming[dst][src]=_q(w)
    box=tuple((_q(l),_q(u)) for l,u in box)
    if any(l>u for l,u in box):raise ValueError('invalid input box')
    obj=[]
    for terms in objectives:
        seen=set();c={}
        for i,j,v in terms:
            k=_nat(i,0,n-1)*d+_nat(j,0,d-1)
            if k in seen:raise ValueError('duplicate objective coordinate')
            seen.add(k);v=_q(v)
            if v:c[k]=v
        obj.append(tuple(sorted(c.items())))
    # Sparse rows in canonical order; self-edge contribution combines with S.
    expanded=[];nnz=0;d=sizes[0]
    for S,M,b in layers:
        S=tuple(tuple(map(_q,row)) for row in S);M=tuple(tuple(map(_q,row)) for row in M);b=tuple(map(_q,b));m=len(b)
        rows=[]
        for i in range(n):
            for k in range(m):
                row={j+i*d:v for j,v in enumerate(S[k]) if v}
                for src,w in incoming[i].items():
                    if w:
                        for j,v in enumerate(M[k]):
                            if v:_add(row,src*d+j,w*v)
                r=tuple(sorted(row.items()));nnz+=len(r);rows.append((r,b[k]))
        expanded.append((d*n,tuple(rows)));d=m
    return tuple(expanded),box,tuple(obj),d,nnz


def _linear(row,b,box):
    l=u=b
    for j,w in row:
        a,c=box[j]
        if w<0:a,c=c,a
        l=_checked(l+_checked(w*a));u=_checked(u+_checked(w*c))
    return l,u


def _forward(expanded,box,stable):
    current=box;pre=[]
    if stable:forms=tuple((((i,F(1)),),F(0)) for i in range(len(box)))
    for k,(_,rows) in enumerate(expanded):
        hidden=k+1<len(expanded);p=[];next_forms=[]
        for row,b in rows:
            l,u=_linear(row,b,current);f=None
            if stable and all(forms[j] is not None for j,w in row):
                a={};c=b
                for j,w in row:
                    v,t=forms[j];c=_checked(c+_checked(w*t))
                    for i,h in v:_add(a,i,w*h)
                f=(tuple(sorted(a.items())),c);l,u=_linear(*f,box)
            p.append((l,u))
            if stable:
                if hidden:
                    if u<=0:f=((),F(0))
                    elif l<0:f=None
                next_forms.append(f)
        pre.append(tuple(p))
        current=tuple((max(F(0),l),max(F(0),u)) for l,u in p) if hidden else tuple(p)
        if stable:forms=tuple(next_forms)
    return current,tuple(pre)


def _upper(expanded,box,pre,objective):
    c=dict(objective);k=F(0)
    for i in range(len(expanded)-1,-1,-1):
        _,rows=expanded[i];out={};hidden=i+1<len(expanded)
        for j,v in sorted(c.items()):
            if hidden:
                l,u=pre[i][j]
                if u<=0:continue
                if l<0:
                    if v>0:
                        v=_checked(v*_checked(u/_checked(u-l)));k=_checked(k-_checked(v*l))
                    elif u<-l:continue
            row,b=rows[j];k=_checked(k+_checked(v*b))
            for h,w in row:_add(out,h,v*w)
        c=out
    return _linear(sorted(c.items()),k,box)[1]


def certify_gnn_message_passing_dev(node_count,edges,layers,box,objectives,*,stable_affine=False,max_workspace_bytes=_CAP,max_work=100_000_000):
    """Bounds linear node-output objectives for exact fixed-topology GNNs.
    stable_affine=True optionally tracks exact affine stable paths, with a
    stricter dense worst-case admission. Default sparse mode uses IBP prebounds.
    No dense node-to-node weight matrix is formed. Caps are logical scores.
    """
    node_count=_nat(node_count,1,4096)
    expanded,box,obj,d,nnz=_prepare(node_count,edges,layers,box,objectives,stable_affine,max_workspace_bytes,max_work)
    baseline,pre=_forward(expanded,box,False)
    ibp=tuple(_linear(c,F(0),baseline) for c in obj)
    if stable_affine:_,pre=_forward(expanded,box,True)
    affine=tuple((-_upper(expanded,box,pre,tuple((i,-v) for i,v in c)),_upper(expanded,box,pre,c)) for c in obj)
    bounds=tuple((max(l,a),min(u,b)) for (l,u),(a,b) in zip(ibp,affine))
    if any(l>u for l,u in bounds):raise ArithmeticError('inconsistent GNN relaxation')
    return GNNMessagePassingDEVResult(ibp,affine,bounds,obj,node_count,d,nnz,stable_affine)


def verify_gnn_message_passing_dev(node_count,edges,layers,box,objectives,result,**limits):
    """Deterministic replay, not an independent proof implementation."""
    if type(result) is not GNNMessagePassingDEVResult:return False
    try:return result==certify_gnn_message_passing_dev(node_count,edges,layers,box,objectives,stable_affine=result.stable_affine,**limits)
    except (TypeError,ValueError,MemoryError,ArithmeticError,OverflowError):return False
