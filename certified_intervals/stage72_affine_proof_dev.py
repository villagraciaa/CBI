"""Exact rational linear-inequality proof witnesses for ReLU inference.
Checker uses forward nonnegative combinations of previously validated rows,
not the backward search or the inherited interval/affine solver.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from .combinatorial_dev import _CAP, _guard, _nat
from .stage72_relu_dev import _prepare, _checked, _q

@dataclass(frozen=True, slots=True)
class ReLUAffineProofDEVResult:
    preactivation_proofs: tuple
    objective_proofs: tuple
    bounds: tuple

@dataclass(frozen=True, slots=True)
class ReLUPartitionProofDEVResult:
    splits: tuple
    leaves: tuple
    bounds: tuple
    attained_bounds: tuple
    tolerance: F
    status: str

class _Budget:
    def __init__(self,cap,work,terms):
        self.cap=_nat(cap,1); self.work=_nat(work,1); self.max_terms=_nat(terms,1,1_000_000)
        self.terms=0; self.base=0; self.dyadic_bits=None
    def tick(self,n=1):
        self.work-=n
        if self.work<0: raise ValueError('proof work limit')
    def reserve(self,n):
        self.terms+=n
        if self.terms>self.max_terms: raise ValueError('proof term limit')
        _guard(self.cap,self.base+4096*self.terms)
    def base_for(self,layers,box,obj):
        w=sum(len(W)*len(W[0]) for W,b in layers); s=len(box)+sum(len(b) for W,b in layers)
        self.base=max(self.base,65536+4096*(8*w+48*s+4*len(obj)*len(obj[0])))
        _guard(self.cap,self.base+4096*self.terms)
        self.tick(w+s+len(obj)*len(obj[0]))

def _r(x):
    if isinstance(x,bool) or not isinstance(x,(int,F)):raise TypeError('rational proof data required')
    return _checked(F(x))

def _add(dst,j,x):
    if x:
        v=_checked(dst.get(j,F(0))+x)
        if v:dst[j]=v
        elif j in dst:del dst[j]

def _scale(row,a):return {j:_checked(a*v) for j,v in row.items() if a*v}

def _ceil_grid(x,bits):
    scale=1<<bits
    return _checked(F(-((-x.numerator*scale)//x.denominator),scale))


def _upper_line(l,u,bits):
    # Exact endpoint domination; nearest-grid slope need not be the secant.
    scale=1<<bits
    ratio=u/(u-l)*scale
    slope=F((2*ratio.numerator+ratio.denominator)//(2*ratio.denominator),scale)
    intercept=max(-slope*l,(1-slope)*u)
    return _checked(slope),_checked(intercept)


class _Rows:
    def __init__(self,box,budget):
        self.b=budget;self.rows=[];self.vars=[]
        for l,u in box:self.variable(l,u)
    def row(self,a,r):
        self.b.tick(len(a)+1);self.rows.append((a,_checked(r)));return len(self.rows)-1
    def variable(self,l,u):
        j=len(self.vars);hi=self.row({j:F(1)},u);lo=self.row({j:F(-1)},-l)
        self.vars.append((hi,lo,hi,lo));return j
    def relu(self,a,k,l,u):
        j=self.variable(max(F(0),l),max(F(0),u));hi,lo,_,_=self.vars[j]
        if u<=0:return j
        if self.b.dyadic_bits is None:
            slope=F(1) if l>=0 else _checked(u/(u-l))
            rhs=_checked(slope*k-(slope*l if l<0 else 0))
        else:
            slope,intercept=(F(1),F(0)) if l>=0 else _upper_line(l,u,self.b.dyadic_bits)
            rhs=_checked(slope*k+intercept)
        aup=_scale(a,-slope);aup[j]=F(1)
        up=self.row(aup,rhs)
        if l>=0 or u>=-l:
            alow=dict(a);alow[j]=F(-1);down=self.row(alow,-k)
        else:down=lo
        self.vars[j]=(hi,lo,up,down)
        return j
    def check(self,a,k,proof):
        # proof (claimed upper endpoint, sorted positive row multipliers).
        if type(proof) is not tuple or len(proof)!=2:raise ValueError('bad proof')
        bound,terms=proof;bound=_r(bound)
        if type(terms) is not tuple:raise ValueError('bad multiplier sequence')
        self.b.reserve(len(terms));acc={};rhs=k;last=-1
        for idx,v in terms:
            idx=_nat(idx,0,len(self.rows)-1);v=_r(v)
            if idx<=last or v<=0:raise ValueError('noncanonical or negative multiplier')
            last=idx;row,r=self.rows[idx];self.b.tick(len(row)+1)
            for j,c in row.items():_add(acc,j,_checked(v*c))
            rhs=_checked(rhs+_checked(v*r))
        if acc!=a or rhs>bound:raise ValueError('invalid linear inequality proof')
        return bound
    def propose(self,a,k,backward):
        # Producer only: eliminate variables in reverse topological order.
        pending=dict(a);terms={};rhs=k
        while pending:
            j=max(pending);v=pending[j];ids=self.vars[j]
            idx=ids[(2 if backward else 0)+(v<0)];mul=abs(v);row,r=self.rows[idx]
            self.b.tick(len(row)+1+len(pending));terms[idx]=mul
            for i,c in row.items():_add(pending,i,-_checked(mul*c))
            rhs=_checked(rhs+_checked(mul*r))
        return rhs,tuple(sorted(terms.items()))
    def best(self,a,k):
        x=self.propose(a,k,False);y=self.propose(a,k,True)
        return min((x,y),key=lambda p:(p[0],len(p[1])))

def _forms(W,b,ids):
    return tuple(({j:v for j,v in zip(ids,row) if v},k) for row,k in zip(W,b))

def _objective(forms,c,budget):
    a={};k=F(0)
    for v,(row,r) in zip(c,forms):
        if not v:continue
        budget.tick(len(row)+1);k=_checked(k+_checked(v*r))
        for j,w in row.items():_add(a,j,_checked(v*w))
    return a,k

def _pair(system,a,k,p=None,*,hidden=False):
    neg=_scale(a,F(-1))
    if p is None:
        p=(system.best(neg,-k),system.best(a,k))
        if hidden and system.b.dyadic_bits is not None:
            p=tuple((_ceil_grid(bound,system.b.dyadic_bits),terms) for bound,terms in p)
    if type(p) is not tuple or len(p)!=2:raise ValueError('bad proof pair')
    l=-system.check(neg,-k,p[0]);u=system.check(a,k,p[1])
    if l>u:raise ValueError('empty certified interval')
    if hidden and system.b.dyadic_bits is not None:
        scale=1<<system.b.dyadic_bits
        if scale%l.denominator or scale%u.denominator:raise ValueError('hidden endpoints off dyadic grid')
    return (l,u),p

def _run(layers,box,obj,budget,proof=None):
    budget.base_for(layers,box,obj)
    if proof is not None:
        if type(proof) is not ReLUAffineProofDEVResult:raise TypeError('bad certificate')
        if type(proof.preactivation_proofs) is not tuple or len(proof.preactivation_proofs)!=len(layers)-1:raise ValueError('bad layers')
        if type(proof.objective_proofs) is not tuple or len(proof.objective_proofs)!=len(obj):raise ValueError('bad objectives')
    sys=_Rows(box,budget);ids=tuple(range(len(box)));pre=[]
    for t,(W,b) in enumerate(layers[:-1]):
        forms=_forms(W,b,ids);new=[];pp=[]
        supplied=None if proof is None else proof.preactivation_proofs[t]
        if proof is not None and (type(supplied) is not tuple or len(supplied)!=len(b)):raise ValueError('bad hidden width')
        # All preactivation proofs refer only to preceding layers. Add rows only after all are checked.
        bounds=[]
        for i,(a,k) in enumerate(forms):
            if proof is not None and type(supplied[i]) is not tuple:raise ValueError('bad hidden proof')
            iv,p=_pair(sys,a,k,None if supplied is None else supplied[i],hidden=True);bounds.append(iv);pp.append(p)
        for (a,k),(l,u) in zip(forms,bounds):new.append(sys.relu(a,k,l,u))
        ids=tuple(new);pre.append(tuple(pp))
    forms=_forms(*layers[-1],ids);out=[];bounds=[]
    for i,c in enumerate(obj):
        if proof is not None and type(proof.objective_proofs[i]) is not tuple:raise ValueError('bad objective proof')
        a,k=_objective(forms,c,budget);iv,p=_pair(sys,a,k,None if proof is None else proof.objective_proofs[i]);bounds.append(iv);out.append(p)
    result=ReLUAffineProofDEVResult(tuple(pre),tuple(out),tuple(bounds))
    if proof is not None and result!=proof:raise ValueError('inconsistent claimed result')
    return result

_ERRORS=(TypeError,ValueError,MemoryError,ArithmeticError,OverflowError,IndexError,KeyError,AttributeError)

def certify_relu_affine_proof_dev(layers,box,objectives=None,*,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    """Generate explicit nonnegative rational multiplier witnesses for every bound."""
    l,b,o=_prepare(layers,box,objectives,max_workspace_bytes,max_work)
    return _run(l,b,o,_Budget(max_workspace_bytes,max_work,max_proof_terms))

def verify_relu_affine_proof_dev(layers,box,result,objectives=None,*,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    """Check linear combinations only; no bound-search algorithm is called."""
    if type(result) is not ReLUAffineProofDEVResult:return False
    try:
        l,b,o=_prepare(layers,box,objectives,max_workspace_bytes,max_work)
        _run(l,b,o,_Budget(max_workspace_bytes,max_work,max_proof_terms),result);return True
    except _ERRORS:return False

def _partition(box,splits,budget):
    if type(splits) is not tuple or len(splits)>511:raise ValueError('split cap')
    leaves={1:box}
    for p,axis in splits:
        p=_nat(p,1);axis=_nat(axis,0,len(box)-1);budget.tick(len(box)+1)
        if p not in leaves or p.bit_length()>32:raise ValueError('illegal split')
        b=leaves.pop(p);l,u=b[axis]
        if l==u:raise ValueError('degenerate split')
        m=_q(_checked((l+u)/2));leaves[2*p]=b[:axis]+((l,m),)+b[axis+1:];leaves[2*p+1]=b[:axis]+((m,u),)+b[axis+1:]
    return tuple(sorted(leaves.items()))

def _value(layers,obj,x,budget):
    for i,(W,b) in enumerate(layers):
        vals=[]
        for row,k in zip(W,b):
            budget.tick(len(row)+1)
            for w,v in zip(row,x):k=_checked(k+_checked(w*v))
            vals.append(max(F(0),k) if i+1<len(layers) else k)
        x=tuple(vals)
    return tuple(_dot(c,x,budget) for c in obj)

def _dot(c,x,budget):
    v=F(0);budget.tick(len(c))
    for a,b in zip(c,x):v=_checked(v+_checked(a*b))
    return v

def _partition_run(layers,box,obj,splits,tol,budget,proof=None):
    tol=_q(tol)
    if tol<0:raise ValueError('negative tolerance')
    if type(splits) is not tuple or len(splits)>511:raise ValueError('split cap')
    budget.base_for(layers,box,obj)
    hidden=sum(len(b) for W,b in layers[:-1])
    budget.base+=4096*(len(splits)+1)*(2*len(box)+8*len(obj)+8*hidden+16)
    _guard(budget.cap,budget.base)
    part=_partition(box,splits,budget)
    if proof is not None and (type(proof.leaves) is not tuple or len(proof.leaves)!=len(part)):raise ValueError('bad leaf list')
    leaves=[];vals=[]
    for i,(p,b) in enumerate(part):
        supplied=None
        if proof is not None:
            pp,supplied=proof.leaves[i]
            if type(pp) is not int or pp!=p or type(supplied) is not ReLUAffineProofDEVResult:raise ValueError('bad leaf')
        cert=_run(layers,b,obj,budget,supplied);leaves.append((p,cert))
        for x in (tuple(l for l,u in b),tuple(u for l,u in b),tuple(_checked((l+u)/2) for l,u in b)):
            v=_value(layers,obj,x,budget)
            if any(not l<=y<=u for y,(l,u) in zip(v,cert.bounds)):raise ValueError('witness outside leaf')
            vals.append(v)
    bounds=tuple((min(c.bounds[j][0] for p,c in leaves),max(c.bounds[j][1] for p,c in leaves)) for j in range(len(obj)))
    attained=tuple((min(v[j] for v in vals),max(v[j] for v in vals)) for j in range(len(obj)))
    status='TOLERANCE' if max(max(a-l,u-c) for (l,u),(a,c) in zip(bounds,attained))<=tol else 'LIMIT'
    result=ReLUPartitionProofDEVResult(splits,tuple(leaves),bounds,attained,tol,status)
    if proof is not None and result!=proof:raise ValueError('inconsistent partition result')
    return result

def certify_relu_partition_proof_dev(layers,box,splits,objectives=None,*,tolerance=0,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    """Certify a supplied midpoint split sequence, e.g. DEV133's splits."""
    l,b,o=_prepare(layers,box,objectives,max_workspace_bytes,max_work)
    return _partition_run(l,b,o,splits,tolerance,_Budget(max_workspace_bytes,max_work,max_proof_terms))

def verify_relu_partition_proof_dev(layers,box,result,objectives=None,*,tolerance=0,max_workspace_bytes=_CAP,max_work=100_000_000,max_proof_terms=100_000):
    if type(result) is not ReLUPartitionProofDEVResult:return False
    try:
        l,b,o=_prepare(layers,box,objectives,max_workspace_bytes,max_work)
        _partition_run(l,b,o,result.splits,tolerance,_Budget(max_workspace_bytes,max_work,max_proof_terms),result);return True
    except _ERRORS:return False
