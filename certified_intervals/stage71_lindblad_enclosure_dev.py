"""Finite autonomous GKSL evolution with exact Gaussian-rational Taylor bounds.
No Liouville supermatrix, no approximate PSD clipping, no continuum claim.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import islice
from ._exact_complex import gadd,gsub,gmul,gconj,gabs2
from .complex import ComplexBall
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_network_dynamics_dev import _bounded
from .stage71_adaptive_physics_dev import _check

_Z=(F(0),F(0))

@dataclass(frozen=True,slots=True)
class LindbladTaylorDEVResult:
    density:tuple
    truncation_bound:F
    generator_bound:F
    terms:int
    work:int


def lindblad_taylor_enclosure_dev(density,hamiltonian,jumps,time,*,dimension,hbar=1,bits=128,tolerance=F(1,10**12),max_jumps=32,max_terms=2048,max_rational_bits=16384,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Point exact rational / Gaussian-rational input (real,imag) pairs. Validate
    Hermitian trace-one PSD input by exact Schur elimination. Physical GKSL law
    ensures exact evolved state is PSD and trace one. Each rectangular output
    encloses a component of that state, not every matrix in the rectangle PSD.
    Tolerance bounds row-norm truncation before outward dyadic rounding.
    Units: H energy, hbar energy*time, jumps time^(-1/2), time >=0.
    """
    n=_nat(dimension,1,32);b=_nat(bits,8,4096);jcap=_nat(max_jumps,0,128);K=_nat(max_terms,1,100000);rb=_nat(max_rational_bits,256,65536);limit=_nat(max_work,1)
    _guard(max_workspace_bytes,65536+n*n*(3*jcap+16)*(256+8*((rb+7)//8))+128*b*n*n)
    h=_rational(time);hb=_rational(hbar);tol=_rational(tolerance)
    if h<0 or hb<=0 or tol<=0:raise ValueError('invalid evolution controls')
    work=0
    def tick(k):
        nonlocal work
        work+=k
        if work>limit:raise ValueError('GKSL work admission')
    def ck(x):return _check(x,rb)
    def checked(z):return ck(z[0]),ck(z[1])
    def parse(x):return tuple(_rational(a) for a in x) if isinstance(x,tuple) and len(x)==2 else (_rational(x),F(0))
    def matrix(a):return tuple(tuple(parse(x) for x in _bounded(row,n)) for row in _bounded(a,n))
    def adj(a):return tuple(tuple(gconj(a[j][i]) for j in range(n)) for i in range(n))
    def norm(a):return ck(max(sum(abs(x)+abs(y) for x,y in row) for row in a))
    def mm(a,b):
        tick(n**3);bt=tuple(zip(*b));out=[]
        for row in a:
            z=[]
            for col in bt:
                v=_Z
                for x,y in zip(row,col):
                    if x!=_Z and y!=_Z:v=checked(gadd(v,checked(gmul(x,y))))
                z.append(v)
            out.append(tuple(z))
        return tuple(out)
    def add(a,b,scale=F(1)):
        tick(n*n);return tuple(tuple(checked(gadd(x,(ck(scale*y[0]),ck(scale*y[1])))) for x,y in zip(u,v)) for u,v in zip(a,b))
    def mul(a,s):
        tick(n*n);return tuple(tuple((ck(s*x),ck(s*y)) for x,y in row) for row in a)
    H=matrix(hamiltonian);rho=matrix(density)
    if H!=adj(H) or rho!=adj(rho) or sum(rho[i][i][0] for i in range(n))!=1:raise ValueError('Hermitian H and trace-one Hermitian density required')
    # PSD Schur complement. Zero pivot requires zero entire residual row.
    A=[list(row) for row in rho]
    for k in range(n):
        pivot=A[k][k][0]
        if A[k][k][1] or pivot<0:raise ValueError('density not PSD')
        if not pivot:
            if any(x!=_Z for x in A[k][k+1:]):raise ValueError('density not PSD')
            continue
        for i in range(k+1,n):
            for j in range(i,n):
                tick(1);v=checked(gmul(A[i][k],A[k][j]));A[i][j]=checked(gsub(A[i][j],(ck(v[0]/pivot),ck(v[1]/pivot))));A[j][i]=gconj(A[i][j])
    J=[];bound=ck(2*norm(H)/hb)
    for k,L in enumerate(islice(iter(jumps),jcap+1)):
        if k==jcap:raise ValueError('jump count cap')
        L=matrix(L);D=adj(L);G=mm(D,L);J.append((L,D,G));bound=ck(bound+norm(L)*norm(D)+norm(G))
    a=ck(h*bound)
    def action(x):
        z=add(mm(H,x),mm(x,H),F(-1));z=tuple(tuple((ck(y/hb),ck(-u/hb)) for u,y in row) for row in z)
        for L,D,G in J:
            z=add(z,mm(mm(L,x),D));z=add(z,mm(G,x),F(-1,2));z=add(z,mm(x,G),F(-1,2))
        return z
    term=rho;total=rho
    for k in range(K):
        # Bound first omitted term from current exact norm; subsequent ratios <=a/(k+2).
        ratio=ck(a/(k+2));first=ck(norm(term)*a/(k+1))
        if not first or ratio<1:
            err=F(0) if not first else ck(first/(1-ratio))
            if err<=tol:
                boxes=tuple(tuple(ComplexBall.bounds(x-err,x+err,y-err,y+err,b) for x,y in row) for row in total)
                return LindbladTaylorDEVResult(boxes,err,bound,k+1,work)
        term=mul(action(term),ck(h/(k+1)))
        if term!=adj(term) or sum(term[i][i][0] for i in range(n))!=0:raise ArithmeticError('exact GKSL invariant failed')
        total=add(total,term)
    raise ValueError('GKSL Taylor tolerance not attained')
