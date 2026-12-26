"""Polynomial finite-dimensional GKSL action with exact rational tail bounds.
Development only. The supplied Bernstein controls define the physical model;
no general time-profile approximation or hardware certification is implied.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import comb
from collections import deque
from itertools import islice
from ._exact_complex import gadd,gsub,gmul,gconj
from .complex import ComplexBall
from .combinatorial_dev import _CAP,_guard,_nat
from .stage71_hybrid_extensions_dev import _rational
from .stage71_network_dynamics_dev import _bounded
from .stage71_adaptive_physics_dev import _check

_Z=(F(0),F(0))

@dataclass(frozen=True,slots=True)
class PolynomialLindbladDEVResult:
    density:tuple
    truncation_bound:F
    generator_bound:F
    degree:int
    terms:int
    work:int
    segments:int


def _polynomial_lindblad_action(density,hamiltonian_controls,jumps,rate_controls,time,*,dimension,degree,hbar=1,bits=128,tolerance=F(1,10**12),max_jumps=32,max_terms=2048,max_segments=4096,max_rational_bits=16384,max_work=100_000_000,max_workspace_bytes=_CAP,_constructed_physical=False):
    """H(s) and nonnegative jump rates are degree-d Bernstein polynomials,
    s=t'/time in [0,1]. Jumps fixed; time >=0; H Hermitian at all controls.
    Exact Gaussian-rational matrix action, dyadic segment centers and trace-norm
    error accumulation. Tolerance bounds global error before final grid rounding.
    generator_bound is the maximum dimensionless segment power-coefficient bound.
    """
    n=_nat(dimension,1,32);d=_nat(degree,0,48 if _constructed_physical else 16);b=_nat(bits,8,4096)
    jcap=_nat(max_jumps,0,128);K=_nat(max_terms,1,100000);smax=_nat(max_segments,1,4096);rb=_nat(max_rational_bits,256,65536);limit=_nat(max_work,1)
    _guard(max_workspace_bytes,65536+n*n*(3*jcap+(4+smax.bit_length())*(d+1)+20)*(256+8*((rb+7)//8))+128*b*n*n+1024*(d+1)*jcap)
    h=_rational(time);hb=_rational(hbar);tol=_rational(tolerance)
    if h<0 or hb<=0 or tol<=0:raise ValueError('invalid evolution controls')
    work=0
    def tick(k):
        nonlocal work
        work+=k
        if work>limit:raise ValueError('polynomial GKSL work admission')
    def ck(x):return _check(x,rb)
    def zcheck(z):return ck(z[0]),ck(z[1])
    def parse(x):return zcheck(tuple(_rational(a) for a in x)) if isinstance(x,tuple) and len(x)==2 else (_rational(x),F(0))
    def matrix(a):return tuple(tuple(parse(x) for x in _bounded(row,n)) for row in _bounded(a,n))
    def adj(a):return tuple(tuple(gconj(a[j][i]) for j in range(n)) for i in range(n))
    def norm(a):return ck(max(sum(abs(x)+abs(y) for x,y in row) for row in a))
    zero=tuple((_Z,)*n for _ in range(n))
    def mm(a,b):
        tick(n**3);bt=tuple(zip(*b));out=[]
        for row in a:
            z=[]
            for col in bt:
                v=_Z
                for x,y in zip(row,col):
                    if x!=_Z and y!=_Z:v=zcheck(gadd(v,zcheck(gmul(x,y))))
                z.append(v)
            out.append(tuple(z))
        return tuple(out)
    def add(a,b,s=F(1)):
        tick(n*n);return tuple(tuple(zcheck(gadd(x,(ck(s*y[0]),ck(s*y[1])))) for x,y in zip(u,v)) for u,v in zip(a,b))
    def scale(a,s):
        tick(n*n);return tuple(tuple((ck(s*x),ck(s*y)) for x,y in row) for row in a)
    rho=matrix(density);H=tuple(matrix(a) for a in _bounded(hamiltonian_controls,d+1))
    if any(a!=adj(a) for a in H) or rho!=adj(rho) or sum(rho[i][i][0] for i in range(n))!=1:raise ValueError('Hermitian Hamiltonian controls and trace-one Hermitian density required')
    A=[list(row) for row in rho]
    for k in range(n):
        p=A[k][k][0]
        if A[k][k][1] or p<0:raise ValueError('density not PSD')
        if not p:
            if any(x!=_Z for x in A[k][k+1:]):raise ValueError('density not PSD')
            continue
        for i in range(k+1,n):
            for j in range(i,n):
                tick(1);v=zcheck(gmul(A[i][k],A[k][j]));A[i][j]=zcheck(gsub(A[i][j],(ck(v[0]/p),ck(v[1]/p))));A[j][i]=gconj(A[i][j])
    J=[]
    for k,L in enumerate(islice(iter(jumps),jcap+1)):
        if k==jcap:raise ValueError('jump count cap')
        L=matrix(L);D=adj(L);G=mm(D,L);J.append((L,D,G,ck(norm(L)*norm(D)+norm(G))))
    rates=tuple(tuple(_rational(x) for x in _bounded(row,len(J))) for row in _bounded(rate_controls,d+1))
    if not _constructed_physical and any(x<0 for row in rates for x in row):raise ValueError('nonnegative Bernstein rate controls required')
    # Uniform subdivisions chosen by a Bernstein finite-difference bound.
    # For subinterval length delta, ||power coefficient k|| <=
    # binom(d,k)*(2*delta)^k*c, c=max control generator norm.
    c=max(ck(2*norm(a)/hb+sum(abs(r)*z[3] for r,z in zip(row,J))) for a,row in zip(H,rates))
    segments=1
    while h*c*(1+F(2,segments))**d/segments>4:
        if segments*2>smax:raise ValueError('polynomial GKSL segment cap')
        segments*=2
    step=h/segments
    # For Hermitian X, trace norm <= n*row norm; CPTP maps contract the trace norm.
    # Allocate a quarter of tolerance to each Taylor/rounding budget (plus dyadic ceilings).
    localtol=tol/(4*n*segments)
    qbits=max(64, (4*n*n*segments/localtol).numerator.bit_length()-(4*n*n*segments/localtol).denominator.bit_length()+4)
    if qbits>rb//2:raise ValueError('polynomial GKSL rounding precision cap')
    grid=1<<qbits
    def ceilgrid(x):return F(-((-x.numerator*grid)//x.denominator),grid)
    def floorgrid(x):return F((x.numerator*grid)//x.denominator,grid)
    def rounded(a):
        z=[list(row) for row in a]
        for i in range(n):
            for j in range(i+1,n):
                x,y=a[i][j];z[i][j]=(floorgrid(x),floorgrid(y));z[j][i]=gconj(z[i][j])
            if i<n-1:z[i][i]=(floorgrid(a[i][i][0]),F(0))
        z[-1][-1]=(1-sum(z[i][i][0] for i in range(n-1)),F(0))
        return tuple(tuple(row) for row in z)
    def subdivide(H,R,count):
        if count==1:
            yield H,R;return
        leftH=[H[0]];rightH=[H[-1]];leftR=[R[0]];rightR=[R[-1]]
        for _ in range(d):
            H=tuple(scale(add(x,y),F(1,2)) for x,y in zip(H,H[1:]))
            R=tuple(tuple(ck((x+y)/2) for x,y in zip(a,b)) for a,b in zip(R,R[1:]))
            leftH.append(H[0]);rightH.append(H[-1]);leftR.append(R[0]);rightR.append(R[-1])
        yield from subdivide(tuple(leftH),tuple(leftR),count//2)
        yield from subdivide(tuple(reversed(rightH)),tuple(reversed(rightR)),count//2)
    max_bound=F(0);used_terms=0;globalerr=F(0)
    for hc,rc in subdivide(H,rates,segments):
        Hcoef=[];Rcoef=[];bounds=[]
        for k in range(d+1):
            a=zero;rs=[F(0)]*len(J)
            for j in range(k+1):
                s=F((-1)**(k-j)*comb(d,k)*comb(k,j));a=add(a,hc[j],s)
                rs=[ck(x+s*y) for x,y in zip(rs,rc[j])]
            Hcoef.append(a);Rcoef.append(tuple(rs));bounds.append(ck(step*(2*norm(a)/hb+sum(abs(x)*z[3] for x,z in zip(rs,J)))))
        bound=ck(sum(bounds));max_bound=max(max_bound,bound)
        def action(j,x):
            if not bounds[j]:return zero
            a=Hcoef[j];z=zero
            if a!=zero:
                z=add(mm(a,x),mm(x,a),F(-1));z=tuple(tuple((ck(y/hb),ck(-u/hb)) for u,y in row) for row in z)
            for r,(L,D,G,_) in zip(Rcoef[j],J):
                if r:
                    z=add(z,mm(mm(L,x),D),r);z=add(z,mm(G,x),-r/2);z=add(z,mm(x,G),-r/2)
            return scale(z,step)
        history=deque([(rho,norm(rho))],maxlen=d+1);total=rho
        for k in range(K):
            ratio=ck(bound/(k+1));M=max(z[1] for z in history)
            if not bound or not M or ratio<1:
                err=F(0) if not bound or not M else ck((d+1)*M*ratio/(1-ratio))
                if err<=localtol:
                    used_terms+=k+1;break
            v=zero
            for j,(prev,_) in enumerate(reversed(history)):
                if bounds[j]:v=add(v,action(j,prev))
            v=scale(v,F(1,k+1))
            if v!=adj(v) or sum(v[i][i][0] for i in range(n))!=0:raise ArithmeticError('exact GKSL invariant failed')
            history.append((v,norm(v)));total=add(total,v)
        else:raise ValueError('polynomial GKSL Taylor tolerance not attained')
        rho=rounded(total)
        rounding=norm(add(rho,total,F(-1)))
        globalerr=ck(globalerr+ceilgrid(n*(err+rounding)))
        if globalerr>tol:raise ValueError('polynomial GKSL global error tolerance not attained')
    boxes=tuple(tuple(ComplexBall.bounds(x-globalerr,x+globalerr,y-globalerr,y+globalerr,b) for x,y in row) for row in rho)
    return PolynomialLindbladDEVResult(boxes,globalerr,max_bound,d,used_terms,work,segments)


def polynomial_lindblad_enclosure_dev(density,hamiltonian_controls,jumps,rate_controls,time,*,dimension,degree,hbar=1,bits=128,tolerance=F(1,10**12),max_jumps=32,max_terms=2048,max_segments=4096,max_rational_bits=16384,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Rigorous polynomial GKSL with fixed jumps and nonnegative rates (DEV)."""
    return _polynomial_lindblad_action(density,hamiltonian_controls,jumps,rate_controls,time,dimension=dimension,degree=degree,hbar=hbar,bits=bits,tolerance=tolerance,max_jumps=max_jumps,max_terms=max_terms,max_segments=max_segments,max_rational_bits=max_rational_bits,max_work=max_work,max_workspace_bytes=max_workspace_bytes)
