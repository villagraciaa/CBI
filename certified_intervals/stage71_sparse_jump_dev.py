"""Bounded sparse polynomial GKSL generator with exact rational certificates.
Development only; no hardware or continuum claim. Row-major vectorization.
"""
from collections import deque
from fractions import Fraction as F
from math import comb
from itertools import islice
from ._exact_complex import gadd, gsub, gmul, gconj, gdiv
from .complex import ComplexBall
from .combinatorial_dev import _CAP, _guard, _nat
from .stage71_network_dynamics_dev import _bounded
from .stage71_hybrid_extensions_dev import _rational
from .stage71_adaptive_physics_dev import _check
from .stage71_time_quantum_dev import PolynomialLindbladDEVResult

Z=(F(0),F(0))

def sparse_variable_jump_lindblad_enclosure_dev(density,hamiltonian_controls,jump_controls,time,*,dimension,degree,rate_controls=None,hbar=1,bits=128,tolerance=F(1,10**12),max_jumps=8,max_terms=2048,max_segments=4096,max_rational_bits=16384,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Exact sparse generator controls, input degree <=16, dimension <=8.
    Nonnegative Bernstein rates. Resource limits can reject dense or stiff models.
    Error is a trace-norm bound before final interval endpoint rounding.
    """
    n=_nat(dimension,1,8); d=_nat(degree,0,16); N=n*n
    cap=_nat(max_jumps,0,8); K=_nat(max_terms,1,100000); sm=_nat(max_segments,1,4096)
    b=_nat(bits,8,4096); rb=_nat(max_rational_bits,256,65536); lim=_nat(max_work,1)
    D=d*(3 if rate_controls is not None else 2)
    h=_rational(time); hb=_rational(hbar); tol=_rational(tolerance)
    if h<0 or hb<=0 or tol<=0:raise ValueError('invalid evolution controls')
    work=0
    def tick(k=1):
        nonlocal work
        work+=k
        if work>lim:raise ValueError('sparse GKSL work admission')
    def ck(x):return _check(x,rb)
    def chk(x):return ck(x[0]),ck(x[1])
    def scale(z,s):return ck(z[0]*s),ck(z[1]*s)
    def parse(x):return chk(tuple(_rational(a) for a in x)) if isinstance(x,tuple) and len(x)==2 else (_rational(x),F(0))
    def mat(a):return tuple(tuple(parse(x) for x in _bounded(row,n)) for row in _bounded(a,n))
    def adj(A):return tuple(tuple(gconj(A[j][i]) for j in range(n)) for i in range(n))
    # Admission before parsing; then charge sparse operator union and all live
    # subdivision control arrays conservatively. Logical bytes, not RSS.
    unit=512+8*((rb+7)//8)
    base=65536+unit*((cap+2)*(d+1)*N+N*(D+12))+128*b*N
    _guard(max_workspace_bytes,base)
    rho=mat(density); H=tuple(mat(a) for a in _bounded(hamiltonian_controls,d+1))
    if rho!=adj(rho) or sum(rho[i][i][0] for i in range(n))!=1 or any(a!=adj(a) for a in H):raise ValueError('Hermitian Hamiltonian and trace-one density required')
    A=[list(row) for row in rho]
    for k in range(n):
        p=A[k][k][0]
        if A[k][k][1] or p<0 or (not p and any(x!=Z for x in A[k][k+1:])):raise ValueError('density not PSD')
        if p:
            for i in range(k+1,n):
                for j in range(i,n):
                    tick(); A[i][j]=chk(gsub(A[i][j],scale(gmul(A[i][k],A[k][j]),1/p)));A[j][i]=gconj(A[i][j])
    J=tuple(tuple(mat(a) for a in _bounded(j,d+1)) for j in islice(iter(jump_controls),cap+1))
    if len(J)>cap:raise ValueError('jump count cap')
    rd=d if rate_controls is not None else 0
    R=tuple(tuple(_rational(x) for x in _bounded(row,len(J))) for row in _bounded(rate_controls,d+1)) if rate_controls is not None else ((F(1),)*len(J),)
    if any(x<0 for row in R for x in row):raise ValueError('nonnegative Bernstein rate controls required')
    controls=[{} for _ in range(D+1)]; keys=set()
    def charge(key):
        if key not in keys:
            _guard(max_workspace_bytes,base+unit*(len(keys)+1)*(D+1)*(6+2*sm.bit_length()))
            keys.add(key)
    def put(A,key,z,s=F(1)):
        tick()
        if not s or z==Z:return
        charge(key);v=chk(gadd(A.get(key,Z),scale(z,s)))
        if v==Z:A.pop(key,None)
        else:A[key]=v
    def add_scaled(A,B,s):
        for key,z in B.items():put(A,key,z,s)
    # Hamiltonian generator elevated to degree D.
    for a,M in enumerate(H):
        for k in range(a,a+D-d+1):
            w=F(comb(d,a)*comb(D-d,k-a),comb(D,k))/hb
            for i in range(n):
                for j in range(n):
                    x,y=M[i][j];z=(y,-x)
                    if z!=Z:
                        for v in range(n):
                            put(controls[k],(i*n+v)*N+j*n+v,z,w)
                            put(controls[k],(v*n+j)*N+v*n+i,z,-w)
    # Ordered bilinear cross dissipators. G=B^dagger A.  Coefficients are
    # Bernstein products, no polarization subtraction or repeated action.
    for r,L in enumerate(J):
        sparse=[[(i,j,z) for i,row in enumerate(M) for j,z in enumerate(row) if z!=Z] for M in L]
        for a,aa in enumerate(sparse):
            for c,bb in enumerate(sparse):
                cross={}; G={}
                for i,u,x in aa:
                    for j,v,y in bb:
                        tick();z=chk(gmul(x,gconj(y)))
                        put(cross,(i*n+j)*N+u*n+v,z)
                        if i==j:
                            gkey=(v,u);G[gkey]=chk(gadd(G.get(gkey,Z),z))
                for (i,j),z in G.items():
                    if z!=Z:
                        for v in range(n):
                            put(cross,(i*n+v)*N+j*n+v,z,F(-1,2))
                            put(cross,(v*n+j)*N+v*n+i,z,F(-1,2))
                for k in range(rd+1):
                    w=F(comb(d,a)*comb(d,c)*comb(rd,k),comb(D,a+c+k))*R[k][r]
                    if w:add_scaled(controls[a+c+k],cross,w)
    def norm(A):
        sums=[F(0)]*N
        for key,(x,y) in A.items():sums[key//N]+=abs(x)+abs(y)
        return ck(max(sums))
    c=max(map(norm,controls));s=1
    while h*c*(1+F(2,s))**D/s>4:
        if 2*s>sm:raise ValueError('sparse GKSL segment cap')
        s*=2
    local=tol/(4*N*s); q=max(64,(4*N/local).numerator.bit_length()-(4*N/local).denominator.bit_length()+4)
    if q>rb//2:raise ValueError('sparse GKSL rounding precision cap')
    grid=1<<q
    def floor(x):return F(x.numerator*grid//x.denominator,grid)
    def ceil(x):return -floor(-x)
    def vnorm(v):return ck(max(abs(x)+abs(y) for x,y in v))
    def round_vec(v,trace=1):
        z=list(v)
        for i in range(n):
            for j in range(i+1,n):
                x,y=z[i*n+j];z[i*n+j]=(floor(x),floor(y));z[j*n+i]=gconj(z[i*n+j])
            if i<n-1:z[i*n+i]=(floor(z[i*n+i][0]),F(0))
        z[-1]=(trace-sum(z[i*n+i][0] for i in range(n-1)),F(0));return tuple(z)
    def split(C,count):
        if count==1:yield C;return
        l=[C[0]];r=[C[-1]]
        for _ in range(D):
            nxt=[]
            for A,B in zip(C,C[1:]):
                out={};add_scaled(out,A,F(1,2));add_scaled(out,B,F(1,2));nxt.append(out)
            C=nxt;l.append(C[0]);r.append(C[-1])
        yield from split(l,count//2);yield from split(r[::-1],count//2)
    v=tuple(x for row in rho for x in row);errsum=F(0);terms=0;mx=F(0)
    for C in split(controls,s):
        P=[]
        for k in range(D+1):
            out={}
            for j in range(k+1):add_scaled(out,C[j],F((-1)**(k-j)*comb(D,k)*comb(k,j))*h/s)
            P.append(tuple((key//N,key%N,z) for key,z in out.items()))
        norms=[norm({i*N+j:z for i,j,z in row}) for row in P]
        suffix=[F(0)]*(D+2)
        for j in range(D,-1,-1):suffix[j]=ck(suffix[j+1]+norms[j])
        bound=suffix[0];mx=max(mx,bound);history=deque([(v,vnorm(v))],maxlen=D+1);total=v
        rounding_defect=F(0)
        for k in range(K):
            # For y_k=sum_{i<=k} v_i x^i, the integrated residual
            # of y'_k-P(x)y_k is bounded by coefficient rounding defects
            # plus omitted product terms i+j>=k. Hermitian residuals
            # propagate contractively under the exact CPTP evolution.
            trailing=ck(sum(a*suffix[j] for j,(_,a) in enumerate(reversed(history)))/(k+1))
            tail=ck(rounding_defect+ceil(trailing))
            if tail<=local:terms+=k+1;break
            out=[Z]*N
            for row,(prev,_) in zip(P,reversed(history)):
                for i,j,z in row:
                    tick()
                    if prev[j]!=Z:out[i]=chk(gadd(out[i],chk(gmul(z,prev[j]))))
            exact=tuple(scale(z,F(1,k+1)) for z in out);tick(N)
            if any(exact[i*n+j]!=gconj(exact[j*n+i]) for i in range(n) for j in range(n)) or sum(exact[i*n+i][0] for i in range(n))!=0:raise ArithmeticError('exact GKSL invariant failed')
            u=round_vec(exact,0)
            rounding_defect=ck(rounding_defect+ceil(vnorm(tuple(chk(gsub(x,y)) for x,y in zip(u,exact)))))
            history.append((u,vnorm(u)));total=tuple(chk(gadd(x,y)) for x,y in zip(total,u))
        else:raise ValueError('sparse GKSL residual tolerance not attained')
        v=round_vec(total);rounding=vnorm(tuple(chk(gsub(x,y)) for x,y in zip(v,total)))
        # ||X||_1 <= n^(3/2) max_ij |X_ij| <= N*max entry l1.
        errsum=ck(errsum+ceil(N*(tail+rounding)))
        if errsum>tol:raise ValueError('sparse GKSL global tolerance not attained')
    boxes=tuple(tuple(ComplexBall.bounds(v[i*n+j][0]-errsum,v[i*n+j][0]+errsum,v[i*n+j][1]-errsum,v[i*n+j][1]+errsum,b) for j in range(n)) for i in range(n))
    return PolynomialLindbladDEVResult(boxes,errsum,mx,D,terms,work,s)
