"""Exact moving polynomial transmission space, bounded matrix-free least squares.
Candidate generation is heuristic; the inherited exact PDE verifier decides acceptance.
"""
from fractions import Fraction as F
from .combinatorial_dev import _nat,_guard,_CAP
from .stage71_hybrid_extensions_dev import _rational
from .stage71_heat_residual_dev import _grid,_row,_precision,_elevate,_product,_derivative
from .stage71_heat_candidate_dev import _basis_derivatives
from .stage71_moving_heat_dev import continuum_moving_heat_residual_dev, _limited, _column
from .stage71_heat_residual_dev import _combine
from .stage71_heat_transmission_dev import HeatTransmissionDEVResult


def _elevate_time(v,n):return tuple(x[0] for x in _elevate(tuple((x,) for x in v),n,0))
def _multiply_time(a,b,n):return _elevate_time(tuple(x[0] for x in _product(tuple((x,) for x in a),tuple((x,) for x in b))),n)

def _work(C,n,m,N,it):
    # Conservative logical work proxy (not bit-complexity or measured FLOPs).
    return 400000*C+1000*N+120*C*(n+1)**2*(m+1)+ (it+4)*40*C*(n+1)*(m+1)*(n+m+2)


def solve_moving_transmission_heat_dev(diffusivities,sources,initials,positions,duration,interfaces,*,left,right,time_degree=4,space_degree=5,tolerance=F(1,10**6),rounding_bits=48,initial_tail_bound=0,bits=128,max_iterations=300,max_work=100_000_000,max_workspace_bytes=_CAP):
    """Prescribed moving interfaces, fixed Dirichlet outer endpoints.
    Exact normalized gradients vq_minus=L_minus*a_plus*z and
    vq_plus=L_plus*a_minus*z. Sufficient polynomial subspace; no latent heat.
    FP64 matrix-free LSQR proposals, exact independent moving PDE acceptance.
    """
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import LinearOperator,lsqr
    C=_nat(len(diffusivities),1,16);N=_nat(len(positions),0,100000)
    n=_nat(time_degree,1,8);m=_nat(space_degree,3,8);rb=_nat(rounding_bits,8,80);it=_nat(max_iterations,1,10000)
    bits=_nat(bits,32,256);work=_nat(max_work,1);cap=_nat(max_workspace_bytes,1)
    if _work(C,n,m,N,it)+1_500_000*C>work:raise ValueError('variable transmission work admission')
    _guard(cap,24_000_000+2_000_000*C+4096*N+16384*C*(n+1)**2*(m+1))
    if len(sources)!=C or len(initials)!=C or len(interfaces)!=C+1:raise ValueError('cell count mismatch')
    T,eps,tol=map(_rational,(duration,initial_tail_bound,tolerance))
    X=tuple(_column(_row(z)) for z in interfaces)
    if any(len(z)>9 for z in X):raise ValueError('moving geometry degree limit 8')
    if any(any(r[0]!=z[0][0] for r in z) for z in (X[0],X[-1])):raise ValueError('outer endpoints must be fixed')
    L=tuple(_combine(((1,y),(-1,x))) for x,y in zip(X,X[1:]))
    if T<=0 or min(r[0] for z in L for r in z)<=0 or eps<0 or tol<=0:raise ValueError('invalid heat parameters')
    a=tuple(map(_limited,diffusivities));f=tuple(map(_limited,sources));u=tuple(map(_row,initials));le,ri=map(_row,(left,right))
    for z in (*a,*f,*((r,) for r in u),(le,),(ri,)):_precision(z)
    if any(min(min(row) for row in z)<=0 for z in a):raise ValueError('positive diffusivity required')
    if any(len(z)>m+1 for z in u) or max(len(le),len(ri))>n+1:raise ValueError('degree too small for initial or boundary data')
    u=tuple(_elevate((z,),0,m)[0] for z in u);le,ri=_elevate_time(le,n),_elevate_time(ri,n)
    # Trim exactly redundant temporal degrees, e.g. constant endpoint in a
    # higher-degree tensor. No numerical degree detection is used.
    def trim(v):
        while len(v)>1:
            d=len(v)-1;b=[v[0]]
            for k in range(1,d):b.append((d*v[k]-k*b[-1])/(d-k))
            if b[-1]!=v[-1]:break
            v=tuple(b)
        return v
    al=tuple(trim(tuple(row[0] for row in z)) for z in a);ar=tuple(trim(tuple(row[-1] for row in z)) for z in a)
    L0=tuple(z[0][0] for z in L)
    gl=tuple(m*(z[1]-z[0])/ell for z,ell in zip(u,L0));gr=tuple(m*(z[-1]-z[-2])/ell for z,ell in zip(u,L0))
    if le[0]!=u[0][0] or ri[0]!=u[-1][-1]:raise ValueError('initial boundary mismatch')
    for i in range(1,C):
        if u[i-1][-1]!=u[i][0] or ar[i-1][0]*gr[i-1]!=al[i][0]*gl[i]:raise ValueError('incompatible initial interface')
    # Each family is a local polynomial, with first control fixed by the
    # initial trace. Store exact affine columns once; only sparse nonzeros.
    base=[[[F(0) for _ in range(m+1)] for _ in range(n+1)] for _ in range(C)]
    columns=[]
    def flat(c,t,j):return (c*(n+1)+t)*(m+1)+j
    def put(v,targets,record=None):
        for c,j,mult,factor in targets:
            trace=_multiply_time(v,factor,n) if factor is not None else _elevate_time(v,n)
            for t,x in enumerate(trace):
                val=x*mult
                if not val:continue
                if record is None:base[c][t][j]+=val
                else:record.append((flat(c,t,j),val))
    def family(d,v0,targets):
        if d<0:raise ValueError('time degree too small for exact interface factors')
        put((v0,)+(F(0),)*d,targets)
        for k in range(1,d+1):
            rec=[];v=[F(0)]*(d+1);v[k]=F(1);put(tuple(v),targets,rec);columns.append(tuple(rec))
    put(le,((0,0,1,None),(0,1,1,None)))
    put(ri,((C-1,m,1,None),(C-1,m-1,1,None)))
    family(n,gl[0]*L0[0],((0,1,F(1,m),None),))
    family(n,gr[-1]*L0[-1],((C-1,m-1,-F(1,m),None),))
    for i in range(1,C):
        family(n,u[i][0],((i-1,m,1,None),(i-1,m-1,1,None),(i,0,1,None),(i,1,1,None)))
        lm=trim(tuple(r[0] for r in _product(L[i-1],_column(al[i]))))
        lp=trim(tuple(r[0] for r in _product(L[i],_column(ar[i-1]))))
        d=n-max(len(lm),len(lp))+1
        family(d,gr[i-1]/al[i][0],((i-1,m-1,-F(1,m),lm),(i,1,F(1,m),lp)))
    for c in range(C):
        for j in range(2,m-1):family(n,u[c][j],((c,j,1,None),))
    if any(tuple(z[0])!=v for z,v in zip(base,u)):raise ArithmeticError('initial reconstruction failed')
    shape=(C,n+1,m+1);D=len(columns);M=C*n*(m-1)
    rr=[];cc=[];vv=[]
    for j,col in enumerate(columns):
        for i,val in col:rr.append(i);cc.append(j);vv.append(float(val))
    P=csr_matrix((vv,(rr,cc)),shape=(C*(n+1)*(m+1),D));B=np.asarray(base,dtype=float)
    s=(1-np.cos(np.pi*np.arange(1,n+1)/n))/2;q=(1-np.cos(np.pi*np.arange(1,m)/m))/2
    def mats(k,x):return tuple(np.array([_basis_derivatives(t,k)[i] for t in x]) for i in range(3))
    bt,dt,_=mats(n,s);bx,dx,ddx=mats(m,q)
    def ev(z):return mats(len(z)-1,s)[0]@np.asarray(z,dtype=float)@mats(len(z[0])-1,q)[0].T
    A=np.array([ev(z) for z in a]);Ax=np.array([ev(_derivative(z,1)) for z in a]);G=np.array([ev(z) for z in f]);width=np.array([ev(z) for z in L])
    velocity=np.array([ev(_combine(((1,_derivative(X[i],0)),(1,_product(_derivative(L[i],0),((F(0),F(1)),)))))) for i in range(C)])
    lam=float(T)/width**2;drift=velocity/width+lam*Ax
    def apply(v):return dt@v@bx.T-drift*(bt@v@dx.T)-lam*A*(bt@v@ddx.T)
    def adj(y):return dt.T@y@bx-bt.T@(drift*y)@dx-bt.T@(lam*A*y)@ddx
    rhs=(float(T)*G-apply(B)).ravel();calls=0
    def mv(z):
        nonlocal calls
        calls+=1;return apply((P@z).reshape(shape)).ravel()
    def rmv(y):return P.T@adj(y.reshape(C,n,m-1)).ravel()
    if not all(np.all(np.isfinite(z)) for z in (rhs,P.data,A,drift,lam)):raise ValueError('nonfinite collocation system')
    sol=lsqr(LinearOperator((M,D),matvec=mv,rmatvec=rmv,dtype=np.float64),rhs,atol=1e-13,btol=1e-13,iter_lim=it)
    if not np.all(np.isfinite(sol[0])):raise ValueError('nonfinite collocation candidate')
    S=1<<rb;exact=[x for cell in base for row in cell for x in row]
    for col,z in zip(columns,sol[0]):
        v=_rational(F(round(F(float(z))*S),S))
        for i,c in col:exact[i]+=c*v
    candidates=tuple(tuple(tuple(exact[flat(c,t,0):flat(c,t,0)+m+1]) for t in range(n+1)) for c in range(C))
    cert=continuum_moving_heat_residual_dev(candidates,a,f,u,positions,T,interfaces,left=le,right=ri,initial_tail_bound=eps,bits=bits,max_work=work,max_workspace_bytes=cap)
    return HeatTransmissionDEVResult('CERTIFIED' if cert.error_bound<=tol else 'LIMIT',candidates,cert,int(sol[1]),calls)


