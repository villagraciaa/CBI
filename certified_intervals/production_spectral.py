"""Production-oriented spectral candidates and independent certified enclosures.

Candidate generation uses midpoint complex floating point only.  Certification
is recomputed with complex interval arithmetic and exact dyadic transforms.

This module provides:
* Householder reduction to Hessenberg form plus active shifted QR candidates;
* van-der-Hoeven--Mourrain style simple-spectrum certification;
* connected Gershgorin cluster certificates after an exact similarity transform.

The QR output is never trusted as a proof object.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import sqrt

from .complex import ComplexBall
from .core import Interval
from .linalg import Matrix
from .eigen_clusters import _midpoint_complex, _point_transform
from .nonnormal import _complex_matrix


def _eye(n): return [[1+0j if i==j else 0j for j in range(n)] for i in range(n)]

def _mm(A,B):
    return [[sum(A[i][k]*B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]


def _householder_hessenberg(A):
    """Floating unitary similarity Q* A Q = H, H upper Hessenberg."""
    n=len(A); H=[row[:] for row in A]; Q=_eye(n)
    for k in range(n-2):
        x=[H[i][k] for i in range(k+1,n)]
        nx=sqrt(sum(abs(v)**2 for v in x))
        if nx==0: continue
        phase=x[0]/abs(x[0]) if x[0]!=0 else 1+0j
        v=x[:]; v[0]+=phase*nx
        nv=sqrt(sum(abs(z)**2 for z in v))
        if nv==0: continue
        v=[z/nv for z in v]
        # Left: H <- (I-2vv*)H on trailing rows.
        for j in range(k,n):
            dot=sum(v[t].conjugate()*H[k+1+t][j] for t in range(len(v)))
            for t in range(len(v)): H[k+1+t][j]-=2*v[t]*dot
        # Right: H <- H(I-2vv*) on trailing columns.
        for i in range(n):
            dot=sum(H[i][k+1+t]*v[t] for t in range(len(v)))
            for t in range(len(v)): H[i][k+1+t]-=2*dot*v[t].conjugate()
        # Accumulate Q <- Q(I-2vv*)
        for i in range(n):
            dot=sum(Q[i][k+1+t]*v[t] for t in range(len(v)))
            for t in range(len(v)): Q[i][k+1+t]-=2*dot*v[t].conjugate()
        for i in range(k+2,n):
            if abs(H[i][k]) < 1e-15*(1+nx): H[i][k]=0j
    return H,Q


def _qr_householder(B):
    n=len(B); R=[row[:] for row in B]; Q=_eye(n)
    for k in range(n-1):
        x=[R[i][k] for i in range(k,n)]
        nx=sqrt(sum(abs(v)**2 for v in x))
        if nx==0: continue
        phase=x[0]/abs(x[0]) if x[0]!=0 else 1+0j
        v=x[:]; v[0]+=phase*nx
        nv=sqrt(sum(abs(z)**2 for z in v))
        if nv==0: continue
        v=[z/nv for z in v]
        for j in range(k,n):
            dot=sum(v[t].conjugate()*R[k+t][j] for t in range(len(v)))
            for t in range(len(v)): R[k+t][j]-=2*v[t]*dot
        # Q <- Q H_k
        for i in range(n):
            dot=sum(Q[i][k+t]*v[t] for t in range(len(v)))
            for t in range(len(v)): Q[i][k+t]-=2*dot*v[t].conjugate()
    return Q,R


def _wilkinson_shift(a,b,c,d):
    # Choose eigenvalue of the trailing 2x2 closer to d.
    tr=(a+d)/2; disc=((a-d)/2)**2+b*c
    root=disc**0.5
    l1=tr+root; l2=tr-root
    return l1 if abs(l1-d)<=abs(l2-d) else l2


def _backsub(T,j,lam,tiny=1e-14):
    n=len(T); y=[0j]*n; y[j]=1+0j
    for i in range(j-1,-1,-1):
        rhs=-sum(T[i][k]*y[k] for k in range(i+1,j+1))
        den=T[i][i]-lam
        if abs(den)<=tiny*(1+abs(lam)): den=complex(tiny*(1+abs(lam)),tiny*(i+1))
        y[i]=rhs/den
    return y



def _solve_float(B,b,tiny=1e-15):
    n=len(B); a=[row[:] + [b[i]] for i,row in enumerate(B)]
    for k in range(n):
        p=max(range(k,n),key=lambda i:abs(a[i][k]))
        if abs(a[p][k])<=tiny: raise ArithmeticError('singular heuristic solve')
        if p!=k: a[k],a[p]=a[p],a[k]
        piv=a[k][k]
        for i in range(k+1,n):
            f=a[i][k]/piv
            if f==0: continue
            for j in range(k+1,n+1): a[i][j]-=f*a[k][j]
            a[i][k]=0j
    x=[0j]*n
    for i in range(n-1,-1,-1):
        x[i]=(a[i][n]-sum(a[i][j]*x[j] for j in range(i+1,n)))/a[i][i]
    return x

def _refine_eigenvector_nullsolve(A,lam,guess):
    """Heuristic normalized null-vector solve, independent of certification."""
    n=len(A); M=[[A[i][j]-(lam if i==j else 0) for j in range(n)] for i in range(n)]
    pref=sorted(range(n),key=lambda i:abs(guess[i]) if guess else 0.0,reverse=True)
    best=None; bestres=float('inf')
    for r in pref:
        vars_=[j for j in range(n) if j!=r]
        for drop in range(n):
            rows=[i for i in range(n) if i!=drop]
            B=[[M[i][j] for j in vars_] for i in rows]
            rhs=[-M[i][r] for i in rows]
            try: u=_solve_float(B,rhs)
            except ArithmeticError: continue
            x=[0j]*n; x[r]=1+0j
            for j,v in zip(vars_,u): x[j]=v
            res=max(abs(sum(M[i][j]*x[j] for j in range(n))) for i in range(n))
            if res<bestres: bestres=res; best=x
    if best is None: return list(guess)
    sc=max(abs(v) for v in best)
    return [v/sc for v in best] if sc else best

@dataclass(frozen=True,slots=True)
class HessenbergQRApproximation:
    eigenvalues: tuple[complex,...]
    right_vectors: tuple[tuple[complex,...],...]
    converged: bool
    iterations: int
    residual_subdiagonal: float


def approx_eig_hessenberg_qr(A:Matrix,*,tol=1e-12,maxiter=None):
    """Householder-Hessenberg + active Wilkinson-shift QR.  NOT a certificate."""
    if not isinstance(A,Matrix) or A.nrows!=A.ncols: raise ValueError('A must be square Matrix')
    n=A.nrows; M=[[_midpoint_complex(A[i,j]) for j in range(n)] for i in range(n)]
    H,Qacc=_householder_hessenberg(M)
    if maxiter is None: maxiter=max(100,40*n)
    it=0; m=n-1; scale=max(1.0,max(abs(z) for row in H for z in row))
    while m>0 and it<maxiter:
        # Deflate converged trailing subdiagonal entries.
        if abs(H[m][m-1]) <= tol*(abs(H[m-1][m-1])+abs(H[m][m])+scale*1e-16):
            H[m][m-1]=0j; m-=1; continue
        mu=_wilkinson_shift(H[m-1][m-1],H[m-1][m],H[m][m-1],H[m][m])
        s=m+1
        B=[[H[i][j]-(mu if i==j else 0) for j in range(s)] for i in range(s)]
        Q,R=_qr_householder(B)
        Hnew=_mm(R,Q)
        for i in range(s): Hnew[i][i]+=mu
        for i in range(s):
            for j in range(s): H[i][j]=Hnew[i][j]
        # Update accumulated Schur vectors in active block.
        Qa=_eye(n)
        for i in range(s):
            for j in range(s): Qa[i][j]=Q[i][j]
        Qacc=_mm(Qacc,Qa)
        it+=1
    converged=(m==0)
    vals=[H[i][i] for i in range(n)]
    cols=[]
    for j,lam in enumerate(vals):
        y=_backsub(H,j,lam)
        x=[sum(Qacc[i][k]*y[k] for k in range(n)) for i in range(n)]
        sc=max((abs(v) for v in x),default=0.0)
        x=[v/sc for v in x] if sc else [1+0j if i==j else 0j for i in range(n)]
        x=_refine_eigenvector_nullsolve(M,lam,x)
        cols.append(tuple(x))
    residual=sum(abs(H[i][i-1]) for i in range(1,n))
    return HessenbergQRApproximation(tuple(vals),tuple(cols),converged,it,residual)


@dataclass(frozen=True,slots=True)
class HM2017Certificate:
    transform: Matrix
    inverse_transform: Matrix
    transformed_matrix: Matrix
    eigenvalue_boxes: tuple[ComplexBall,...]
    eta: Fraction
    mu: Fraction
    sigma: Fraction
    alpha: Fraction
    eigenvector_correction_bound: Fraction
    pairwise_disjoint: bool
    work_bits: int


def certify_simple_spectrum_hm(A,T0,*,guard_bits=32):
    """Certify a simple spectrum using the HM2017 perturbation inequalities."""
    if not isinstance(A,Matrix) or A.nrows!=A.ncols: raise ValueError('A must be square Matrix')
    n=A.nrows; bits=min(1_000_000,A.bits+max(16,int(guard_bits)))
    Ac=_complex_matrix(A,bits); T,Y=_point_transform(T0,bits,n); D=Y@Ac@T
    if n==1:
        d=D[0,0]; return HM2017Certificate(T,Y,D,(d,),Fraction(0),d.abs().upper,Fraction(0),Fraction(1,4),Fraction(0),True,bits)
    eta=Fraction(0)
    for i in range(n):
        eta=max(eta,sum((D[i,j].abs().upper for j in range(n) if i!=j),Fraction(0)))
    mu=max((D[i,i].abs().upper for i in range(n)),default=Fraction(0))
    sigma=min((D[i,i]-D[j,j]).abs().lower for i in range(n) for j in range(i))
    if sigma<=0 or mu<=0: raise ArithmeticError('HM simple-spectrum separation is not positive')
    alpha=min(sigma/(6*mu),Fraction(1,4))
    if eta > alpha*mu/8 or eta > alpha*sigma/8:
        raise ArithmeticError('HM perturbation inequalities are not satisfied')
    boxes=tuple(ComplexBall(D[i,i].real.increase(eta),D[i,i].imag.increase(eta)) for i in range(n))
    for i in range(n):
        for j in range(i):
            if (boxes[i]-boxes[j]).abs().lower<=0:
                raise ArithmeticError('HM eigenvalue boxes overlap')
    corr=3*eta/sigma
    return HM2017Certificate(T,Y,D,boxes,eta,mu,sigma,alpha,corr,True,bits)


@dataclass(frozen=True,slots=True)
class GershgorinMemberDisk:
    center: ComplexBall
    radius: Fraction
    index: int

@dataclass(frozen=True,slots=True)
class GershgorinSpectrumCluster:
    members: tuple[GershgorinMemberDisk,...]
    count: int
    enclosure: ComplexBall

@dataclass(frozen=True,slots=True)
class ClusteredSpectrumCertificate:
    transform: Matrix
    inverse_transform: Matrix
    transformed_matrix: Matrix
    clusters: tuple[GershgorinSpectrumCluster,...]
    counts_sum_to_dimension: bool
    work_bits: int


def _disk_overlap(a:GershgorinMemberDisk,b:GershgorinMemberDisk):
    d=(a.center-b.center).abs().lower
    return d <= a.radius+b.radius


def certify_spectrum_gershgorin_clusters(A,T0,*,guard_bits=32):
    """Uniform connected Gershgorin cluster counts after a point similarity.

    For each row, the diagonal rectangle is absorbed into a fixed point-centred
    disk, and the off-diagonal row sum is added to the radius. Connected
    components of these enlarged disks are separated from one another. The
    Gershgorin separation theorem then gives exactly k eigenvalues in a component
    containing k row disks, for every matrix represented by A.
    """
    if not isinstance(A,Matrix) or A.nrows!=A.ncols: raise ValueError('A must be square Matrix')
    n=A.nrows; bits=min(1_000_000,A.bits+max(16,int(guard_bits)))
    Ac=_complex_matrix(A,bits); T,Y=_point_transform(T0,bits,n); D=Y@Ac@T
    members=[]
    for i in range(n):
        c=ComplexBall.point(D[i,i].real.midpoint,D[i,i].imag.midpoint,bits)
        diag_rad=(D[i,i]-c).abs().upper
        off=sum((D[i,j].abs().upper for j in range(n) if i!=j),Fraction(0))
        members.append(GershgorinMemberDisk(c,diag_rad+off,i))
    # Connected components of overlap graph.
    unseen=set(range(n)); comps=[]
    while unseen:
        seed=unseen.pop(); comp={seed}; stack=[seed]
        while stack:
            i=stack.pop()
            hits=[j for j in list(unseen) if _disk_overlap(members[i],members[j])]
            for j in hits: unseen.remove(j); comp.add(j); stack.append(j)
        comps.append(sorted(comp))
    clusters=[]
    for comp in comps:
        rl=min(members[i].center.real.lower-members[i].radius for i in comp)
        ru=max(members[i].center.real.upper+members[i].radius for i in comp)
        il=min(members[i].center.imag.lower-members[i].radius for i in comp)
        iu=max(members[i].center.imag.upper+members[i].radius for i in comp)
        enclosure=ComplexBall.bounds(rl,ru,il,iu,bits)
        clusters.append(GershgorinSpectrumCluster(tuple(members[i] for i in comp),len(comp),enclosure))
    # Enlarged components must be genuinely separated.
    for a in range(len(clusters)):
        for b in range(a):
            for x in clusters[a].members:
                for y in clusters[b].members:
                    if _disk_overlap(x,y): raise ArithmeticError('internal Gershgorin component separation failure')
    return ClusteredSpectrumCertificate(T,Y,D,tuple(clusters),sum(c.count for c in clusters)==n,bits)


def certify_spectrum_hm_auto(A,*,tol=1e-12,maxiter=None,guard_bits=32):
    """Hessenberg QR candidates followed by independent HM simple-spectrum proof."""
    ap=approx_eig_hessenberg_qr(A,tol=tol,maxiter=maxiter)
    n=A.nrows; T=[[ap.right_vectors[j][i] for j in range(n)] for i in range(n)]
    return ap,certify_simple_spectrum_hm(A,T,guard_bits=guard_bits)


__all__=[
    'HessenbergQRApproximation','HM2017Certificate','GershgorinMemberDisk',
    'GershgorinSpectrumCluster','ClusteredSpectrumCertificate',
    'approx_eig_hessenberg_qr','certify_simple_spectrum_hm',
    'certify_spectrum_gershgorin_clusters','certify_spectrum_hm_auto',
]
