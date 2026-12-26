"""Balanced Francis QR candidates and adaptive certified left/right eigenpairs.

All floating-point work in this module is heuristic candidate generation only.
Every accepted result is re-certified by interval HM/Krawczyk routines.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import sqrt, ldexp, isfinite

from .complex import ComplexBall
from .linalg import Matrix
from .eigen_clusters import _midpoint_complex
from .production_spectral import _householder_hessenberg, _refine_eigenvector_nullsolve, _solve_float, certify_simple_spectrum_hm
from .nonnormal import certify_nonnormal_eigenpair, NonnormalInvariantPairCertificate
from .rump_spectral import approx_eig_implicit_qr


def _eye(n):
    return [[1+0j if i == j else 0j for j in range(n)] for i in range(n)]

def _householder_hessenberg_noq(A):
    """Floating Hessenberg reduction without accumulating Schur vectors."""
    n=len(A); H=[row[:] for row in A]
    for k in range(n-2):
        x=[H[i][k] for i in range(k+1,n)]
        v=_householder_vector(x)
        if v is None: continue
        m=len(v)
        for j in range(k,n):
            dot=sum(v[t].conjugate()*H[k+1+t][j] for t in range(m))
            for t in range(m): H[k+1+t][j]-=2*v[t]*dot
        # Only rows through the last potentially nonzero Hessenberg row matter.
        for i in range(n):
            dot=sum(H[i][k+1+t]*v[t] for t in range(m))
            for t in range(m): H[i][k+1+t]-=2*dot*v[t].conjugate()
        for i in range(k+2,n):
            if abs(H[i][k]) < 1e-14*(1+abs(H[k+1][k])): H[i][k]=0j
    return H


def _householder_vector(x):
    nx = sqrt(sum(abs(z)**2 for z in x))
    if nx == 0:
        return None
    phase = x[0] / abs(x[0]) if x[0] != 0 else 1+0j
    v = list(x)
    v[0] += phase * nx
    nv = sqrt(sum(abs(z)**2 for z in v))
    if nv == 0:
        return None
    return [z / nv for z in v]


def _apply_householder_similarity(H, k, v):
    """Apply embedded Q* H Q, Q=I-2vv*, exploiting Hessenberg locality."""
    n=len(H); m=len(v); idx=list(range(k,k+m))
    # Left update: earlier columns are structurally zero for these rows.
    j0=max(0,k-1)
    for j in range(j0,n):
        dot=sum(v[t].conjugate()*H[idx[t]][j] for t in range(m))
        for t in range(m): H[idx[t]][j]-=2*v[t]*dot
    # Right update: Hessenberg structure bounds the last nonzero affected row.
    imax=min(n,k+m+1)
    for i in range(imax):
        dot=sum(H[i][idx[t]]*v[t] for t in range(m))
        for t in range(m): H[i][idx[t]]-=2*dot*v[t].conjugate()


def _trailing_pair(H, hi):
    a,b,c,d = H[hi-1][hi-1],H[hi-1][hi],H[hi][hi-1],H[hi][hi]
    tr = a+d
    det = a*d-b*c
    disc = tr*tr-4*det
    root = disc**0.5
    return (tr+root)/2, (tr-root)/2


def _francis_double_shift_step(H, lo, hi):
    """One Francis double-shift step on an upper-Hessenberg active block."""
    if hi-lo+1 < 3:
        return
    a,b,c,d = H[hi-1][hi-1],H[hi-1][hi],H[hi][hi-1],H[hi][hi]
    s = a+d
    t = a*d-b*c
    h00 = H[lo][lo]
    x = h00*h00 + H[lo][lo+1]*H[lo+1][lo] - s*h00 + t
    y = H[lo+1][lo] * (H[lo][lo] + H[lo+1][lo+1] - s)
    z = H[lo+1][lo] * H[lo+2][lo+1]
    v = _householder_vector([x,y,z])
    if v is not None:
        _apply_householder_similarity(H,lo,v)
    for k in range(lo+1, hi):
        m = min(3, hi-k+1)
        vec = [H[k+r][k-1] for r in range(m)]
        v = _householder_vector(vec)
        if v is None:
            continue
        _apply_householder_similarity(H,k,v)
        for i in range(k+1, min(hi+1,k+m)):
            H[i][k-1] = 0j
    # clean tiny roundoff below the Hessenberg band only
    scale=max(1.0,max(abs(z) for row in H for z in row))
    for i in range(len(H)):
        for j in range(max(0,i-1)):
            if abs(H[i][j]) < 1e-13*scale:
                H[i][j]=0j


@dataclass(frozen=True, slots=True)
class BalanceResult:
    exponents: tuple[int,...]
    balanced_midpoint: tuple[tuple[complex,...],...]
    changed: bool
    sweeps: int


def balance_midpoint_power2(A: Matrix, *, max_sweeps=32):
    """Heuristic Osborne-style exact-power-of-two diagonal balancing.

    Returns B = D^{-1} A D at midpoint level, with D_ii = 2**exponents[i].
    No certification claim is made by this function.
    """
    if not isinstance(A,Matrix) or A.nrows!=A.ncols:
        raise ValueError('A must be square Matrix')
    n=A.nrows
    M=[[_midpoint_complex(A[i,j]) for j in range(n)] for i in range(n)]
    ex=[0]*n; changed_any=False; sweeps=0
    for sweep in range(max_sweeps):
        changed=False; sweeps=sweep+1
        for i in range(n):
            r=sum(abs(M[i][j]) for j in range(n) if j!=i)
            c=sum(abs(M[j][i]) for j in range(n) if j!=i)
            if r==0 or c==0 or not (isfinite(r) and isfinite(c)):
                continue
            old=r+c; f=1.0; cc=c; rr=r
            while cc < rr/2 and ex[i] < 512:
                cc*=2; rr/=2; f*=2
            while cc >= rr*2 and ex[i] > -512:
                cc/=2; rr*=2; f/=2
            if f!=1.0 and cc+rr < 0.95*old:
                # row i /= f, column i *= f => B = D^-1 A D
                for j in range(n): M[i][j] /= f
                for j in range(n): M[j][i] *= f
                k=0; ff=f
                while ff>1: ff/=2; k+=1
                while ff<1: ff*=2; k-=1
                ex[i]+=k; changed=changed_any=True
        if not changed: break
    return BalanceResult(tuple(ex),tuple(tuple(r) for r in M),changed_any,sweeps)


@dataclass(frozen=True, slots=True)
class FrancisQRApproximation:
    eigenvalues: tuple[complex,...]
    right_vectors: tuple[tuple[complex,...],...]
    converged: bool
    iterations: int
    residual_subdiagonal: float
    balanced: bool
    balance_exponents: tuple[int,...]
    used_double_shift: bool
    algorithm: str = 'francis-double-shift'


def _approx_francis_from_midpoint(M, *, tol=1e-12, maxiter=None):
    n=len(M)
    H=_householder_hessenberg_noq([list(r) for r in M])
    if maxiter is None: maxiter=max(120,30*n+80)
    scale=max(1.0,max(abs(z) for row in H for z in row)) if n else 1.0
    m=n-1; it=0; used=False
    while m>0 and it<maxiter:
        if abs(H[m][m-1]) <= tol*(abs(H[m-1][m-1])+abs(H[m][m])+scale*1e-16):
            H[m][m-1]=0j; m-=1; continue
        lo=0
        for i in range(m-1,0,-1):
            if abs(H[i][i-1]) <= tol*(abs(H[i-1][i-1])+abs(H[i][i])+scale*1e-16):
                H[i][i-1]=0j; lo=i; break
        if m-lo+1==2:
            l1,l2=_trailing_pair(H,m)
            H[lo][lo]=l1; H[m][m]=l2; H[m][lo]=0j
            m-=2; it+=1; continue
        _francis_double_shift_step(H,lo,m); used=True; it+=1
    converged=(m<=0)
    vals=tuple(H[i][i] for i in range(n))
    cols=[]
    M0=[list(r) for r in M]
    for j,lam in enumerate(vals):
        guess=[1+0j if i==j else 0j for i in range(n)]
        x=_refine_eigenvector_nullsolve(M0,lam,guess)
        sc=max((abs(v) for v in x),default=0.0)
        cols.append(tuple(v/sc for v in x) if sc else tuple(guess))
    residual=sum(abs(H[i][i-1]) for i in range(1,n))
    return vals,tuple(cols),converged,it,residual,used


def approx_eig_francis_qr(A:Matrix, *, tol=1e-12, maxiter=None, balance=True):
    """Balanced Francis double-shift QR candidate generator. NOT a certificate."""
    if not isinstance(A,Matrix) or A.nrows!=A.ncols:
        raise ValueError('A must be square Matrix')
    n=A.nrows
    if balance:
        br=balance_midpoint_power2(A)
        M=[list(r) for r in br.balanced_midpoint]; ex=br.exponents
    else:
        M=[[_midpoint_complex(A[i,j]) for j in range(n)] for i in range(n)]
        br=BalanceResult(tuple(0 for _ in range(n)),tuple(tuple(r) for r in M),False,0); ex=br.exponents
    vals,vecs,conv,it,resid,used=_approx_francis_from_midpoint(M,tol=tol,maxiter=maxiter)
    # Transform B-eigenvectors back to A: x = D y.
    out=[]
    for y in vecs:
        x=[]
        for i,v in enumerate(y):
            try: x.append(complex(ldexp(v.real,ex[i]),ldexp(v.imag,ex[i])))
            except OverflowError: x.append(v*(2.0**max(-1022,min(1023,ex[i]))))
        sc=max((abs(v) for v in x),default=0.0)
        out.append(tuple(v/sc for v in x) if sc else y)
    return FrancisQRApproximation(vals,tuple(out),conv,it,resid,br.changed,br.exponents,used)


def _matrix_from_midpoint(M,bits):
    return Matrix([[ComplexBall.point(z.real,z.imag,bits) for z in row] for row in M],bits=bits,complex_=True)


def _unbalance_vectors(vecs, exponents):
    out=[]
    for y in vecs:
        x=[]
        for i,v in enumerate(y):
            try: x.append(complex(ldexp(v.real,exponents[i]),ldexp(v.imag,exponents[i])))
            except OverflowError: x.append(v*(2.0**max(-1022,min(1023,exponents[i]))))
        sc=max((abs(v) for v in x),default=0.0)
        out.append(tuple(v/sc for v in x) if sc else tuple(y))
    return tuple(out)


def _wrap_implicit_candidate(A:Matrix, *, tol=1e-12, maxiter=None, balance=False):
    n=A.nrows
    if balance:
        br=balance_midpoint_power2(A)
        B=_matrix_from_midpoint(br.balanced_midpoint,A.bits)
        fast=approx_eig_implicit_qr(B,tol=tol,maxiter=maxiter)
        vecs=_unbalance_vectors(fast.right_vectors,br.exponents)
        return FrancisQRApproximation(fast.eigenvalues,vecs,fast.converged,fast.iterations,fast.residual_subdiagonal,br.changed,br.exponents,False,'balanced-implicit-single-shift')
    fast=approx_eig_implicit_qr(A,tol=tol,maxiter=maxiter)
    return FrancisQRApproximation(fast.eigenvalues,fast.right_vectors,fast.converged,fast.iterations,fast.residual_subdiagonal,False,tuple(0 for _ in range(n)),False,'implicit-single-shift')


def approx_eig_balanced_auto(A:Matrix, *, tol=1e-12, maxiter=None):
    """Fast candidate policy: direct implicit QR, then balancing, then Francis.

    Candidate convergence is heuristic. Rigorous callers must independently
    certify all accepted spectral statements.
    """
    direct=_wrap_implicit_candidate(A,tol=tol,maxiter=maxiter,balance=False)
    if direct.converged:
        return direct
    balanced=_wrap_implicit_candidate(A,tol=tol,maxiter=maxiter,balance=True)
    if balanced.converged:
        return balanced
    slow=approx_eig_francis_qr(A,tol=tol,maxiter=maxiter,balance=True)
    return FrancisQRApproximation(slow.eigenvalues,slow.right_vectors,slow.converged,slow.iterations,slow.residual_subdiagonal,slow.balanced,slow.balance_exponents,slow.used_double_shift,'balanced-francis-double-shift')


@dataclass(frozen=True, slots=True)
class CertifiedLeftRightEigenpair:
    eigenvalue_box: ComplexBall
    right: NonnormalInvariantPairCertificate
    left_adjoint: NonnormalInvariantPairCertificate
    overlap: ComplexBall
    normalized_left_row: tuple[ComplexBall,...]
    biorthogonal_nonzero: bool


@dataclass(frozen=True, slots=True)
class AdaptiveSimpleSpectrumCertificate:
    approximation: FrancisQRApproximation
    hm_certificate: object
    eigenpairs: tuple[CertifiedLeftRightEigenpair,...]
    guard_bits_used: int
    attempts: tuple[int,...]
    balanced: bool
    candidate_algorithms_attempted: tuple[str,...] = ()


def _match_left_candidates(A, vals, right_vectors, *, tol=1e-12, maxiter=None):
    """Construct paired adjoint-right candidates from inverse right matrix.

    If T contains right eigenvectors as columns, row j of T^{-1} is a left
    eigenvector. Its conjugate is therefore a right eigenvector of A^H.
    """
    n=len(vals)
    T=[[right_vectors[j][i] for j in range(n)] for i in range(n)]
    try:
        cols=[]
        for j in range(n):
            e=[1+0j if i==j else 0j for i in range(n)]
            cols.append(_solve_float(T,e))
        # cols[j] is column j of T^{-1}; transpose to rows, then conjugate.
        inv=[[cols[j][i] for j in range(n)] for i in range(n)]
        out=[]
        for j in range(n):
            y=[inv[j][i].conjugate() for i in range(n)]
            sc=max(abs(v) for v in y)
            out.append(tuple(v/sc for v in y) if sc else tuple(y))
        return out
    except Exception:
        AH=A.conjugate_transpose()
        ap=approx_eig_francis_qr(AH,tol=tol,maxiter=maxiter,balance=True)
        unused=set(range(len(ap.eigenvalues))); matches=[]
        for lam in vals:
            q=min(unused,key=lambda r:abs(ap.eigenvalues[r]-lam.conjugate()))
            unused.remove(q); matches.append(ap.right_vectors[q])
        return matches


def _inner_product(ycol, xcol, bits):
    s=ComplexBall.point(0,0,bits)
    for y,x in zip(ycol,xcol): s=s+y.conjugate()*x
    return s


def certify_simple_spectrum_adaptive(A:Matrix, *, initial_guard_bits=16, max_guard_bits=256,
                                      tol=1e-12, maxiter=None, certify_vectors=True):
    """Balance + Francis candidates, then adaptive HM/Krawczyk certification.

    Guard precision doubles on certification failure. Candidate generation never
    contributes to the proof except by supplying centers.
    """
    # Candidate algorithms are tried in increasing cost order. A candidate can
    # converge numerically and still be rejected by HM; certification controls
    # the fallback, not the heuristic convergence flag.
    candidates=[_wrap_implicit_candidate(A,tol=tol,maxiter=maxiter,balance=False)]
    br=balance_midpoint_power2(A)
    if br.changed:
        candidates.append(_wrap_implicit_candidate(A,tol=tol,maxiter=maxiter,balance=True))
    candidates.append(approx_eig_francis_qr(A,tol=tol,maxiter=maxiter,balance=True))
    algorithms=[]; hm=None; ap=None; guards=[]; last=None
    for cand in candidates:
        algorithms.append(cand.algorithm)
        if not cand.converged:
            last=ArithmeticError(f'{cand.algorithm} did not converge')
            continue
        n=A.nrows
        T=[[cand.right_vectors[j][i] for j in range(n)] for i in range(n)]
        g=max(16,int(initial_guard_bits)); local=[]
        while g<=max_guard_bits:
            local.append(g)
            try:
                hm=certify_simple_spectrum_hm(A,T,guard_bits=g); ap=cand; guards=local; break
            except ArithmeticError as exc:
                last=exc; g*=2
        if hm is not None: break
    if hm is None or ap is None:
        raise ArithmeticError(f'adaptive simple-spectrum certification failed: {last}')
    if not certify_vectors:
        return AdaptiveSimpleSpectrumCertificate(ap,hm,(),guards[-1],tuple(guards),ap.balanced,tuple(algorithms))
    left_guesses=_match_left_candidates(A,ap.eigenvalues,ap.right_vectors,tol=tol,maxiter=maxiter)
    pairs=[]
    for i,lam in enumerate(ap.eigenvalues):
        r=certify_nonnormal_eigenpair(A,ap.right_vectors[i],lam,guard_bits=guards[-1])
        l=certify_nonnormal_eigenpair(A.conjugate_transpose(),left_guesses[i],lam.conjugate(),guard_bits=guards[-1])
        xr=[r.basis[k,0] for k in range(n)]
        yl=[l.basis[k,0] for k in range(n)]
        ov=_inner_product(yl,xr,r.work_bits)
        nonzero=ov.abs().lower>0
        if not nonzero:
            raise ArithmeticError('certified left/right eigenvectors have overlap containing zero')
        # Left row l^H / (l^H r), so the certified dot product contains 1.
        row=tuple(y.conjugate()/ov for y in yl)
        # Match the HM eigenvalue box by nearest midpoint, rather than assuming QR order.
        box=min(hm.eigenvalue_boxes,key=lambda z:abs(complex(float(z.real.midpoint),float(z.imag.midpoint))-lam))
        if not (r.eigenvalue-box).contains_zero():
            raise ArithmeticError('Krawczyk right eigenvalue does not overlap HM enclosure')
        if not (l.eigenvalue.conjugate()-box).contains_zero():
            raise ArithmeticError('Krawczyk left eigenvalue does not overlap HM enclosure')
        pairs.append(CertifiedLeftRightEigenpair(box,r,l,ov,row,True))
    return AdaptiveSimpleSpectrumCertificate(ap,hm,tuple(pairs),guards[-1],tuple(guards),ap.balanced,tuple(algorithms))


__all__=[
    'BalanceResult','FrancisQRApproximation','CertifiedLeftRightEigenpair','AdaptiveSimpleSpectrumCertificate',
    'balance_midpoint_power2','approx_eig_francis_qr','approx_eig_balanced_auto','certify_simple_spectrum_adaptive',
]
