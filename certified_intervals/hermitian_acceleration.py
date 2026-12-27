"""Blocked Hermitian reduction and safeguarded Cuppen merge candidates."""
import numpy as np


def blocked_reduce(H, Q, norm, block_size=32):
    """Deferred rank-two trailing updates; compact WY for Q accumulation."""
    n = len(H)
    for start in range(0, n-2, block_size):
        stop = min(start+block_size, n-2)
        Y = np.zeros((n, stop-start), dtype=H.dtype)
        W = np.zeros_like(Y)
        R = np.zeros((stop-start, stop-start), dtype=H.dtype)
        for j,k in enumerate(range(start,stop)):
            U, S = Y[k+1:,:j], W[k+1:,:j]
            x = H[k+1:,k].copy()
            if j:
                x -= U@W[k,:j].conj()+S@Y[k,:j].conj()
            H[k,k] = (H[k,k]-2*np.vdot(W[k,:j],Y[k,:j]).real).real
            length = norm(x)
            if not length:
                H[k+1:,k] = H[k,k+1:] = 0
                continue
            phase = x[0]/abs(x[0]) if x[0] else 1.
            v = x/length
            v[0] += phase
            v /= norm(v)
            p = H[k+1:,k+1:]@v
            if j:
                p -= U@(S.conj().T@v)+S@(U.conj().T@v)
            p *= 2
            w = p-np.vdot(v,p).real*v
            Y[k+1:,j], W[k+1:,j] = v,w
            R[j,j] = 2
            if j:
                R[:j,j] = -2*R[:j,:j]@(Y[:,:j].conj().T@Y[:,j])
            H[k+1,k] = -phase*length
            H[k,k+1] = H[k+1,k].conjugate()
            H[k+2:,k] = H[k,k+2:] = 0
        U,S = Y[stop:],W[stop:]
        B = H[stop:,stop:]
        B -= U@S.conj().T+S@U.conj().T
        B[:] = (B+B.conj().T)*.5
        if Q is not None:
            Q -= ((Q@Y)@R)@Y.conj().T


def cuppen(diagonal, off, ql, tol=None, max_iter=100, leaf=32, workers=1, certify_secular=False):
    """Rank-one secular bisection; fallback on unresolved poles or residuals."""
    d,e = np.asarray(diagonal,float),np.asarray(off,float)
    n=len(d)
    if n<=leaf:
        return ql(d,e,True,tol,max_iter)
    scale=max(np.max(abs(d)),np.max(abs(e)))
    if not scale:
        return d.copy(),np.eye(n)
    d,e=d/scale,e/scale
    k=n//2
    rho=abs(e[k-1])
    a,b=d[:k].copy(),d[k:].copy()
    a[-1]-=rho; b[0]-=rho
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        left=workers//2
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(cuppen,a,e[:k-1],ql,tol,max_iter,leaf,left,certify_secular)
            r,V=cuppen(b,e[k:],ql,tol,max_iter,leaf,workers-left,certify_secular)
            l,U=future.result()
    else:
        l,U=cuppen(a,e[:k-1],ql,tol,max_iter,leaf,1,certify_secular)
        r,V=cuppen(b,e[k:],ql,tol,max_iter,leaf,1,certify_secular)
    poles=np.r_[l,r]; z=np.r_[U[-1,:],np.copysign(1.,e[k-1])*V[0,:]]
    order=np.argsort(poles); poles,z=poles[order],z[order]
    eps=np.finfo(float).eps
    def fallback():
        w,Z=ql(d,e,True,tol,max_iter)
        return w*scale,Z
    if rho==0:
        B=np.zeros((n,n)); B[:k,:k]=U; B[k:,k:]=V
        return poles*scale,B[:,order]
    # Exact repeated-pole deflation via an orthogonal basis in each eigenspace.
    B=np.zeros((n,n)); B[:k,:k]=U; B[k:,k:]=V
    B=B[:,order]
    active=[]; inactive=[]; j=0
    while j<n:
        end=j+1
        while end<n and poles[end]==poles[j]: end+=1
        zz=z[j:end].copy(); length=np.linalg.norm(zz)
        if length:
            v=zz/length; sign=np.copysign(1.,v[0]); v[0]+=sign
            v/=np.linalg.norm(v)
            B[:,j:end]-=2*np.outer(B[:,j:end]@v,v)
            z[j:end]=0.; z[j]=-sign*length
            active.append(j); inactive.extend(range(j+1,end))
        else: inactive.extend(range(j,end))
        j=end
    P=poles[active]; q=z[active]; m=len(P)
    roots=np.empty(m); X=np.empty((m,m))
    for i in range(m):
        lo=np.nextafter(P[i],np.inf)
        hi=np.nextafter(P[i+1],-np.inf) if i+1<m else P[-1]+rho*np.dot(q,q)+64*eps
        def f(x):
            t=q/(P-x)
            return 1+rho*np.dot(q,t),rho*np.dot(t,t)
        if not lo<hi or not f(lo)[0]<=0 or not f(hi)[0]>=0:
            return fallback()
        x=lo+(hi-lo)*.5
        for _ in range(128):
            value,derivative=f(x)
            if value>0: hi=x
            else: lo=x
            mid=lo+(hi-lo)*.5
            if mid==lo or mid==hi: break
            candidate=x-value/derivative if np.isfinite(derivative) and derivative>0 else mid
            # Guarantee contraction even if Newton hugs a pole.
            x=candidate if lo+.1*(hi-lo)<candidate<hi-.1*(hi-lo) else mid
        if certify_secular:
            from .secular_certificate import secular_bracket_certificate
            if not secular_bracket_certificate(P,q*q,rho,lo,hi): return fallback()
        root=lo+(hi-lo)*.5
        if np.any(root==P): return fallback()
        v=q/(P-root); v/=np.max(abs(v)); v/=np.sqrt(np.dot(v,v))
        roots[i],X[:,i]=root,v
    Z=np.column_stack((B[:,active]@X,B[:,inactive]))
    roots=np.r_[roots,poles[inactive]]
    order=np.argsort(roots); roots,Z=roots[order],Z[:,order]
    TZ=d[:,None]*Z; TZ[:-1]+=e[:,None]*Z[1:]; TZ[1:]+=e[:,None]*Z[:-1]
    bound=128*n*eps
    if not np.isfinite(Z).all() or np.max(abs(TZ-Z*roots))>bound or np.max(abs(Z.T@Z-np.eye(n)))>bound:
        return fallback()
    return roots*scale,Z
