"""Deferred DEV59 fixtures: execute only during authorized certification."""
import os
import numpy as np
import pytest
from certified_intervals import DistributedSpectralGraphDEV

@pytest.fixture(params=['cpu','gpu'])
def bc(request):
    backend=request.param
    if backend=='gpu' and os.getenv('CBI_TEST_GPU')!='1':pytest.skip('explicit GPU campaign only')
    comm=None
    if os.getenv('CBI_TEST_MPI')=='1':
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    device=int(os.environ['CBI_GPU_DEVICE']) if backend=='gpu' and 'CBI_GPU_DEVICE' in os.environ else None
    return backend,comm,device

def make(n,arcs,bc):
    backend,comm,device=bc;p=1 if comm is None else comm.Get_size();r=0 if comm is None else comm.Get_rank()
    if p>n:pytest.skip('nonempty shards required')
    q,m=divmod(n,p);lo=r*q+min(r,m);hi=(r+1)*q+min(r+1,m)
    ptr=[0];cols=[];weights=[];A=np.zeros((n,n))
    for a,b,w in arcs:A[b,a]=w
    for i in range(lo,hi):
        for a,b,w in sorted(arcs):
            if b==i:cols.append(a);weights.append(w)
        ptr.append(len(cols))
    g=DistributedSpectralGraphDEV(n,ptr,cols,weights,comm=comm,backend=backend,gpu_device=device)
    W=A+A.T;d=W.sum(axis=1);L=np.diag(d)-W;inv=np.zeros(n);inv[d>0]=1/np.sqrt(d[d>0]);Ln=inv[:,None]*L*inv[None,:]
    return g,lo,hi,L,Ln

def test_laplacian_and_proof(bc):
    g,lo,hi,L,Ln=make(6,[(0,1,3),(1,0,2),(1,2,1),(2,3,4),(3,3,7),(4,5,0)],bc)
    X=np.arange(12,dtype=float).reshape(6,2)-2.5
    for normalized,M in ((False,L),(True,Ln)):
        np.testing.assert_allclose(g.laplacian_matvec(X[lo:hi],normalized=normalized),(M@X)[lo:hi],rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(g.laplacian_matvec(X[lo:hi,0],normalized=normalized),(M@X[:,0])[lo:hi],rtol=1e-12,atol=1e-12)
        # Exact isolate eigenvalue zero even with structural zero arc.
        x=np.array([0.,0.,0.,0.,1.,0.]);p=g.verify_eigenvalue(x[lo:hi],0.,normalized=normalized)
        assert p.enclosure.lower<=0<=p.enclosure.upper and p.residual_radius==0
        x=np.array([1.,-1.,2.,-3.,4.,-5.]);mu=0.75;p=g.verify_eigenvalue(x[lo:hi],mu,normalized=normalized)
        residual=np.linalg.norm(M@x-mu*x)/np.linalg.norm(x)
        assert float(p.residual_radius)+1e-12>=residual
        assert not p.verification_certified and not p.eigenvalue_index_certified

def test_krylov(bc):
    g,lo,hi,L,Ln=make(5,[(0,1,1),(1,2,2),(2,3,3),(3,4,4)],bc)
    for norm,M in ((False,L),(True,Ln)):
        # Full small trial basis, exact dimension, avoids random-start ambiguity.
        r=g.spectrum(np.eye(5)[lo:hi],normalized=norm,k=2,max_basis=5,maxiter=3)
        assert r.converged
        np.testing.assert_allclose(r.values,np.linalg.eigvalsh(M)[:2],atol=1e-10)

def test_bipartite_and_core(bc):
    g,lo,hi,_,_=make(6,[(0,1,0),(1,0,1),(1,2,1),(2,3,1),(3,1,1),(4,4,1)],bc)
    b=g.bipartite();assert b.bipartite is False
    assert g.verify_bipartite(b.local_colors,bipartite=False,labels=b.local_labels,hops=b.local_hops)
    assert not g.verify_bipartite(b.local_colors,bipartite=True)
    c=g.core_numbers();assert c.converged
    np.testing.assert_array_equal(c.local_core,np.array([2,2,2,2,0,0])[lo:hi])
    assert g.verify_core_numbers(c.local_core,c.local_layers)
    bad=np.zeros(6,dtype=int);assert not g.verify_core_numbers(bad[lo:hi],c.local_layers)
    assert not g.core_numbers(max_rounds=0).converged
    g,lo,hi,_,_=make(5,[(0,1,0),(1,2,1),(2,3,1)],bc)
    b=g.bipartite();assert b.bipartite is True and g.verify_bipartite(b.local_colors,bipartite=True)
    c=g.core_numbers();np.testing.assert_array_equal(c.local_core,np.array([1,1,1,1,0])[lo:hi]);assert g.verify_core_numbers(c.local_core,c.local_layers)
