"""Deferred numerical fixtures. Run on CPU, CUDA, MPI and MPI+CUDA separately."""
import os
import numpy as np
import pytest
from certified_intervals import DistributedGraphDEV

# Directed chain with one zero-weight structural arc, plus dangling vertices.
A=np.array([[0,0,0,0,0,0], [2,0,0,0,0,0], [0,3,0,0,0,0], [1,0,0,0,0,0], [0,0,4,1,0,0], [0,0,0,0,0,0]],dtype=np.int64)

def fixture(comm,backend):
    n=len(A);p=1 if comm is None else comm.Get_size();r=0 if comm is None else comm.Get_rank()
    if p>n:pytest.skip('nonempty shards required')
    q,m=divmod(n,p);lo=r*q+min(r,m);hi=(r+1)*q+min(r+1,m)
    ptr=[0];cols=[];w=[]
    for i in range(lo,hi):
        for j in range(n):
            if A[i,j] or (i,j)==(5,4):cols.append(j);w.append(int(A[i,j]))
        ptr.append(len(cols))
    return DistributedGraphDEV(n,ptr,cols,w,comm=comm,backend=backend),lo,hi

@pytest.mark.parametrize('backend',['cpu','gpu'])
def test_local_and_coupled(backend):
    if backend=='gpu' and os.getenv('CBI_TEST_GPU')!='1':pytest.skip('explicit GPU campaign only')
    comm=None
    if os.getenv('CBI_TEST_MPI')=='1':
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    g,lo,hi=fixture(comm,backend); x=np.arange(6,dtype=float)
    np.testing.assert_allclose(g.matvec(x[lo:hi]).local_values,(A@x)[lo:hi])
    d=g.bfs(0);assert d.converged
    expected=np.array([0,1,2,1,2,3]);np.testing.assert_array_equal(d.local_values,expected[lo:hi]);assert g.verify_bfs(0,d.local_values)
    bad=expected.copy();bad[5]=-1;assert not g.verify_bfs(0,bad[lo:hi])
    strength=A.sum(axis=0);P=np.divide(A,strength[None,:],out=np.zeros(A.shape,float),where=strength[None,:]>0);P[:,strength==0]=1/6
    exact=np.linalg.solve(np.eye(6)-.85*P,np.full(6,.15/6));p=g.pagerank(tol=1e-13)
    assert p.converged;np.testing.assert_allclose(p.local_values,exact[lo:hi],rtol=1e-11,atol=1e-12)
    y=g.diffuse(x[lo:hi],step=.1,steps=1);np.testing.assert_allclose(y.local_values,(x+.1*(A@x-A.sum(axis=1)*x))[lo:hi])
    theta=np.full(6,.7);omega=np.full(6,.25);y=g.kuramoto(theta[lo:hi],omega[lo:hi],step=.1,steps=2);np.testing.assert_allclose(y.local_values,.75,atol=1e-12)
    with pytest.raises(ValueError):g.diffuse(x[lo:hi],step=2,steps=1)

def test_empty_edges_and_limits():
    g=DistributedGraphDEV(2,[0,0,0],[],[])
    assert not g.bfs(0,max_steps=0).converged
    assert g.verify_bfs(0,[0,-1]);assert not g.verify_bfs(0,[0,1])
    np.testing.assert_array_equal(g.pagerank().local_values,[.5,.5])
    with pytest.raises(ValueError):DistributedGraphDEV(2,[0,1,1],[2],[1])
    with pytest.raises(ValueError):DistributedGraphDEV(2,[0,1,1],[0],[1],max_workspace_bytes=1)
