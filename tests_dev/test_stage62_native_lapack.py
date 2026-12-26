"""Deferred runtime fixtures. Do not execute until authorized."""
import tempfile
from pathlib import Path
import numpy as np
from certified_intervals import (NativeLAPACKDEV, NativeBLASDEV, Matrix,
    build_native_lapack_dev, build_native_blas_dev, verify_native_dense_solve_dev)


def main():
    rng=np.random.default_rng(62)
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)
        blas=NativeBLASDEV(library=build_native_blas_dev(p/'libblas.so'))
        lap=NativeLAPACKDEV(library=build_native_lapack_dev(p/'liblapack.so'),blas=blas)
        for cx in [False,True]:
            A=rng.normal(size=(7,7)); B=rng.normal(size=(7,3))
            if cx: A=A+1j*rng.normal(size=A.shape);B=B+1j*rng.normal(size=B.shape)
            A+=3*np.eye(7); f=lap.lu(A);perm,L,U=lap.unpack_lu(f)
            np.testing.assert_allclose(L@U,A[perm,:],rtol=1e-11,atol=1e-11)
            X=lap.solve(A,B,refinement_steps=2)
            np.testing.assert_allclose(A@X,B,rtol=1e-11,atol=1e-11)
            R=lap.inverse(A);np.testing.assert_allclose(A@R,np.eye(7),atol=1e-11)
            M=A@A.conj().T+np.eye(7);M=(M+M.conj().T)/2
            L=lap.cholesky(M);np.testing.assert_allclose(L@L.conj().T,M,atol=1e-11)
            L,D=lap.ldlt(M);np.testing.assert_allclose((L*D)@L.conj().T,M,atol=1e-11)
            Q,T=lap.qr(A[:,:4]);np.testing.assert_allclose(Q@T,A[:,:4],atol=1e-11)
            np.testing.assert_allclose(Q.conj().T@Q,np.eye(4),atol=1e-11)
        for shape in [(9,4),(4,9),(5,5)]:
            A=rng.normal(size=shape);u,s,vh=lap.svd(A)
            np.testing.assert_allclose((u*s)@vh,A,rtol=1e-10,atol=1e-10)
            np.testing.assert_allclose(s,np.linalg.svd(A,compute_uv=False),rtol=1e-10,atol=1e-10)
        u,s,vh=lap.svd(np.zeros((5,3)));np.testing.assert_allclose(u.T@u,np.eye(3),atol=1e-12)
        H=rng.normal(size=(7,7));H=(H+H.T)/2
        w,V=lap.eigh(H);np.testing.assert_allclose(H@V,V*w,atol=1e-11)
        np.testing.assert_allclose(w,np.linalg.eigvalsh(H),atol=1e-11)
        A=Matrix([[2,1],[1,2]],bits=128);B=Matrix([[3],[3]],bits=128)
        proof=verify_native_dense_solve_dev(A,B,[[1.],[1.]],[[2/3,-1/3],[-1/3,2/3]])
        assert proof.enclosure is not None and not proof.certified
        assert all(proof.enclosure[i,0].lower<=1<=proof.enclosure[i,0].upper for i in range(2))
        try:lap.lu(np.zeros((2,2)))
        except ArithmeticError:pass
        else:raise AssertionError('singular LU accepted')
        try:lap.cholesky(np.diag([1.,-1.]))
        except ArithmeticError:pass
        else:raise AssertionError('indefinite Cholesky accepted')
        assert verify_native_dense_solve_dev(A,B,[[1.],[1.]],[[0.,0.],[0.,0.]]).enclosure is None
    print('Stage62 deferred fixtures PASS')

if __name__=='__main__':main()
