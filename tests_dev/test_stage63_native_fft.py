"""Deferred numerical fixtures. Run only on authorization."""
import tempfile
from pathlib import Path
import numpy as np
from certified_intervals import build_native_fft_dev, NativeFFTPlanDEV, verify_native_fft_dev


def main():
    rng=np.random.default_rng(63)
    with tempfile.TemporaryDirectory() as d:
        lib=build_native_fft_dev(Path(d)/'libcbi_fft.so')
        for n in (1,2,3,5,8,17,32,63,64,97):
            x=rng.normal(size=(3,n))+1j*rng.normal(size=(3,n))
            for norm in ('none','backward','forward','ortho'):
                with NativeFFTPlanDEV(x.shape,library=lib,axes=(-1,),norm=norm) as p:
                    y=p.execute(x);expected=np.fft.fft(x,norm='backward' if norm=='none' else norm)
                    np.testing.assert_allclose(y,expected,rtol=1e-12,atol=1e-12)
                    np.testing.assert_allclose(p.execute(y,inverse=True),x*(n if norm=='none' else 1),rtol=1e-12,atol=1e-12)
            with NativeFFTPlanDEV(x.shape,library=lib,axes=(-1,)) as p:
                y=p.rfft(x.real);np.testing.assert_allclose(y,np.fft.rfft(x.real),rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose(p.irfft(y),x.real,rtol=1e-12,atol=1e-12)
        x=rng.normal(size=(3,7,8))[:,::-1,:]
        with NativeFFTPlanDEV(x.shape,library=lib,axes=(0,2)) as p:
            np.testing.assert_allclose(p.execute(x),np.fft.fftn(x,axes=(0,2)),rtol=1e-12,atol=1e-12)
        for n in (3,8):
            x=np.arange(n,dtype=float)
            with NativeFFTPlanDEV((n,),library=lib) as p:
                proof=verify_native_fft_dev(x,p.execute(x),bits=128)
                assert proof.max_component_error < 1e-12 and not proof.verification_certified
        try:NativeFFTPlanDEV((1024,),library=lib,max_payload_bytes=1)
        except MemoryError:pass
        else:raise AssertionError('cap must reject')
        p=NativeFFTPlanDEV((1,),library=lib);p.close()
        try:p.execute([1])
        except RuntimeError:pass
        else:raise AssertionError('closed plan must reject')

if __name__=='__main__':main()
