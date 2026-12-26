import numpy as np
import pytest, os
from certified_intervals._gpu_lexsort_dev import integer_lexsort
class ArrayOnly:
    __name__ = 'array_only'
    int64=np.int64; uint64=np.uint64
    empty=staticmethod(np.empty); any=staticmethod(np.any)
    @staticmethod
    def lexsort(keys):
        assert isinstance(keys,np.ndarray) and keys.dtype==np.int64
        return np.lexsort(keys)
@pytest.mark.parametrize('backend',['numpy','array_only','gpu'])
def test_exact_integer_keys(backend):
    if backend=='gpu':
        if os.environ.get('CBI_TEST_CUDA')!='1':pytest.skip('CUDA opt-in')
        xp=pytest.importorskip('cupy'); assert xp.cuda.runtime.getDeviceCount()>0
    else:xp=np if backend=='numpy' else ArrayOnly
    a=np.array([2**53+1,2**53,2**53+1,2**53+1],dtype=np.uint64)
    b=np.array([-2,-2,-3,-3],dtype=np.int64)
    expected=np.lexsort((a.astype(np.int64),b))
    aa,bb=(xp.asarray(a),xp.asarray(b)) if backend=='gpu' else (a,b)
    result=integer_lexsort(xp,(aa,bb))
    if backend=='gpu':result=xp.asnumpy(result)
    np.testing.assert_array_equal(result,expected)
    assert integer_lexsort(xp,(aa[:0],bb[:0])).size==0
    if backend!='numpy':
        bad=np.array([2**63],dtype=np.uint64)
        if backend=='gpu':bad=xp.asarray(bad)
        with pytest.raises(OverflowError):integer_lexsort(xp,(bad,))
