"""Exercise inherited Stage38 scripts with explicit per-rank pytest receipts."""
import os
from pathlib import Path
import runpy
import pytest

@pytest.mark.parametrize('script',['test_stage38_mpi_solver.py','test_stage38_mpi_nonlinear.py'])
def test_legacy_exact_mpi(script):
    if os.environ.get('CBI_TEST_MPI') != '1':
        pytest.skip('explicit MPI campaign only')
    from mpi4py import MPI
    assert MPI.COMM_WORLD.Get_size() > 1
    runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests_dev'/script),run_name='__main__')
