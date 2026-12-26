"""Separate the DEV108 structural boundary cases without altering inherited tests."""
import os
import numpy as np
import pytest
from tests_dev.test_stage71rc3_distributed_structure import make


def check_empty(bc, n):
    g, lo, hi, _ = make(n, [], bc)
    r = g.minimum_spanning_forest(max_merges=0)
    assert r.converged and r.total_weight == 0
    np.testing.assert_array_equal(r.local_labels, np.arange(lo, hi))
    assert len(r.local_selected) == 0
    assert g.verify_minimum_spanning_forest(r.local_labels, r.local_selected, 0)
    assert not g.verify_minimum_spanning_forest(r.local_labels, r.local_selected, 1)
    t = g.topological_order()
    assert t.converged and g.verify_topological_order(t.local_labels)
    np.testing.assert_array_equal(t.local_labels, np.zeros(hi-lo, dtype=int))
    r = g.strongly_connected_components()
    assert r.converged and g.verify_strong_components(r.local_labels)
    np.testing.assert_array_equal(r.local_labels, np.arange(lo, hi))


def test_distributed_empty_edges_mpi():
    if os.environ.get('CBI_TEST_MPI') != '1':
        pytest.skip('explicit MPI campaign only')
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    assert comm.Get_size() > 1
    check_empty(('cpu', comm, None), max(4, comm.Get_size()))


def check_singleton(comm):
    g, _, _, _ = make(1, [(0, 0, -1)], ('cpu', comm, None))
    r = g.minimum_spanning_forest()
    assert r.converged and r.total_weight == 0
    np.testing.assert_array_equal(r.local_labels, [0])
    np.testing.assert_array_equal(r.local_selected, [False])
    assert g.verify_minimum_spanning_forest(r.local_labels, r.local_selected, 0)
    assert not g.verify_minimum_spanning_forest(r.local_labels, r.local_selected, -1)
    s = g.strongly_connected_components()
    assert s.converged and g.verify_strong_components(s.local_labels)
    t = g.topological_order()
    assert t.converged and 'CYCLIC' in t.status
    assert g.verify_topological_order(t.local_labels, cyclic=True)


def test_singleton_serial():
    check_singleton(None)


def test_singleton_comm_self_mpi():
    if os.environ.get('CBI_TEST_MPI') != '1':
        pytest.skip('explicit MPI campaign only')
    from mpi4py import MPI
    assert MPI.COMM_WORLD.Get_size() > 1
    check_singleton(MPI.COMM_SELF)
