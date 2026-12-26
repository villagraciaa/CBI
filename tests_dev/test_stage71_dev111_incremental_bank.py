"""Stateful rank-local RUP bank equivalence and transactional failure tests."""
import itertools
import pytest
from certified_intervals import CNFDEV
from certified_intervals.stage71_async_lemmas_dev import _VerifiedRUPBank, merge_global_rup_dev


def test_incremental_equivalence():
    rows=[tuple(i+1 if s==1 else -i-1 for i,s in enumerate(signs) if s)
          for signs in itertools.product((-1,0,1),repeat=2) if any(signs)]
    candidates=[(sum(1<<(x-1) for x in cl if x>0),sum(1<<(-x-1) for x in cl if x<0)) for cl in rows]
    for mask in range(256):
        cs=[cl for i,cl in enumerate(rows) if mask>>i&1];cnf=CNFDEV(2,cs,clause_count=len(cs))
        for cap in (0,1,3,8):
            bank=_VerifiedRUPBank(cnf,max_clauses=cap);old=()
            for packet in [(c,) for c in candidates]+[tuple(candidates[:cap]),()]:
                try:expected=merge_global_rup_dev(cnf,old,packet,max_clauses=cap)
                except ValueError:
                    with pytest.raises(ValueError):bank.merge(packet)
                    assert bank.snapshot==old
                else:
                    assert bank.merge(packet)==expected
                    old=expected
                    assert bank.merge(old)==old and bank.last_visits==0


def test_transactional_rollback():
    c=CNFDEV(3,[(1,2),(1,-2)],clause_count=2)
    b=_VerifiedRUPBank(c,max_clauses=4)
    with pytest.raises(ValueError):b.merge(((1,0),(0,1)))
    assert b.snapshot==()
    assert b.merge(((1,0),))==((1,0),) and b.last_visits>0
    assert b.merge(((1,0),))==((1,0),) and b.last_visits==0
    before=b.snapshot
    with pytest.raises(ValueError):b.merge(((1,4),(0,1)))
    assert b.snapshot==before
    assert b.merge(((1,4),))==((1,0),(1,4)) and b.last_visits>0
    with pytest.raises(ValueError):b.merge(((1,0),)*5)
    assert b.snapshot==((1,0),(1,4))
    with pytest.raises(ValueError):b.merge(((0,0),))
    assert b.snapshot==((1,0),(1,4))


def test_budget_and_model_isolation():
    c=CNFDEV(2,[(1,2),(1,-2)],clause_count=2)
    b=_VerifiedRUPBank(c,max_clause_visits=1)
    with pytest.raises(ValueError,match='budget'):b.merge(((1,0),))
    assert b.snapshot==() and b.last_visits==2
    b2=_VerifiedRUPBank(CNFDEV(2,[(2,)],clause_count=1))
    with pytest.raises(ValueError):b2.merge(((1,0),))
    assert b2.snapshot==()
    with pytest.raises(MemoryError):_VerifiedRUPBank(c,max_workspace_bytes=1)
