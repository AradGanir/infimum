import contextvars
import threading

import numpy as np
import pytest

from infimum import ops


def test_no_active_ledger_by_default():
    assert ops.current_ledger() is None


def test_activation_sets_and_restores_current_ledger():
    ledger = ops.Ledger()
    with ledger as entered:
        assert entered is ledger
        assert ops.current_ledger() is ledger
    assert ops.current_ledger() is None


def test_record_counts_long_ops_sqrts_and_calls():
    with ops.Ledger() as ledger:
        ops.record("oracle.f", 10)
        ops.record("oracle.f", 5)
        ops.record("torch.norm", 3, sqrts=1)

    assert dict(ledger.long_ops) == {"oracle.f": 15, "torch.norm": 3}
    assert dict(ledger.sqrts) == {"torch.norm": 1}
    assert dict(ledger.calls) == {"oracle.f": 2, "torch.norm": 1}
    assert ledger.total == 18
    assert ledger.total_sqrts == 1


def test_zero_cost_call_is_still_a_call():
    with ops.Ledger() as ledger:
        ops.record("noop", 0)
    assert dict(ledger.long_ops) == {"noop": 0}
    assert dict(ledger.calls) == {"noop": 1}
    assert ledger.total == 0


def test_record_without_active_ledger_counts_nothing():
    ledger = ops.Ledger()
    ops.record("oracle.f", 10)
    assert ledger.total == 0
    assert ops.current_ledger() is None


def test_record_accepts_numpy_integers():
    with ops.Ledger() as ledger:
        ops.record("x", np.int64(7), sqrts=np.int32(2))
    assert ledger.total == 7
    assert ledger.total_sqrts == 2
    assert type(ledger.total) is int


@pytest.mark.parametrize("bad", [1.0, 2.5, True, "3", None, np.float64(1.0)])
def test_record_rejects_non_integer_counts(bad):
    with pytest.raises(TypeError, match="long_ops must be an int"):
        ops.record("x", bad)
    with pytest.raises(TypeError, match="sqrts must be an int"):
        ops.record("x", 1, sqrts=bad)


def test_record_rejects_negative_counts():
    with pytest.raises(ValueError, match="non-negative"):
        ops.record("x", -1)
    with pytest.raises(ValueError, match="non-negative"):
        ops.record("x", 0, sqrts=-1)


@pytest.mark.parametrize("bad", ["", None, 3])
def test_record_rejects_bad_op_names(bad):
    with pytest.raises(ValueError, match="op must be a non-empty string"):
        ops.record(bad, 1)


def test_invalid_record_is_rejected_even_when_inactive():
    with pytest.raises(ValueError):
        ops.record("x", -1)


def test_child_costs_roll_up_into_all_ancestors():
    root = ops.Ledger()
    mid = root.child("outer")
    leaf = mid.child("inner")
    with root:
        ops.record("a", 1)
        with mid:
            ops.record("b", 10)
            with leaf:
                ops.record("c", 100, sqrts=2)

    assert dict(leaf.long_ops) == {"c": 100}
    assert dict(mid.long_ops) == {"b": 10, "c": 100}
    assert dict(root.long_ops) == {"a": 1, "b": 10, "c": 100}
    assert (leaf.total, mid.total, root.total) == (100, 110, 111)
    assert (leaf.total_sqrts, mid.total_sqrts, root.total_sqrts) == (2, 2, 2)
    assert dict(root.calls) == {"a": 1, "b": 1, "c": 1}


def test_sibling_ledgers_are_isolated():
    root = ops.Ledger()
    first = root.child("first")
    second = root.child("second")
    with root:
        with first:
            ops.record("x", 3)
        with second:
            ops.record("y", 4)
        with first:
            ops.record("x", 5)

    assert dict(first.long_ops) == {"x": 8}
    assert dict(second.long_ops) == {"y": 4}
    assert dict(root.long_ops) == {"x": 8, "y": 4}


def test_rollup_follows_parent_links_even_when_parent_is_inactive():
    root = ops.Ledger()
    child = root.child("inner")
    with child:
        ops.record("x", 2)
    assert root.total == 2


def test_cannot_activate_unrelated_ledger_inside_active_one():
    outer = ops.Ledger("outer")
    stray = ops.Ledger("stray")
    sibling = outer.child("a")
    with outer:
        with pytest.raises(RuntimeError, match="not a descendant"):
            stray.__enter__()
        with sibling, pytest.raises(RuntimeError, match="not a descendant"):
            outer.child("b").__enter__()
        assert ops.current_ledger() is outer


def test_reentering_the_same_ledger_counts_once():
    ledger = ops.Ledger()
    with ledger:
        with ledger:
            ops.record("x", 1)
        assert ops.current_ledger() is ledger
        ops.record("x", 1)
    assert ledger.total == 2
    assert ops.current_ledger() is None


def test_ledger_is_deactivated_when_body_raises():
    ledger = ops.Ledger()
    with pytest.raises(KeyError), ledger:
        raise KeyError
    assert ops.current_ledger() is None


def test_path_and_parent():
    root = ops.Ledger()
    inner = root.child("newton").child("cg")
    assert inner.path == "root/newton/cg"
    assert inner.parent.parent is root
    assert root.parent is None
    assert inner.is_descendant_of(root)
    assert not root.is_descendant_of(inner)


def test_views_are_read_only():
    ledger = ops.Ledger()
    with ledger:
        ops.record("x", 1)
    with pytest.raises(TypeError):
        ledger.long_ops["x"] = 5


def test_summary_is_a_frozen_snapshot():
    with ops.Ledger() as ledger:
        ops.record("x", 1, sqrts=1)
        snap = ledger.summary()
        ops.record("x", 1)

    assert dict(snap.long_ops) == {"x": 1}
    assert dict(snap.calls) == {"x": 1}
    assert (snap.total, snap.total_sqrts) == (1, 1)
    assert ledger.total == 2
    with pytest.raises(TypeError):
        snap.long_ops["x"] = 0


def test_contexts_do_not_share_the_active_ledger():
    seen = []

    def worker():
        seen.append(ops.current_ledger())

    with ops.Ledger():
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        seen_in_copy = contextvars.copy_context().run(ops.current_ledger)

    assert seen == [None]
    assert seen_in_copy is not None


@pytest.mark.parametrize("bad", ["", 3])
def test_ledger_name_must_be_a_non_empty_string(bad):
    with pytest.raises(ValueError, match="name must be a non-empty string"):
        ops.Ledger(bad)
