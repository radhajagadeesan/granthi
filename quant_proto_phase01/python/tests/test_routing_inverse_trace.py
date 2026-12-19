"""Explicit restores are certified modulo independent selector exchanges."""

from dataclasses import replace

import numpy as np
import pytest

from compile import routed_scopes as routes
from compile.to_pytket import compile
from lang.terms import CZ, GlobalPhase, Id, Inverse, RepresentationScope, Seq, TenTerm
from lang.types import Q, Ten
from tests.test_binary_focus_routing import _tensor
from tests.test_product_routed_scope import _regroup, _sealed_scope, _tensor_terms
from tests.test_routed_scope_rewrite import _full, _selector, _swap_adjacent


def _round_trip():
    # Two overlapping moves within one row, independently routed alongside
    # another row. Restore reverses each row but retains their tensor order.
    q = Q()
    cells = Ten(q, q)
    row = Ten(q, cells)
    second = _selector(2, row, (0, 1))
    first = replace(second, branches=(Id(row), _swap_adjacent(row, 1)))
    other = _selector(2, cells, (0, 1))
    bit = second.dt_rep
    dom = Ten(Ten(bit, row), Ten(bit, cells))
    context = _tensor([bit, q, q, bit, q])
    focused = Ten(cells, context)
    gather = _regroup(dom, focused, (1, 5, 0, 2, 3, 4, 6))
    scatter = _regroup(focused, dom, (2, 0, 3, 4, 5, 1, 6))
    expose = Seq(TenTerm(Seq(first, second), other), gather)
    restore = Seq(scatter, TenTerm(Seq(second, first), other))
    wrong = Seq(scatter, TenTerm(Seq(first, second), other))
    return dom, cells, context, expose, restore, wrong


def test_inverse_of_product_retains_typed_scope_and_every_sector():
    dom, cells, context, expose, restore, wrong = _round_trip()
    def scope(back):
        return _sealed_scope(dom, cells, context, expose, CZ(0, 1, cells), back)

    explicit = scope(restore)
    certified = routes.rewrite_routed_scope(explicit)
    assert isinstance(certified, RepresentationScope)
    # Selecting on each control brings either the first or the last cell
    # to CZ. Check its sign and restoration on every column.
    words = np.arange(128)
    first = np.where(words & 64, words & 8, words & 32)
    second = np.where(words & 4, words & 1, words & 2)
    expected = np.diag(np.where((first != 0) & (second != 0), -1, 1))
    np.testing.assert_allclose(_full(compile(certified, rewrite=False)), expected, atol=1e-10)
    bad = scope(wrong)
    assert routes.rewrite_routed_scope(bad) == bad


def _verify(expose, restore, dom):
    reference, factors = routes._routing_trace(expose, dom, dom, {})
    routes._check_trace_restore(reference, factors, restore, dom, dom, {})


def test_many_independent_addresses_do_not_require_a_joint_table(monkeypatch):
    def unexpected_table(*_):
        pytest.fail("inverse matching enumerated joint sectors")

    monkeypatch.setattr(routes, "_trace_charts", unexpected_table)
    # The last legal branch is a three-cycle, whose inverse differs. The
    # unused fourth address is padded by identity on both sides.
    payload = _tensor([Q()] * 3)
    factor = _selector(3, payload, (0, 1, 2))
    undo = replace(factor, branches=tuple(Inverse(b) for b in factor.branches))
    dom = _tensor([Ten(factor.dt_rep, payload)] * 16)
    expose = _tensor_terms([factor] * 16)
    _verify(expose, _tensor_terms([undo] * 16), dom)
    with pytest.raises(routes._NotRouting):
        _verify(expose, _tensor_terms([undo] * 15 + [factor]), dom)


def test_shared_control_only_orders_movements_that_touch():
    payload = _tensor([Q()] * 4)
    left = _selector(2, payload, (0, 1))
    right = replace(left, branches=(Id(payload), _swap_adjacent(payload, 2)))
    middle = replace(left, branches=(Id(payload), _swap_adjacent(payload, 1)))
    dom = Ten(left.dt_rep, payload)
    # These use the same typed payload and control but exchange disjoint wires.
    expose = Seq(left, right, middle)
    _verify(expose, Seq(middle, left, right), dom)
    for wrong in (Seq(left, middle, right), Seq(middle, left, left),
                  Seq(middle, left, replace(right, branches=right.branches[::-1])),
                  Seq(middle, left, replace(right, branches=(GlobalPhase(0.25, payload),
                                                             right.branches[1])))):
        with pytest.raises(routes._NotRouting):
            _verify(expose, wrong, dom)
