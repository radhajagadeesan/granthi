"""A lambda VALUE placed as a pair component beside live data.

The value's carrier `[dom | cod]` is fresh wire: the parameter is bound to
the lines at the argument slot and the body's gates act on them. When a
sibling's data sits at that slot (`(x, (λt. X t, y))`: `y` is laid out
before the value is drawn), the emitter must move it aside first and
record the value's ingress on the cleared carrier, not on the slot's entry
contents; before the fix these programs were refused (`route par^-: wire
placed twice`) or, with the slot unchecked, would have drawn the body's
gate on the sibling's wire.

Oracle: the same pair with the value LAST, which never shares a slot and
compiled before the fix, followed by the output-position permutation that
moves the value's carrier to the requested position. Two programs, one
with the gate on the value's input line and the data on another wire, so
a gate landing on the wrong wire or a carrier drawn on the data wire shows
as a different operator.
"""

import numpy as np
import pytest

from compile.to_pytket import compile
from lang.terms import CX, Arrow, Lam, Pair, Seq, Var, X
from lang.types import Q, Ten, width
from test_continuation_lowering import (
    ATOL, MODES, _data_program, full, perm_matrix,
)
from typing_.check import type_of

q = Q()
qq = Ten(q, q)


def _reposition(program, component_widths, order):
    """Output-position permutation of a closed data program's result: the
    root carrier lays the inputs first, then the result components in
    order; `order` lists, for each result position of the ACTUAL program,
    the index of the oracle's component that sits there."""
    _unit, arrow = type_of(program)       # a closed program: I -> (In -o Out)
    n_in = width(arrow.dom)
    starts, pos = [], n_in
    for w in component_widths:
        starts.append(pos)
        pos += w
    new_to_old = list(range(n_in))
    for i in order:
        new_to_old.extend(range(starts[i], starts[i] + component_widths[i]))
    return perm_matrix(new_to_old)


def _same_up_to_reorder(actual, oracle, widths, order, materialize):
    a = compile(actual, materialize=materialize)
    o = compile(oracle, materialize=materialize)
    assert a.circuit.n_qubits == o.circuit.n_qubits
    P = _reposition(oracle, widths, order)
    np.testing.assert_allclose(full(a), P @ full(o), atol=ATOL, rtol=0)


@pytest.mark.parametrize("materialize", MODES)
def test_closed_lambda_value_before_a_sibling(materialize):
    lam = Lam("t", q, q, Seq(Var("t", q), X(0, q)))
    actual = _data_program(["x", "y"], [q, q],
                           Pair(Var("x", q), Pair(lam, Var("y", q))))
    oracle = _data_program(["x", "y"], [q, q],
                           Pair(Var("x", q), Pair(Var("y", q), lam)))
    # oracle components: x, y, lam  ->  actual: x, lam, y
    _same_up_to_reorder(actual, oracle, [1, 1, 2], [0, 2, 1], materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_closed_lambda_value_first(materialize):
    lam = Lam("t", q, q, Seq(Var("t", q), X(0, q)))
    actual = _data_program(["x", "y"], [q, q],
                           Pair(lam, Pair(Var("x", q), Var("y", q))))
    oracle = _data_program(["x", "y"], [q, q],
                           Pair(Pair(Var("x", q), Var("y", q)), lam))
    # oracle components: x, y, lam  ->  actual: lam, x, y
    _same_up_to_reorder(actual, oracle, [1, 1, 2], [2, 0, 1], materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_open_lambda_value_in_the_middle(materialize):
    # the value closes over y: its context enters on y's own wire, and the
    # sibling z keeps its data
    lam = Lam("t", q, qq, Seq(Pair(Var("y", q), Var("t", q)), CX(0, 1, qq)))
    actual = _data_program(["x", "y", "z"], [q, q, q],
                           Pair(Var("x", q), Pair(lam, Var("z", q))))
    oracle = _data_program(["x", "y", "z"], [q, q, q],
                           Pair(Var("x", q), Pair(Var("z", q), lam)))
    # oracle components: x, z, lam  ->  actual: x, lam, z
    _same_up_to_reorder(actual, oracle, [1, 1, 3], [0, 2, 1], materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_open_lambda_value_first(materialize):
    lam = Lam("t", q, qq, Seq(Pair(Var("y", q), Var("t", q)), CX(0, 1, qq)))
    actual = _data_program(["y", "z", "w"], [q, q, q],
                           Pair(lam, Pair(Var("z", q), Var("w", q))))
    oracle = _data_program(["y", "z", "w"], [q, q, q],
                           Pair(Pair(Var("z", q), Var("w", q)), lam))
    # oracle components: z, w, lam  ->  actual: lam, z, w
    _same_up_to_reorder(actual, oracle, [1, 1, 3], [2, 0, 1], materialize)


def test_the_value_last_form_is_the_pre_fix_baseline():
    # the oracle shape itself: a lambda value as the LAST component shares
    # no slot and compiles in both trees; the matrix is the ordinary one
    lam = Lam("t", q, q, Seq(Var("t", q), X(0, q)))
    r = compile(_data_program(["x"], [q], Pair(Var("x", q), lam)))
    # the root carrier: the input beside the result
    assert r.circuit.n_qubits == width(q) + width(Ten(q, Arrow(q, q)))
    assert [c.op.get_name() for c in r.circuit.get_commands()
            if c.op.get_name() != "SWAP"] == ["X"]
