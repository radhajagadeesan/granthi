"""Phase-exact checks for a guarded affine basis change and its restoration."""

import numpy as np
import pytest
from pytket.circuit import Circuit, Op, OpType, QControlBox

from backends.materialize import apply_swaps, swaps_for_perm
from compile.guarded_affine_phase import emit_guarded_affine_phase
from compile.rewrite_cost import CircuitCost
from compile.to_pytket import compile
from lang.terms import CX, DatatypeControl, GlobalPhase, H, Id, RepresentationScope, Seq, X
from lang.types import Q, Ten, Unit, build_plus_tree


def _equality_scope():
    word = Ten(Q(), Q())
    payload = Ten(word, word)
    enter = Seq(CX(0, 2, payload), CX(1, 3, payload))
    action = Seq(X(2, payload), X(3, payload), H(3, payload),
                 CX(2, 3, payload), X(2, payload), H(3, payload), X(3, payload))
    return payload, RepresentationScope(enter, action)


@pytest.mark.parametrize("materialize", [False, True])
def test_nested_phase_keeps_padding_and_relative_scalar(materialize):
    payload, equality = _equality_scope()
    inner_tag = build_plus_tree([Unit()] * 2)
    inner = DatatypeControl("inner", 2, inner_tag, payload, (Id(payload), equality))
    content = Ten(inner_tag, payload)
    outer_tag = build_plus_tree([Unit()] * 3)
    theta = 0.37
    term = DatatypeControl("outer", 3, outer_tag, content,
                           (Seq(inner, GlobalPhase(theta, content)), Id(content), Id(content)))
    expected = np.ones(128, dtype=complex)
    for word in range(32):
        matched = (word >> 4) == 1 and ((word >> 2) & 3) == (word & 3)
        expected[word] = np.exp(1j * theta) * (-1 if matched else 1)

    score = CircuitCost()
    results = [compile(term, materialize=materialize, rewrite=flag) for flag in (False, True)]
    assert score.score(results[1])[1] < score.score(results[0])[1]
    for result in results:
        circuit = result.circuit.copy()
        apply_swaps(circuit, swaps_for_perm(result.perm))
        np.testing.assert_allclose(circuit.get_unitary(), np.diag(expected), atol=1e-12, rtol=0)


def test_hoists_affine_not_branch_phase_under_signed_scattered_guards():
    local = Circuit(4)
    stencil = QControlBox(Op.create(OpType.X), 1, (False,))
    sign = QControlBox(Op.create(OpType.S), 1, (False,))
    local.add_qcontrolbox(stencil, [0, 2])
    local.add_qcontrolbox(sign, [0, 2])
    local.add_qcontrolbox(stencil, [0, 2])
    whole = Circuit(5)
    placement = (2, 0, 3, 4)
    assert emit_guarded_affine_phase(whole, local.get_commands(), placement.__getitem__, ((1, False),))
    diagonal = np.ones(32, dtype=complex)
    for word in range(32):
        guard, inner, data = ((word >> (4 - wire)) & 1 for wire in (1, 2, 3))
        if not guard and not inner and not data:
            diagonal[word] = 1j
    np.testing.assert_allclose(whole.get_unitary(), np.diag(diagonal), atol=1e-12, rtol=0)


@pytest.mark.parametrize("branch", [Circuit(2).CX(0, 1).Z(1), Circuit(2).H(0).CX(0, 1).H(0)])
def test_declines_nonreturning_maps_and_basis_changes_on_a_control(branch):
    circuit = Circuit(3)
    assert not emit_guarded_affine_phase(circuit, branch.get_commands(), lambda wire: wire + 1, ((0, True),))
    assert circuit.n_gates == 0


def test_declines_guard_aliased_with_the_placement():
    branch = Circuit(2).CX(0, 1).Z(1).CX(0, 1)
    circuit = Circuit(2)
    assert not emit_guarded_affine_phase(circuit, branch.get_commands(), int, ((1, True),))
    assert circuit.n_gates == 0
