"""Exact basis actions and cost of guarded finite permutations."""

from types import SimpleNamespace

import numpy as np
import pytest
from pytket.circuit import Circuit, OpType, QControlBox, ToffoliBox, ToffoliBoxSynthStrat

from backends.materialize import apply_swaps, swaps_for_perm
from compile.cutgraph import compile_cutgraph
from compile.guarded_basis import emit_guarded_commands
from compile.rewrite_cost import CircuitCost
from compile.to_pytket import compile
from core.perm import WirePerm
from lang.terms import (
    DatatypeControl, DistR, GlobalPhase, H, Id, LetPair, Pair, PlusMap, Seq,
    TagPerm, TenTerm, TwistTen, UndistL, Var,
)
from lang.types import Q, Ten, Unit, build_plus_tree


QUBIT = Q()
H_MATRIX = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.0)


def _tag(size):
    return build_plus_tree([Unit()] * size)


def _matrix(n, permutation):
    """Direct array indexing pins both permutation direction and padding."""
    physical = list(permutation) + list(range(len(permutation), 2 ** n))
    return np.eye(2 ** n)[:, physical]


def _blocks(*blocks):
    width = len(blocks[0])
    result = np.zeros((len(blocks) * width, len(blocks) * width), dtype=complex)
    for i, block in enumerate(blocks):
        start = i * width
        result[start:start + width, start:start + width] = block
    return result


def _routed_matrix(compiled):
    circuit = compiled.circuit.copy()
    apply_swaps(circuit, swaps_for_perm(compiled.perm))
    return circuit.get_unitary()


def _has_opaque_guarded_permutation(circuit):
    for command in circuit.get_commands():
        op = command.op
        if op.type == OpType.QControlBox:
            while op.type == OpType.QControlBox:
                op = op.get_op()
            if op.type == OpType.ToffoliBox:
                return True
    return False


@pytest.mark.parametrize("materialize", [False, True])
def test_exact_tag_cycles_and_padded_payload(materialize):
    tags, payload = _tag(3), _tag(5)
    first, second = (2, 1, 4, 3, 0), (0, 4, 1, 3, 2)
    term = DatatypeControl("D3", 3, tags, payload, (
        TagPerm(first, payload), TagPerm(second, payload), Id(payload),
    ))
    compiled = compile(term, materialize=materialize)
    expected = _blocks(_matrix(3, first), _matrix(3, second), np.eye(8), np.eye(8))
    np.testing.assert_allclose(_routed_matrix(compiled), expected, atol=1e-12, rtol=0)
    assert not _has_opaque_guarded_permutation(compiled.circuit)


@pytest.mark.parametrize("materialize", [False, True])
def test_nested_guards_beside_live_spectator_before_a_tensor_twist(materialize):
    outer, inner, payload = _tag(3), _tag(3), _tag(5)
    swap = (1, 0, 2, 3, 4)
    inner_term = DatatypeControl("inner", 3, inner, payload, (
        Id(payload), TagPerm(swap, payload), Id(payload),
    ))
    content = Ten(inner, payload)
    selected = DatatypeControl("outer", 3, outer, content, (
        Id(content), Id(content), inner_term,
    ))
    region = Ten(outer, content)
    term = Seq(TenTerm(H(0, QUBIT), selected), TwistTen(QUBIT, region))
    expected_inner = _blocks(np.eye(8), _matrix(3, swap), np.eye(8), np.eye(8))
    expected_selected = _blocks(np.eye(32), np.eye(32), expected_inner, np.eye(32))
    width = len(expected_selected)
    move_spectator_last = np.eye(2 * width)[:, [
        2 * (column % width) + column // width for column in range(2 * width)
    ]]
    expected = move_spectator_last @ np.kron(H_MATRIX, expected_selected)
    compiled = compile(term, materialize=materialize)
    np.testing.assert_allclose(_routed_matrix(compiled), expected, atol=1e-12, rtol=0)
    assert not _has_opaque_guarded_permutation(compiled.circuit)


@pytest.mark.parametrize("materialize", [False, True])
def test_ordinary_fallback_keeps_relative_branch_phase_and_nonbasis_gate(materialize):
    tags = _tag(3)
    a, b = 0.37, -0.24
    term = DatatypeControl("phased", 3, tags, QUBIT, (
        Seq(TagPerm((1, 0), QUBIT), GlobalPhase(a, QUBIT)),
        Seq(H(0, QUBIT), GlobalPhase(b, QUBIT)),
        Id(QUBIT),
    ))
    expected = _blocks(np.exp(1j * a) * _matrix(1, (1, 0)), np.exp(1j * b) * H_MATRIX,
                       np.eye(2), np.eye(2))
    compiled = compile(term, materialize=materialize)
    np.testing.assert_allclose(_routed_matrix(compiled), expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("materialize", [False, True])
def test_cutgraph_uses_the_arm_guard_on_basis_action_and_keeps_phase(materialize):
    tag, payload = _tag(2), _tag(5)
    theta = 0.41
    exchange = (0, 4, 2, 3, 1)
    context = Ten(payload, QUBIT)
    one = Unit()
    arm_type = Ten(context, one)
    value, side = Var("arm_value", payload), Var("arm_side", QUBIT)

    def arm(result):
        return LetPair(
            "arm_context", "unit", context, one, Id(arm_type),
            LetPair(value.name, side.name, payload, QUBIT, Var("arm_context", context),
                    Pair(Var("unit", one), result)),
        )

    head = Pair(Pair(Var("value", payload), Var("side", QUBIT)), Var("tag", tag))
    coherent = Seq(
        head, DistR(context, one, one),
        PlusMap(arm_type, arm_type,
                arm(Pair(Seq(value, TagPerm(exchange, payload)), side)),
                arm(Pair(Seq(value, GlobalPhase(theta, payload)), Seq(side, H(0, QUBIT))))),
        UndistL(one, one, context),
    )
    term = LetPair("tag", "context", tag, context, Id(Ten(tag, context)),
                   LetPair("value", "side", payload, QUBIT, Var("context", context), coherent))
    expected = _blocks(np.kron(_matrix(3, exchange), np.eye(2)),
                       np.exp(1j * theta) * np.kron(np.eye(8), H_MATRIX))
    compiled = compile_cutgraph(term, materialize=materialize)
    np.testing.assert_allclose(_routed_matrix(compiled), expected, atol=1e-12, rtol=0)
    assert not _has_opaque_guarded_permutation(compiled.circuit)


def test_declined_branch_does_not_emit_a_partial_permutation():
    branch = Circuit(2).SWAP(0, 1).X(0).H(1)
    destination = Circuit(3).Z(0)
    snapshot = destination.to_dict()
    assert not emit_guarded_commands(destination, branch.get_commands(),
                                     lambda wire: wire + 1, ((0, False),))
    assert destination.to_dict() == snapshot


def test_noncontiguous_guarded_branch_carries_a_noninvolutive_wire_cycle():
    branch = Circuit(3).SWAP(0, 1).X(1).SWAP(1, 2)
    destination = Circuit(6)
    targets = (3, 1, 5)
    assert emit_guarded_commands(destination, branch.get_commands(),
                                 lambda wire: targets[wire], ((4, False), (0, True)))
    output = []
    for word in range(64):
        bits = [bool(word & (1 << i)) for i in reversed(range(6))]
        if bits[0] and not bits[4]:
            a, b, c = [bits[i] for i in targets]
            bits[3], bits[1], bits[5] = b, c, not a
        output.append(sum(int(bit) << i for i, bit in enumerate(reversed(bits))))
    np.testing.assert_allclose(destination.get_unitary(), _matrix(6, output), atol=1e-12, rtol=0)


def test_guarded_sparse_exchange_reduces_exact_decomposed_cost():
    tags, payload = _tag(3), _tag(5)
    swap = (1, 0, 2, 3, 4)
    term = DatatypeControl("exchange", 3, tags, payload, (
        TagPerm(swap, payload), Id(payload), Id(payload),
    ))
    compiled = compile(term)

    def bits(i):
        return tuple(bool(i & (1 << j)) for j in (2, 1, 0))

    pairs = [(bits(i), bits(swap[i] if i < len(swap) else i)) for i in range(8)]
    old_box = ToffoliBox(pairs, ToffoliBoxSynthStrat.Matching)
    old = Circuit(5)
    old.X(0).X(1)
    old.add_gate(QControlBox(old_box, 2), [0, 1, 2, 3, 4])
    old.X(0).X(1)
    legacy = SimpleNamespace(circuit=old, perm=WirePerm(range(5)))

    expected = _blocks(_matrix(3, swap), np.eye(8), np.eye(8), np.eye(8))
    np.testing.assert_allclose(_routed_matrix(legacy), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(_routed_matrix(compiled), expected, atol=1e-12, rtol=0)
    scorer = CircuitCost()
    assert scorer.score(compiled)[1] < scorer.score(legacy)[1]
