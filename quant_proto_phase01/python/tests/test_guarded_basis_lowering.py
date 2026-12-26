"""Exact basis actions and cost of guarded finite permutations."""

from types import SimpleNamespace

import numpy as np
import pytest
from pytket.circuit import Circuit, OpType, QControlBox, ToffoliBox, ToffoliBoxSynthStrat

from backends.materialize import apply_swaps, swaps_for_perm
from compile.caseplan import certify_case
from compile.cutgraph import compile_cutgraph
from compile.guarded_basis import emit_guarded_commands
from compile.rewrite_cost import CircuitCost
from compile.routed_scopes import structural_case_route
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


def _wire_case(phase=None):
    one, tag = Unit(), _tag(2)
    inputs = Ten(Ten(QUBIT, QUBIT), QUBIT)
    output = Ten(QUBIT, Ten(QUBIT, QUBIT))
    packed = Ten(inputs, one)
    a, b, c = [Var(name, QUBIT) for name in ("a", "b", "c")]

    def arm(swap):
        left, right = (b, a) if swap else (a, b)
        result = Pair(c, Pair(left, right))
        if swap and phase is not None:
            result = Seq(result, GlobalPhase(phase, output))
        return LetPair(
            "ctx", "unit", inputs, one, Id(packed),
            LetPair("ab", c.name, inputs.left, QUBIT, Var("ctx", inputs),
                    LetPair(a.name, b.name, QUBIT, QUBIT, Var("ab", inputs.left),
                            Pair(Var("unit", one), result))),
        )

    return Seq(
        TwistTen(tag, inputs),
        Seq(DistR(inputs, one, one),
            Seq(PlusMap(packed, packed, arm(False), arm(True)), UndistL(one, one, output))),
    )


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("phase", [None, 0.37])
def test_forwarding_case_routes_typed_permutations_and_preserves_phase(materialize, phase):
    term = _wire_case(phase)
    plan = certify_case(term, preserve_head=True)
    assert plan is not None and plan.ctx_ty != plan.c_ty
    assert (structural_case_route(plan) is not None) == (phase is None)

    expected = np.zeros((16, 16), dtype=complex)
    for word in range(16):
        tag, a, b, c = ((word >> i) & 1 for i in (3, 2, 1, 0))
        first, second = (b, a) if tag else (a, b)
        destination = (tag << 3) | (c << 2) | (first << 1) | second
        expected[destination, word] = np.exp(1j * phase) if tag and phase is not None else 1

    original = compile(term, materialize=materialize)
    rewritten = compile(term, materialize=materialize, rewrite=True)
    for compiled in (original, rewritten):
        np.testing.assert_allclose(_routed_matrix(compiled), expected, atol=1e-12, rtol=0)
    if phase is None:
        cost = CircuitCost()
        # Both routes now reach a single native Fredkin at emission.
        for result in (original, rewritten):
            assert result.circuit.n_gates_of_type(OpType.CSWAP) == 1
        assert cost.score(rewritten)[1] <= cost.score(original)[1]


def test_padded_case_context_keeps_existing_lowering():
    one, tag, context = Unit(), _tag(2), _tag(3)
    packed = Ten(context, one)
    arm = LetPair("ctx", "unit", context, one, Id(packed),
                  Pair(Var("unit", one), Var("ctx", context)))
    term = Seq(Id(Ten(context, tag)),
               Seq(DistR(context, one, one),
                   Seq(PlusMap(packed, packed, arm, arm), UndistL(one, one, context))))
    plan = certify_case(term, preserve_head=True)
    assert plan is not None and all(branch.forwards_payload for branch in plan.arms)
    assert structural_case_route(plan) is None


@pytest.mark.parametrize("materialize", [False, True])
def test_closed_selector_lowers_xor_table_to_bit_controls(materialize):
    tag = _tag(4)
    masks = tuple(tuple(word ^ address for word in range(4)) for address in range(4))
    term = DatatypeControl("xor", 4, tag, tag, tuple(TagPerm(mask, tag) for mask in masks))
    expected = _blocks(*(_matrix(2, mask) for mask in masks))
    compiled = compile(term, materialize=materialize, rewrite=True)
    np.testing.assert_allclose(_routed_matrix(compiled), expected, atol=1e-12, rtol=0)
    assert compiled.circuit.n_gates == compiled.circuit.n_gates_of_type(OpType.CX) == 2


@pytest.mark.parametrize("materialize", [False, True])
def test_selector_xor_preserves_padding_and_sector_phase(materialize):
    tag, payload = _tag(3), _tag(4)
    low_flip = (1, 0, 3, 2)
    phase = 0.37
    term = DatatypeControl("phase xor", 3, tag, payload, (
        TagPerm(low_flip, payload), Id(payload),
        Seq(TagPerm(low_flip, payload), GlobalPhase(phase, payload)),
    ))
    flip = _matrix(2, low_flip)
    expected = _blocks(flip, np.eye(4), np.exp(1j * phase) * flip, np.eye(4))
    compiled = compile(term, materialize=materialize, rewrite=True)
    np.testing.assert_allclose(_routed_matrix(compiled), expected, atol=1e-12, rtol=0)


def test_guarded_permutation_with_fixed_unused_payload_is_not_an_xor():
    selector, padded = _tag(2), _tag(3)
    swap = (1, 0, 2)
    term = DatatypeControl("padded payload", 2, selector, padded, (TagPerm(swap, padded), Id(padded)))
    expected = _blocks(_matrix(2, swap), np.eye(4))
    compiled = compile(term, rewrite=True)
    np.testing.assert_allclose(_routed_matrix(compiled), expected, atol=1e-12, rtol=0)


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
