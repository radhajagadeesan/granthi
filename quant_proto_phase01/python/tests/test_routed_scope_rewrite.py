"""Placement fusion preserves the complete phase-sensitive scope operator."""

from itertools import product

import numpy as np
import pytest

from compile.rewrite_cost import circuit_cost
from compile.to_pytket import compile, compile_with_artifacts
from lang.terms import (
    AssocTenL, AssocTenR, DatatypeControl, GlobalPhase, H, Id, Inverse, LetPair,
    Pair, RepresentationScope, Seq, TenTerm, TwistTen, Var,
)
from lang.types import Q, Ten, Unit, build_plus_tree


q = Q()


def _full(result):
    n = result.circuit.n_qubits
    matrix = result.circuit.get_unitary()
    axes = (*result.perm.new_to_old, n)
    return matrix.reshape((2,) * n + (1 << n,)).transpose(axes).reshape(matrix.shape)


def _swap_adjacent(ty, index):
    if index:
        return TenTerm(Id(ty.left), _swap_adjacent(ty.right, index - 1))
    if ty.right == q:
        return TwistTen(q, q)
    rest = ty.right.right
    return Seq(AssocTenR(q, q, rest), TenTerm(TwistTen(q, q), Id(rest)),
               AssocTenL(q, q, rest))


def _focus_payload(ty, index):
    if index == 0:
        return Id(ty)
    swaps = [_swap_adjacent(ty, offset) for offset in reversed(range(index))]
    return swaps[0] if len(swaps) == 1 else Seq(*swaps)


def _selector(size, payload, positions):
    tag = build_plus_tree([Unit()] * size)
    return DatatypeControl("cursor", size, tag, payload,
                           tuple(_focus_payload(payload, pos) for pos in positions))


def _wire_swap(ty, left, right):
    # Build a linear payload permutation independently of the selector pass,
    # using tensor elimination followed by re-pairing.
    bindings = []
    leaves = []

    def destruct(node, value):
        if not isinstance(node, Ten):
            leaves.append(value)
            return
        prefix = f"split{len(bindings)}"
        a, b = Var(prefix + "l", node.left), Var(prefix + "r", node.right)
        bindings.append((a, b, value))
        destruct(node.left, a)
        destruct(node.right, b)

    destruct(ty, Id(ty))
    leaves[left], leaves[right] = leaves[right], leaves[left]
    ordered = iter(leaves)

    def rebuild(node):
        return Pair(rebuild(node.left), rebuild(node.right)) if isinstance(node, Ten) else next(ordered)

    result = rebuild(ty)
    for a, b, value in reversed(bindings):
        result = LetPair(a.name, b.name, a.ty, b.ty, value, result)
    return result


def _exchange_oracle(tag_bits, payload_bits, chosen):
    width = tag_bits + payload_bits
    columns = []
    for bits in product((0, 1), repeat=width):
        tag = sum(bit << (tag_bits - 1 - i) for i, bit in enumerate(bits[:tag_bits]))
        a, b = tag_bits + chosen[tag], width - 1
        output = list(bits)
        output[a], output[b] = output[b], output[a]
        columns.append(sum(bit << i for i, bit in enumerate(reversed(output))))
    return np.eye(1 << width)[:, columns]


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("explicit_legs", [False, True])
@pytest.mark.parametrize("arity", [3, 4])
def test_scoped_exchange_uses_only_the_original_cell_and_target(materialize, explicit_legs, arity):
    payload = Ten(q, Ten(q, Ten(q, q)))
    select = _selector(arity, payload, tuple(range(arity)))
    state = Ten(Ten(select.dt_rep, payload), q)
    forward = TenTerm(select, Id(q))
    body = _wire_swap(state, 1, 5)
    term = Seq(forward, body, Inverse(forward)) if explicit_legs else RepresentationScope(forward, body)
    result = compile(term, materialize=materialize, rewrite=True)
    before = compile(term, materialize=materialize)
    expected = _exchange_oracle(2, 5, (0, 1, 2, 3 if arity == 4 else 0))
    np.testing.assert_allclose(_full(before), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(_full(result), expected, atol=1e-12, rtol=0)
    assert result.circuit.n_qubits == before.circuit.n_qubits == 7
    assert circuit_cost(result) < circuit_cost(before)


@pytest.mark.parametrize("materialize", [False, True])
def test_scope_keeps_body_on_unused_tag_and_keeps_its_phase(materialize):
    payload = Ten(q, q)
    forward = _selector(3, payload, (0, 1, 0))
    body = TenTerm(Id(forward.dt_rep), Seq(TenTerm(H(0, q), Id(q)), GlobalPhase(0.37, payload)))
    scoped = RepresentationScope(forward, body)
    observed = _full(compile(scoped, materialize=materialize, rewrite=True))
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    h_left = np.exp(0.37j) * np.kron(h, np.eye(2))
    h_right = np.exp(0.37j) * np.kron(np.eye(2), h)
    expected = np.zeros((16, 16), dtype=complex)
    for tag, block in enumerate((h_left, h_right, h_left, h_left)):
        start = tag * 4
        expected[start:start + 4, start:start + 4] = block
    np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("materialize", [False, True])
def test_guard_sharing_preserves_a_rotation_and_unused_codes(materialize):
    payload = Ten(q, Ten(q, q))
    selected = _selector(6, payload, (0, 0, 1, 0, 1, 2))
    before = compile(selected, materialize=materialize)
    after = compile(selected, materialize=materialize, rewrite=True)
    expected = np.zeros((64, 64), dtype=complex)
    for word in range(64):
        tag, packed = divmod(word, 8)
        position = (0, 0, 1, 0, 1, 2, 0, 0)[tag]
        bits = [(packed >> shift) & 1 for shift in (2, 1, 0)]
        bits.insert(0, bits.pop(position))
        output = 8 * tag + 4 * bits[0] + 2 * bits[1] + bits[2]
        expected[output, word] = 1
    np.testing.assert_allclose(_full(before), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(_full(after), expected, atol=1e-12, rtol=0)
    assert after.circuit.n_qubits == before.circuit.n_qubits == 6
    assert circuit_cost(after) < circuit_cost(before)

@pytest.mark.parametrize("materialize", [False, True])
def test_shared_guards_use_the_placed_tag_and_keep_the_emitted_artifacts(materialize):
    payload = Ten(q, Ten(q, q))
    selector = _selector(6, payload, (0, 0, 1, 0, 1, 2))
    region = Ten(selector.dt_rep, payload)
    # Moving the spectator through the tag makes the selector start at
    # logical wire zero while its physical tag wires start at one.
    term = Seq(TwistTen(q, region), TenTerm(selector, H(0, q)))
    original = compile(term, materialize=materialize)
    optimized = compile(term, materialize=materialize, rewrite=True)
    with_evidence, artifacts = compile_with_artifacts(term, materialize=materialize, rewrite=True)
    np.testing.assert_allclose(_full(optimized), _full(original), atol=1e-12, rtol=0)
    np.testing.assert_allclose(_full(with_evidence), _full(optimized), atol=1e-12, rtol=0)
    assert artifacts
    assert circuit_cost(with_evidence) == circuit_cost(optimized) < circuit_cost(original)
