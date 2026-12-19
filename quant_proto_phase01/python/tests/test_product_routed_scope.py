"""Exercise independent routing factors through a joint typed action."""

from itertools import accumulate

import numpy as np
import pytest

from compile.to_pytket import compile
from lang.terms import (
    Apply, CX, CZ, DatatypeControl, GlobalPhase, H, Id, Inverse, Lam, LetPair,
    Pair, RepresentationScope, S, Seq, TenTerm, TwistTen, Var, X,
)
from lang.types import Arrow, Q, Ten, width
from typing_.check import type_of
from tests.test_binary_focus_routing import _monomial_columns, _native_counts, _routed, _tensor
from tests.test_routed_scope_rewrite import _full, _selector


_Q = Q()


def _leaves(ty):
    return (*_leaves(ty.left), *_leaves(ty.right)) if isinstance(ty, Ten) else (ty,)


def _tensor_terms(terms):
    result = terms[-1]
    for term in reversed(terms[:-1]):
        result = TenTerm(term, result)
    return result


def _regroup(dom, cod, order):
    """Re-pair typed values exactly as split and return do at Source level."""
    bindings = []

    def split(value):
        if not isinstance(value.ty, Ten):
            return (value,)
        stem = f"split{len(bindings)}"
        left, right = Var(stem + "l", value.ty.left), Var(stem + "r", value.ty.right)
        bindings.append((left, right, value))
        return (*split(left), *split(right))

    root = Var("indexed_rows", dom)
    leaves = split(root)
    ordered = iter(leaves[i] for i in order)

    def rebuild(ty):
        return Pair(rebuild(ty.left), rebuild(ty.right)) if isinstance(ty, Ten) else next(ordered)

    body = rebuild(cod)
    for left, right, value in reversed(bindings):
        body = LetPair(left.name, right.name, left.ty, right.ty, value, body)
    return Apply(Lam(root.name, dom, cod, body), Id(dom))


def _views(positions):
    sizes = tuple(map(len, positions))
    payloads = tuple(_tensor([_Q] * size) for size in sizes)
    selectors = tuple(_selector(size, payload, chosen)
                      for size, payload, chosen in zip(sizes, payloads, positions, strict=True))
    dom = _tensor([Ten(selector.dt_rep, selector.a_ty) for selector in selectors])
    leaves = _leaves(dom)
    selected = tuple(accumulate((1, *(size + 1 for size in sizes[:-1]))))
    rest = tuple(i for i in range(len(leaves)) if i not in selected)
    order = selected + rest
    inverse_order = tuple(order.index(i) for i in range(len(order)))
    parts = _tensor([_Q] * len(sizes)), _tensor([leaves[i] for i in rest])
    cod = Ten(*parts)
    gather = _regroup(dom, cod, order)
    scatter = _regroup(cod, dom, inverse_order)
    undo_selectors = tuple(DatatypeControl(selector.name, selector.arity, selector.dt_rep,
                                           selector.a_ty, tuple(Inverse(b) for b in selector.branches))
                           for selector in selectors)
    forward = Seq(_tensor_terms(selectors), gather)
    backward = Seq(scatter, _tensor_terms(undo_selectors))
    return dom, parts, forward, backward


def _sealed_scope(dom, cells, context, forward, action, backward):
    """Build the closed, linearly applied shape emitted by Batch_view.through."""
    focused = Ten(cells, context)
    expose = Var("expose", Arrow(dom, focused))
    restore = Var("restore", Arrow(focused, dom))
    update = Var("update", Arrow(cells, cells))
    given = Var("given", dom)
    selected, saved = Var("selected", cells), Var("saved", context)
    body = LetPair(selected.name, saved.name, cells, context, Apply(expose, given),
                   Apply(restore, Pair(Apply(update, selected), saved)))
    scope = Lam(given.name, dom, dom, body)
    cod = Arrow(dom, dom)
    bindings = ((expose, forward), (restore, backward), (update, action))
    for binding, _ in reversed(bindings):
        scope = Lam(binding.name, binding.ty, cod, scope)
        cod = Arrow(binding.ty, cod)
    for _, operation in bindings:
        source, target = type_of(operation)
        parameter = Var("op_input", source)
        scope = Apply(scope, Lam(parameter.name, source, target, Seq(parameter, operation)))
    return Apply(scope, Id(dom))


def _masks(positions):
    sizes = tuple(map(len, positions))
    tag_widths = tuple((size - 1).bit_length() for size in sizes)
    spans = tuple(size + tag for size, tag in zip(sizes, tag_widths, strict=True))
    words = np.arange(1 << sum(spans))
    masks = []
    for index, (size, chosen, tag) in enumerate(zip(sizes, positions, tag_widths, strict=True)):
        after = sum(spans[index + 1:])
        address = (words >> (after + size)) & ((1 << tag) - 1)
        selected = np.pad(chosen, (0, (1 << tag) - size))
        masks.append(1 << (after + size - 1 - selected[address]))
    return words, masks


@pytest.mark.parametrize("materialize", (False, True))
@pytest.mark.parametrize("positions,action,counts", [
    (((0, 1), (0, 1, 2, 3)), "swap", (67, 72)),
    (((0, 1, 2, 3), (0, 1, 2, 3)), "phase", (97, 110)),
    (((1, 0), (0, 1, 2, 3), (0, 1)), "chain", (82, 94)),
    (((0, 1, 2), (0, 1, 2)), "phase", (69, 82)),
    (((0, 1, 2), (0, 1, 2)), "swap", (71, 80)),
])
def test_product_routing_keeps_the_full_operator_at_factorized_cost(materialize, positions, action, counts):
    dom, (cells, context), forward, backward = _views(positions)
    words, masks = _masks(positions)
    values = [(words & mask) != 0 for mask in masks]
    if action == "swap":
        changed = values[0] ^ values[1]
        expected = words ^ ((masks[0] | masks[1]) * changed)
        phases = np.ones(len(words))
        scope = RepresentationScope(forward, TenTerm(TwistTen(_Q, _Q), Id(context)))
    else:
        expected = words
        negative = values[0] & values[1]
        local = CZ(0, 1, cells)
        if action == "chain":
            negative ^= values[1] & values[2]
            local = Seq(local, CZ(1, 2, cells))
        phases = np.exp(0.37j) * (1 - 2 * negative)
        scope = RepresentationScope(forward, TenTerm(Seq(local, GlobalPhase(0.37, cells)), Id(context)))
    circuit = _routed(compile(scope, materialize=materialize, rewrite=True))
    assert circuit.n_qubits == width(dom)
    observed, amplitude = _monomial_columns(circuit)
    np.testing.assert_array_equal(observed, expected)
    np.testing.assert_allclose(amplitude, phases, atol=1e-12, rtol=0)
    assert _native_counts(circuit) == counts


@pytest.mark.parametrize("materialize", (False, True))
@pytest.mark.parametrize("positions", ((0, 1, 2), (1, 2, 0), tuple(range(5)), tuple(range(7))))
def test_routing_a_padded_selector_after_live_data(materialize, positions):
    size = len(positions)
    payload = _tensor([_Q] * size)
    selector = _selector(size, payload, positions)
    tag = selector.dt_rep
    dom = Ten(_Q, Ten(tag, payload))
    rest = _tensor([_Q] * (size - 1))
    local = Seq(S(0, _Q), GlobalPhase(0.23, _Q))
    action = TenTerm(Id(_Q), TenTerm(Id(tag), TenTerm(local, Id(rest))))
    scope = RepresentationScope(TenTerm(Id(_Q), selector), action)
    circuit = _routed(compile(scope, materialize=materialize, rewrite=True))
    assert circuit.n_qubits == width(dom)
    words = np.arange(1 << width(dom))
    address = (words >> size) & ((1 << width(tag)) - 1)
    indexed = np.pad(positions, (0, (1 << width(tag)) - size))[address]
    one = (words & (1 << (size - 1 - indexed))) != 0
    observed, phases = _monomial_columns(circuit)
    np.testing.assert_array_equal(observed, words)
    np.testing.assert_allclose(phases, np.exp(0.23j) * np.where(one, 1j, 1), atol=1e-12, rtol=0)
    assert _native_counts(circuit)[0] <= 16 * (size - 1) + 20


@pytest.mark.parametrize("materialize", (False, True))
def test_joint_action_can_mix_amplitudes_across_distinct_focus_factors(materialize):
    positions = (tuple(range(2)), tuple(range(4)))
    dom, (cells, context), forward, backward = _views(positions)
    local = Seq(H(0, cells), CX(0, 1, cells), GlobalPhase(0.23, cells))
    scope = _sealed_scope(dom, cells, context, forward, local, backward)
    optimized = compile(scope, materialize=materialize, rewrite=True)
    words, (left, right) = _masks(positions)
    left_bit = (words & left) != 0
    positive = words & ~left
    negative = positive ^ left ^ right
    expected = np.zeros((len(words), len(words)), dtype=complex)
    amplitude = np.exp(0.23j) / np.sqrt(2)
    expected[positive, words] = amplitude
    expected[negative, words] = amplitude * (1 - 2 * left_bit)
    np.testing.assert_allclose(_full(optimized), expected, atol=1e-12, rtol=0)
    assert _native_counts(_routed(optimized)) == (65, 73)


@pytest.mark.parametrize("materialize", (False, True))
@pytest.mark.parametrize("guard", ("address changes", "restore differs", "duplicate selected cell"))
def test_product_routing_preserves_nonlocal_scope_behaviour(materialize, guard):
    right = (0, 1, 2, 2) if guard == "duplicate selected cell" else (0, 1, 2, 3)
    dom, (cells, context), forward, backward = _views(((0, 1), right))
    body = TenTerm(CZ(0, 1, cells), Id(context))
    if guard == "address changes":
        body = Seq(body, TenTerm(Id(cells), X(0, context)))
    elif guard == "restore differs":
        # Reverse a different address placement for exactly two sectors.
        _, _, _, backward = _views(((0, 1), (1, 0, 2, 3)))
    scope = Seq(forward, body, backward)
    original = compile(scope, materialize=materialize, rewrite=False)
    optimized = compile(scope, materialize=materialize, rewrite=True)
    np.testing.assert_allclose(_full(optimized), _full(original), atol=1e-12, rtol=0)


@pytest.mark.parametrize("materialize", (False, True))
def test_selectors_sharing_payload_keep_both_address_dependencies(materialize):
    cells = Ten(_Q, _Q)
    selector = _selector(2, cells, (0, 1))
    tag = selector.dt_rep
    dom = Ten(tag, Ten(tag, cells))
    interleaved = Ten(Ten(tag, cells), tag)
    gather = _regroup(dom, interleaved, (0, 2, 3, 1))
    scatter = _regroup(interleaved, dom, (0, 3, 1, 2))
    forward = Seq(gather, TenTerm(selector, Id(tag)), scatter, TenTerm(Id(tag), selector))
    scope = RepresentationScope(forward, X(2, dom))
    circuit = _routed(compile(scope, materialize=materialize, rewrite=True))
    words = np.arange(16)
    position = ((words >> 3) ^ (words >> 2)) & 1
    observed, amplitude = _monomial_columns(circuit)
    np.testing.assert_array_equal(observed, words ^ (2 >> position))
    np.testing.assert_allclose(amplitude, 1, atol=1e-12, rtol=0)
