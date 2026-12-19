"""Typed operation rewrites through the public compiler, with phase included."""

import json
from pathlib import Path

import numpy as np
import pytest

from compile.rewrite_cost import circuit_cost
from compile.to_pytket import compile, compile_with_artifacts
from lang.terms import (
    Apply, CCX, CX, Ctrl, DatatypeControl, DistL, ExpInvolution, GlobalPhase, H, Id, Inverse,
    Lam, LetPair, Pair, PhasedControl, PlusMap, RepresentationScope, Rz, S, Seq, TagPerm, TenTerm,
    TwistTen, Var, X, Z,
)
from lang.types import Plus, Q, Ten, Unit
from typing_.check import TypeCheckError, type_of


q = Q()
tag2 = Plus(Unit(), Unit())
tag3 = Plus(tag2, Unit())
tag4 = Plus(tag3, Unit())
h, x, s, z = H(0, q), X(0, q), S(0, q), Z(0, q)


def select(tag, *branches, target=q):
    return DatatypeControl("tag", len(branches), tag, target, branches)


def full(result):
    matrix = result.circuit.get_unitary()
    n = result.circuit.n_qubits
    return (matrix.reshape((2,) * n + (1 << n,))
            .transpose(tuple(result.perm.new_to_old) + (n,)).reshape(matrix.shape))


def compare(term, materialize):
    before = compile(term, materialize=materialize)
    after = compile(term, materialize=materialize, rewrite=True)
    np.testing.assert_allclose(full(after), full(before), rtol=0, atol=1e-12)
    return before, after


@pytest.mark.parametrize("materialize", [False, True])
def test_scope_fusion_and_composite_inverse(materialize):
    forward = Seq(h, s)
    repeated = Seq(RepresentationScope(forward, x), RepresentationScope(forward, z))
    before, after = compare(repeated, materialize)
    assert before.circuit.n_gates == 10
    assert after.circuit.n_gates == 6

    term = Seq(forward, Inverse(forward))
    before, after = compare(term, materialize)
    assert before.circuit.n_gates == 4
    assert after.circuit.n_gates == 0
    assert compile(Seq(h, h), rewrite=True).circuit.n_gates == 2


@pytest.mark.parametrize("materialize", [False, True])
def test_hoisted_scope_preserves_padding_and_phase(materialize):
    forward = Seq(h, s)
    phase = GlobalPhase(0.42, q)
    term = select(tag3, RepresentationScope(forward, phase),
                  Id(q), RepresentationScope(forward, z))
    before, after = compare(term, materialize)
    assert after.circuit.n_gates < before.circuit.n_gates
    np.testing.assert_allclose(full(after)[-2:, -2:], np.eye(2), rtol=0, atol=1e-12)
    np.testing.assert_allclose(full(after)[:2, :2], np.exp(0.42j) * np.eye(2),
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize("materialize", [False, True])
def test_common_actions_and_invalid_tag_safety(materialize):
    before, after = compare(select(tag2, Seq(h, x, s), Seq(h, z, s)), materialize)
    assert after.circuit.n_gates < before.circuit.n_gates

    padded = select(tag3, x, x, x)
    before, after = compare(padded, materialize)
    assert after.circuit.n_gates < before.circuit.n_gates
    np.testing.assert_array_equal(full(after)[-2:, -2:], np.eye(2))

    phased = select(tag3, *([Seq(h, GlobalPhase(0.23, q))] * 3))
    before, after = compare(phased, materialize)
    assert after.circuit.n_gates < before.circuit.n_gates
    np.testing.assert_array_equal(full(after)[-2:, -2:], np.eye(2))


@pytest.mark.parametrize("materialize", [False, True])
def test_selector_fusion_normalizes_each_known_arm(materialize):
    left = select(tag2, Seq(h, s), x)
    right = select(tag2, Inverse(Seq(h, s)), Inverse(x))
    before, after = compare(Seq(left, right), materialize)
    assert before.circuit.n_gates > 0
    assert after.circuit.n_gates == 0


@pytest.mark.parametrize("materialize", [False, True])
def test_tag_reindex_and_permutation_fold(materialize):
    p = TagPerm((1, 2, 0), tag3)
    term = Seq(TenTerm(p, Id(q)), select(tag3, h, s, x), TenTerm(Inverse(p), Id(q)))
    before, after = compare(term, materialize)
    assert after.circuit.n_gates < before.circuit.n_gates
    assert compile(Seq(p, TagPerm((2, 0, 1), tag3)), rewrite=True).circuit.n_gates == 0


@pytest.mark.parametrize("materialize", [False, True])
def test_independent_selector_grid_factors(materialize):
    term = select(tag4, *(TenTerm(a, b) for a in (h, x) for b in (s, z)),
                  target=Ten(q, q))
    before, after = compare(term, materialize)
    assert after.circuit.n_gates < before.circuit.n_gates


@pytest.mark.parametrize("materialize", [False, True])
def test_parameter_folding_preserves_relative_and_global_phase(materialize):
    p = PhasedControl("tag", 3, [0.2, 0.3, -0.6], tag3, q)
    r = PhasedControl("tag", 3, [-0.7, 0.1, 0.7], tag3, q)
    before, after = compare(Seq(p, r), materialize)
    assert after.circuit.n_gates < before.circuit.n_gates

    a = ExpInvolution(0.2, z, q)
    b = ExpInvolution(0.33, z, q)
    before, after = compare(Seq(a, b), materialize)
    assert before.circuit.n_gates == 2
    assert after.circuit.n_gates == 1

    term = Seq(GlobalPhase(0.31, q), GlobalPhase(0.29, q))
    _, after = compare(term, materialize)
    np.testing.assert_allclose(full(after), np.exp(0.6j) * np.eye(2), rtol=0, atol=1e-12)


@pytest.mark.parametrize("materialize", [False, True])
def test_inverse_fallback_exchanges_frames_and_keeps_phase(materialize):
    term = PlusMap(q, q, GlobalPhase(0.37, q), s)
    before = compile(term, materialize=materialize)
    inverse = compile(Inverse(term), materialize=materialize)
    np.testing.assert_allclose(full(inverse), full(before).conj().T, rtol=0, atol=1e-12)


@pytest.mark.parametrize("materialize", [False, True])
def test_split_rejoin_exposes_one_stable_selector_to_the_next(materialize):
    domain = Ten(tag2, q)
    left, right = select(tag2, Seq(h, s), x), select(tag2, Inverse(Seq(h, s)), Inverse(x))
    p = Var("p", domain)
    rejoin = Pair(Var("tag", tag2), Var("value", q))
    result = Pair(Var("tag_out", tag2), Var("value_out", q))
    second = LetPair("tag_out", "value_out", tag2, q, Seq(rejoin, right), result)
    term = Lam("p", domain, domain,
               LetPair("tag", "value", tag2, q, Seq(p, left), second))
    before, after = compare(term, materialize)
    assert after.circuit.n_gates < before.circuit.n_gates


def test_inverse_refuses_open_and_higher_order_operations():
    with pytest.raises(TypeCheckError, match="closed operation"):
        compile(Inverse(Var("x", q)))
    with pytest.raises(TypeCheckError, match="first-order"):
        compile(Inverse(Lam("x", q, q, Var("x", q))))


def test_inverse_keeps_ground_sum_restriction_on_distributors():
    forward = DistL(Ten(Plus(q, q), q), q, q)
    with pytest.raises(TypeCheckError, match="ground or ground-sum"):
        compile(Inverse(forward))
    type_of(Inverse(DistL(Plus(q, q), q, q)))


@pytest.mark.parametrize("materialize", [False, True])
def test_involution_cancellation_retains_unsupported_raw_check(materialize):
    valid = Seq(ExpInvolution(0.31, z, q), ExpInvolution(-0.31, z, q))
    assert compare(valid, materialize)[1].circuit.n_gates == 0
    invalid = Seq(ExpInvolution(0.31, s, q), ExpInvolution(-0.31, s, q))
    with pytest.raises(TypeCheckError, match="must be an involution"):
        compile(invalid, materialize=materialize, rewrite=True)


@pytest.mark.parametrize("materialize", [False, True])
def test_explicit_inverse_retains_unsupported_raw_check(materialize):
    invalid = ExpInvolution(0.31, Seq(h, s), q)
    with pytest.raises(TypeCheckError, match="must be an involution"):
        compile(Seq(invalid, Inverse(invalid)), materialize=materialize, rewrite=True)


@pytest.mark.parametrize("materialize", [False, True])
def test_interchange_cancels_only_the_round_trip_on_its_own_tensor_leg(materialize):
    forward = Seq(h, s)
    repeated = Seq(
        RepresentationScope(TenTerm(forward, Id(q)), TenTerm(x, s)),
        RepresentationScope(TenTerm(forward, Id(q)), TenTerm(z, h)),
    )
    before, after = compare(repeated, materialize)
    assert before.circuit.n_gates == 12
    assert after.circuit.n_gates == 8


@pytest.mark.parametrize("materialize", [False, True])
def test_raw_boolean_control_hoists_scope(materialize):
    scope = RepresentationScope(Seq(h, s), GlobalPhase(0.31, q))
    before, after = compare(Ctrl(scope), materialize)
    assert after.circuit.n_gates <= before.circuit.n_gates
    np.testing.assert_allclose(full(after)[:2, :2], np.eye(2), rtol=0, atol=1e-12)
    np.testing.assert_allclose(full(after)[2:, 2:], np.exp(0.31j) * np.eye(2),
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize("materialize", [False, True])
def test_label_only_scope_reindexes_without_circuit_permutation(materialize):
    forward = TenTerm(TagPerm((2, 0, 1), tag3), Id(q))
    scopes = RepresentationScope(forward, select(tag3, h, s, x))
    before, after = compare(scopes, materialize)
    assert after.circuit.n_gates < before.circuit.n_gates
    np.testing.assert_array_equal(full(after)[-2:, -2:], np.eye(2))


@pytest.mark.parametrize("materialize", [False, True])
def test_alternating_selector_keeps_the_second_control_independent(materialize):
    inner = select(tag2, x, z)
    first = select(tag2, TenTerm(Id(tag2), h), TenTerm(Id(tag2), s), target=Ten(tag2, q))
    second = TenTerm(Id(tag2), inner)
    before, after = compare(Seq(first, second, first, second), materialize)
    assert circuit_cost(after) == circuit_cost(before)


@pytest.mark.parametrize("materialize", [False, True])
def test_diagonal_phase_run_groups_repeated_z_strings(materialize):
    payload = Ten(q, q)
    a = ExpInvolution(0.17, TenTerm(z, Id(q)), payload)
    b = ExpInvolution(0.23, TenTerm(z, z), payload)
    before, after = compare(Seq(a, b, a, b), materialize)
    merged = Seq(ExpInvolution(0.34, a.body, payload), ExpInvolution(0.46, b.body, payload))
    reference = compile(merged, materialize=materialize)
    assert circuit_cost(after) == circuit_cost(reference) < circuit_cost(before)

    a_signs = np.array([1, 1, -1, -1])
    b_signs = np.array([1, -1, -1, 1])
    expected = np.diag(np.exp(1j * (0.34 * a_signs + 0.46 * b_signs)))
    np.testing.assert_allclose(full(after), expected, atol=1e-12, rtol=0)

    # The X-basis change fences the two runs and neither phase crosses it.
    before, after = compare(Seq(a, b, TenTerm(h, Id(q)), a, b), materialize)
    assert circuit_cost(after) == circuit_cost(before)


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("inverse_forward", [False, True])
def test_scope_used_as_forward_reuses_representation(materialize, inverse_forward):
    forward = Seq(h, s)
    inner = RepresentationScope(forward, x)
    outer = RepresentationScope(Inverse(inner) if inverse_forward else inner,
                                RepresentationScope(forward, z))
    before, after = compare(outer, materialize)
    assert (before.circuit.n_gates, after.circuit.n_gates) == (15, 7)


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("invert_first", [False, True])
def test_signed_scopes_fuse_at_the_same_representation(materialize, invert_first):
    forward = Seq(h, s)
    first = RepresentationScope(forward, x)
    last = RepresentationScope(forward, z)
    term = Seq(Inverse(first) if invert_first else first, Inverse(last))
    before, after = compare(term, materialize)
    assert (before.circuit.n_gates, after.circuit.n_gates) == (10, 6)


@pytest.mark.parametrize("materialize", [False, True])
def test_negative_scope_power_merges_the_certified_inverse_angles(materialize):
    pair = Ten(q, q)
    forward = TenTerm(h, h)
    generator = TenTerm(z, z)
    step = Inverse(RepresentationScope(forward, ExpInvolution(0.3, generator, pair)))
    before, after = compare(Seq(step, step), materialize)
    hand = RepresentationScope(forward, ExpInvolution(-0.6, generator, pair))
    expected_cost = circuit_cost(compile(hand, materialize=materialize))
    assert circuit_cost(after) == expected_cost
    assert expected_cost < circuit_cost(before)

    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    change = np.kron(hadamard, hadamard)
    phase = np.diag(np.exp(-0.6j * np.array([1, -1, -1, 1])))
    np.testing.assert_allclose(full(after), change.conj().T @ phase @ change, atol=1e-12, rtol=0)


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("composite_forward", [False, True])
def test_neighbor_scope_can_cancel_inside_the_inverse_of_a_scoped_forward(
    materialize, composite_forward,
):
    forward = TenTerm(h, h)
    if composite_forward:
        forward = Seq(forward, TenTerm(s, h))
    inner = TenTerm(z, Id(q))
    side = TenTerm(Id(q), z)
    final = TenTerm(x, Id(q))
    scoped_forward = Inverse(RepresentationScope(forward, inner))
    written = Seq(RepresentationScope(scoped_forward, side),
                  RepresentationScope(forward, final))
    hand = Seq(scoped_forward, side, RepresentationScope(forward, Seq(inner, final)))

    before, after = compare(written, materialize)
    control = compile(hand, materialize=materialize)
    np.testing.assert_allclose(full(after), full(control), atol=1e-12, rtol=0)
    assert circuit_cost(after) <= circuit_cost(control) < circuit_cost(before)

    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    change = np.kron(hadamard, hadamard)
    if composite_forward:
        change = np.kron(np.diag([1, 1j]), hadamard) @ change
    pauli_z = np.diag([1, -1])
    pauli_x = np.array([[0, 1], [1, 0]])
    inner_matrix = change.conj().T @ np.kron(pauli_z, np.eye(2)) @ change
    last_matrix = change.conj().T @ np.kron(pauli_x, np.eye(2)) @ change
    expected = last_matrix @ inner_matrix @ np.kron(np.eye(2), pauli_z) @ inner_matrix.conj().T
    np.testing.assert_allclose(full(after), expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("materialize", [False, True])
def test_standalone_and_composed_inverse_simplify_the_operand(materialize):
    inverse = Inverse(Seq(Rz(0.23, 0, q), Rz(0.31, 0, q)))
    before, after = compare(inverse, materialize)
    assert (before.circuit.n_gates, after.circuit.n_gates) == (2, 1)
    before, after = compare(Seq(x, inverse), materialize)
    assert (before.circuit.n_gates, after.circuit.n_gates) == (3, 2)
    before, after = compare(Inverse(RepresentationScope(Seq(h, s), inverse.body)), materialize)
    assert (before.circuit.n_gates, after.circuit.n_gates) == (6, 5)


@pytest.mark.parametrize("materialize", [False, True])
def test_scope_cancels_the_explicit_inverse_at_its_seam(materialize):
    forward = Seq(h, s)
    term = RepresentationScope(forward, Inverse(forward))
    before, after = compare(term, materialize)
    assert (before.circuit.n_gates, after.circuit.n_gates) == (6, 2)


@pytest.mark.parametrize("materialize", [False, True])
def test_interchange_recovers_a_sealed_tensor_cut(materialize):
    payload = Ten(q, q)
    p, a, b = Var("p", payload), Var("a", q), Var("b", q)
    transform = Lam("t", q, q, Seq(Var("t", q), z))
    column = Apply(Lam("p", payload, payload, LetPair(
        "a", "b", q, q, p, Pair(a, Apply(transform, b)),
    )), Id(payload))
    forward = Seq(h, s)
    first = TenTerm(RepresentationScope(forward, x), Id(q))
    last = TenTerm(RepresentationScope(forward, s), Id(q))
    before, after = compare(Seq(first, column, last), materialize)
    assert after.circuit.n_gates < before.circuit.n_gates


@pytest.mark.parametrize("materialize", [False, True])
def test_interchange_recovers_the_nominal_fourier_scopes(monkeypatch, materialize):
    here = Path(__file__).resolve().parent
    monkeypatch.syspath_prepend(str(here.parents[1] / "ocaml"))
    from bridge import parse_term

    # Source.emit of law_cross_modular from the ICFP law suite.
    fixture = here / "fixtures" / "rewrite_nominal_fourier_scopes.json"
    operation = parse_term(json.loads(fixture.read_text(encoding="utf-8")))
    before, after = compare(Apply(operation, Id(operation.dom)), materialize)

    j = np.arange(8)
    fourier = np.exp(2j * np.pi * np.outer(j, j) / 8) / np.sqrt(8)
    potential = 1 - np.cos(2 * np.pi * j / 8)
    momentum = np.where(j <= 4, j, j - 8)
    kinetic = (2 * np.pi * momentum / 8) ** 2 / 2
    diagonal = np.diag(np.exp(1j * (potential + kinetic)))
    expected = np.kron(fourier.conj().T @ diagonal @ fourier, fourier)
    np.testing.assert_allclose(full(after), expected, atol=1e-12, rtol=0)
    assert after.circuit.n_gates < before.circuit.n_gates
    assert all(actual <= limit for actual, limit in zip(circuit_cost(after), (336, 460)))


@pytest.mark.parametrize("associate_left", [False, True])
@pytest.mark.parametrize("cross_lane", [False, True])
def test_nominal_scope_seam_uses_only_one_tensor_lane(associate_left, cross_lane):
    payload = Ten(q, q)
    p, a, b = Var("p", payload), Var("a", q), Var("b", q)

    def side(left, right):
        return Lam("p", payload, payload, LetPair(
            "a", "b", q, q, p, Pair(Seq(a, left), Seq(b, right)),
        ))

    def compose(first, second):
        return Lam("p", payload, payload, Apply(second, Apply(first, p)))

    forward = Seq(h, s)
    first = side(RepresentationScope(forward, x), Id(q))
    second = Lam("p", payload, payload, Seq(p, CX(0, 1, payload))) if cross_lane else side(Id(q), z)
    last = side(RepresentationScope(forward, z), Id(q))
    closed = (compose(compose(first, second), last) if associate_left
              else compose(first, compose(second, last)))
    before, after = compare(Apply(closed, Id(payload)), materialize=False)
    if cross_lane:
        assert circuit_cost(after) == circuit_cost(before)
    else:
        fused = TenTerm(RepresentationScope(forward, Seq(x, z)), z)
        expected = compile(fused)
        np.testing.assert_allclose(full(after), full(expected), atol=1e-12, rtol=0)
        assert circuit_cost(after) == circuit_cost(expected) < circuit_cost(before)


def test_tensor_spine_does_not_retype_nested_nominal_prefixes(monkeypatch):
    from compile import operation_rewrites

    payload = Ten(q, q)
    step = Lam("p", payload, payload, Seq(Var("p", payload), TenTerm(s, Id(q))))
    term = Id(payload)
    length = 600
    for _ in range(length):
        term = Apply(step, term)

    assert_type = operation_rewrites.type_of
    queries = 0

    def check_leaf(action):
        nonlocal queries
        assert isinstance(action, (Id, S))
        queries += 1
        return assert_type(action)

    monkeypatch.setattr(operation_rewrites, "type_of", check_leaf)
    assert operation_rewrites.tensor_lane_spines(term, payload, payload) == ((s,) * length, (Id(q),))
    assert queries == 2 * length


@pytest.mark.parametrize("materialize", [False, True])
def test_inert_sealed_tensor_does_not_propose_a_rewrite(monkeypatch, materialize):
    from compile.rewrite_cost import CircuitCost
    from compile.rewrite_protocol import rewrite_program

    row = Ten(q, q)
    payload = Ten(q, row)
    p, a, b = Var("p", payload), Var("a", q), Var("b", row)
    column = Apply(Lam("p", payload, payload, LetPair(
        "a", "b", q, row, p, Pair(a, Seq(b, TwistTen(q, q))),
    )), Id(payload))
    term = Seq(column, TenTerm(h, Id(row)))
    assert rewrite_program(term) is term

    def unexpected_cost_trial(*args):
        pytest.fail("a wiring-only exposure started a candidate cost trial")

    monkeypatch.setattr(CircuitCost, "score", unexpected_cost_trial)
    compare(term, materialize)


def test_dropping_identities_in_selector_arms_does_not_propose_a_rewrite():
    from compile.rewrite_protocol import rewrite_program

    term = select(tag2, Seq(Id(q), x), Seq(Id(q), Id(q)))
    assert rewrite_program(term) is term


@pytest.mark.parametrize("materialize", [False, True])
def test_common_cut_inside_sealed_tensor_arms(materialize):
    payload = Ten(q, q)
    p, a, b = Var("p", payload), Var("a", q), Var("b", q)

    def arm(remaining):
        return Apply(Lam("p", payload, payload, LetPair(
            "a", "b", q, q, p, Pair(Seq(a, h), Seq(b, remaining)),
        )), Id(payload))

    before, after = compare(select(tag2, arm(s), arm(z), target=payload), materialize)
    assert circuit_cost(after)[1] < circuit_cost(before)[1]


@pytest.mark.parametrize("materialize", [False, True])
def test_nested_tensor_cut_keeps_the_unwritten_tag_word_and_relative_phase(materialize):
    payload = Ten(q, Ten(q, q))
    common = Seq(h, s, GlobalPhase(0.37, q))
    branches = tuple(TenTerm(left, TenTerm(common, right))
                     for left, right in ((h, x), (z, s), (x, h)))
    before, after = compare(select(tag3, *branches, target=payload), materialize)
    assert circuit_cost(after)[1] < circuit_cost(before)[1]
    np.testing.assert_array_equal(full(after)[-8:, -8:], np.eye(8))


def test_unprofitable_candidate_returns_the_original_circuit_and_artifacts(monkeypatch):
    import compile.rewrite_protocol as protocol

    payload = Ten(q, Ten(q, q))
    baseline = TenTerm(h, Id(Ten(q, q)))
    control = CCX(0, 1, 2, payload)
    candidate = Seq(control, control, baseline)
    assert circuit_cost(compile(candidate)) > circuit_cost(compile(baseline))

    monkeypatch.setattr(protocol, "rewrite_program", lambda term: candidate)
    compiled, cuts = compile_with_artifacts(baseline, rewrite=True)
    np.testing.assert_allclose(full(compiled), full(compile(baseline)), rtol=0, atol=1e-12)
    assert compiled.circuit.n_gates == 1
    assert all(cut.term != control for cut in cuts)
