"""Conjugation synthesis, including scalar phase and the full carrier."""
from functools import reduce
from math import nextafter, pi

import numpy as np
import pytest
from pytket.circuit import OpType

from compile.pauli_scopes import rewrite_pauli_scopes
from compile.rewrite_cost import CircuitCost
from compile.to_pytket import compile, compile_with_artifacts
from lang.terms import (
    DatatypeControl, ExpInvolution, GlobalPhase, H, Id, Inverse, RepresentationScope,
    Seq, TenTerm, TwistTen, X, Y, Z, balanced_seq,
)
from lang.types import Q, Ten, Unit, Plus


def register(n):
    return reduce(Ten, [Q()] * n)


def rot(word, a):
    atom = dict(I=Id(Q()), X=X(0, Q()), Y=Y(0, Q()), Z=Z(0, Q()))
    return ExpInvolution(a, reduce(TenTerm, (atom[i] for i in word)), register(len(word)))


def matrix(result):
    size = result.circuit.n_qubits
    return (result.circuit.get_unitary().reshape((2,) * size + (-1,))
            .transpose((*result.perm.new_to_old, size)).reshape((2**size, -1)))


def compare(t, *, materialize=False):
    base = compile(t, materialize=materialize)
    actual, records = compile_with_artifacts(t, rewrite=True, materialize=materialize)
    assert records
    np.testing.assert_allclose(matrix(actual), matrix(base), rtol=0, atol=2e-11)
    cost = CircuitCost()
    assert cost.choose(base, actual) is actual or cost.score(actual) == cost.score(base)
    return actual


def candidate(scope):
    result = rewrite_pauli_scopes([scope])
    assert result is not None
    return compile(result)


def exchange():
    # Generic excitation-preserving rotation, disabled when wire 2 is one.
    return Seq(rot("YXZI", 0.17), rot("YXII", 0.17),
               rot("XYZI", -0.17), rot("XYII", -0.17))


def test_double_angle_and_shared_parities():
    t = register(4)
    g = exchange()
    d = Z(0, t)
    # Twelve CX each way become four shared parities and two basis changes.
    baseline = compile(Seq(Inverse(g), d, g))
    assert baseline.circuit.n_gates_of_type(OpType.CX) == 24
    for scope in (Seq(Inverse(g), d, g), RepresentationScope(Inverse(g), d),
                  RepresentationScope(g, d), Seq(g, d, Inverse(g))):
        assert compare(scope).circuit.n_gates_of_type(OpType.CX) == 6


@pytest.mark.parametrize("negative", [True, False])
@pytest.mark.parametrize("materialize", [True, False])
def test_controlled_reflection_only_with_commuting_residual(negative, materialize):
    t = register(4)
    g = Seq(exchange(), rot("IIYI", -0.21), rot("IZYI", -0.21 if negative else 0.21))
    scope = RepresentationScope(Inverse(g), Z(0, t))
    # A deferred wire exchange on each side exercises nontrivial placements.
    swap = TwistTen(Q(), register(3))
    r = compare(Seq(swap, scope, TwistTen(register(3), Q())), materialize=materialize)
    assert r.circuit.n_gates_of_type(OpType.CX) == 8


def test_relative_phase_survives_a_coherent_choice():
    q = register(4)
    g = exchange()
    scope = RepresentationScope(Inverse(g), Seq(GlobalPhase(0.73, q), Z(0, q)))
    tag = Plus(Unit(), Unit())
    r = compare(DatatypeControl("if", 2, tag, q, (Id(q), scope)))
    assert abs(np.trace(matrix(r)[:16, :16]) - 16) < 1e-10


def test_dense_diagonal_and_distinct_rotation_signs():
    ty = register(5)
    diag = [GlobalPhase(0.31, ty)]
    for bits in range(1, 32):
        word = ''.join('Z' if bits >> i & 1 else 'I' for i in range(5))
        diag.append(rot(word, (bits - 16.25) / 100))
    prep = Seq(rot('IYIII', -0.27), rot('ZYIII', 0.27),
               rot('YIIII', 0.1), rot('YZIII', -0.1))
    scope = RepresentationScope(Inverse(prep), balanced_seq(diag))
    # 30 transitions in four Gray cycles and two reflections each way.
    assert compare(scope).circuit.n_gates_of_type(OpType.CX) == 34


def test_no_approximate_or_unguarded_sign_rules():
    t = register(4)
    g = exchange()
    for a in (pi / 2 - 0.04, nextafter(pi / 2, 0)):
        scope = RepresentationScope(Inverse(g), rot("ZIII", a))
        out = candidate(scope)
        assert out.circuit.n_gates_of_type(OpType.CX) == 12
        np.testing.assert_allclose(matrix(out), matrix(compile(scope)), atol=1e-11, rtol=0)
    # An unconditional exchange does not vanish on either column sign.
    prep = Seq(rot("YXII", 0.31), rot("XYII", -0.21),
               rot("IIYI", 0.22), rot("IZYI", -0.22))
    scope = RepresentationScope(Inverse(prep), Z(0, t))
    # Test the proposed circuit itself, even if the cost selector rejects it.
    np.testing.assert_allclose(matrix(candidate(scope)), matrix(compile(scope)), atol=1e-11, rtol=0)


def test_fallback_requires_exact_adjoint_and_certified_generators():
    ty = register(4)
    g = exchange()
    assert rewrite_pauli_scopes([Inverse(g), Z(0, ty), rot('YXII', 0.17)]) is None
    for prep in (ExpInvolution(0.2, H(0, ty), ty), rot('YIII', 2.**50)):
        assert rewrite_pauli_scopes([RepresentationScope(prep, Z(0, ty))]) is None
    assert rewrite_pauli_scopes([RepresentationScope(g, H(1, ty))]) is None
    tag = Plus(Unit(), Unit())
    assert rewrite_pauli_scopes([RepresentationScope(ExpInvolution(0.2, Y(0, tag), tag),
                                                    Z(0, tag))]) is None


def test_joint_synthesis_against_independent_pauli_matrices():
    # Sparse networks with nonadjacent wires, overlapping masks, both Y
    # parities, conditional signs, scalar turns and noncommuting blocks.
    rng = np.random.default_rng(827)
    ty = register(4)
    gates = dict(I=np.eye(2), X=np.array([[0, 1], [1, 0]]),
                 Y=np.array([[0, -1j], [1j, 0]]), Z=np.diag([1, -1]))

    def product(rows):
        result = np.eye(16)
        for word, a in rows:
            p = reduce(np.kron, map(gates.get, word))
            result = np.cos(a) * result + 1j * np.sin(a) * (p @ result)
        return result

    for trial in range(32):
        terms = [('YXYX', 0.61), ('XYYY', -0.44), ('XIIY', 0.17), ('YIIX', 0.32)]
        terms += [(''.join(rng.choice(list(gates), 4)), float(rng.uniform(-1., 1.)))
                  for _ in range(6)]
        signs = [(''.join(rng.choice(list('IXYZ' if trial % 2 else 'IZ'), 4)), float(rng.choice([pi/2, -pi/2, 0.41])))
                 for _ in range(4)]
        p = product(terms)
        expected = p @ product(signs) @ p.conj().T
        scope = RepresentationScope(
            Inverse(balanced_seq([rot(w, a) for w, a in terms])),
            balanced_seq([rot(w, a) for w, a in signs]))
        np.testing.assert_allclose(matrix(candidate(scope)), expected, atol=1e-11, rtol=0)


def test_character_across_a_non_diagonal_sign():
    ty = register(4)
    # Each generator anticommutes with X on the last wire.
    u = Seq(rot('XYZY', 0.19), rot('YXZY', -0.26))
    # A mixed commutation sign must not double an entire block.
    mixed = Seq(rot('XYZY', 0.19), rot('XXZX', -0.26))
    for f in (u, mixed):
        scope = RepresentationScope(Inverse(f), X(3, ty))
        np.testing.assert_allclose(matrix(candidate(scope)), matrix(compile(scope)),
                                   rtol=0, atol=1e-11)


def test_more_expensive_candidate_loses_to_original():
    # A Z rotation around an X sign is eligible for doubling, but the
    # extra basis change on X makes this particular decomposition costlier.
    scope = RepresentationScope(rot('ZIII', 0.34), X(0, register(4)))
    original = compile(scope)
    proposed = candidate(scope)
    cost = CircuitCost()
    assert cost.score(proposed)[1] > cost.score(original)[1]
    np.testing.assert_allclose(matrix(proposed), matrix(original), rtol=0, atol=1e-11)
    assert cost.score(compare(scope)) == cost.score(original)
