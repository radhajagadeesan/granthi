"""Exact, full-carrier checks for selected involutions and keyed translations."""

from math import pi

import numpy as np
import pytest

from compile.routed_scopes import _direct_addressed_scope, _wire_term
from compile.to_pytket import compile
from core.perm import WirePerm
from lang.terms import DatatypeControl, ExpInvolution, GlobalPhase, H, Id, RepresentationScope, Seq, TagPerm, TenTerm, X, Y, Z
from lang.types import Plus, Ten, Unit, width
from tests.test_binary_focus_routing import _routed, _native_counts
from typing_.check import type_of


_BIT = Plus(Unit(), Unit())
_PAIR = Ten(_BIT, _BIT)
_DATA = Ten(_BIT, _PAIR)
_REGISTER = Ten(_BIT, _DATA)
_REFLECTION_DATA = Ten(_BIT, _DATA)
_REFLECTION_REGISTER = Ten(_BIT, _REFLECTION_DATA)


def _expose(data=_DATA):
    swap = _wire_term(data, WirePerm((1, 0, *range(2, width(data)))))
    return DatatypeControl('choose cell', 2, _BIT, data, (Id(data), swap))


def _matrix(scope, materialize, rewrite):
    return _routed(compile(scope, materialize=materialize, rewrite=rewrite)).get_unitary()


def _reflection_body(angle, sign):
    phase = DatatypeControl('quarter phase', 2, _BIT, _BIT,
                            (Id(_BIT), GlobalPhase(sign * pi / 2, _BIT)))
    turn = TenTerm(ExpInvolution(angle, TagPerm((1, 0), _BIT), _BIT), Id(_BIT))
    local = Seq(phase, turn, phase)
    return TenTerm(Id(_BIT), local)


@pytest.mark.parametrize('materialize', (False, True))
@pytest.mark.parametrize('angle,sign,negative_guard', ((0.23, -1, False), (-0.42, 1, True), (pi / 4, -1, False)))
def test_selected_reflection_preserves_every_input_and_phase(materialize, angle, sign, negative_guard):
    body = _reflection_body(angle, sign)
    branches = (body, Id(_DATA)) if negative_guard else (Id(_DATA), body)
    local = TenTerm(Id(_BIT), DatatypeControl('guard reflection', 2, _BIT, _DATA, branches))
    scope = RepresentationScope(_expose(_REFLECTION_DATA), local)
    direct = _direct_addressed_scope(scope.forward, scope.body, None)
    assert type_of(direct) == (_REFLECTION_REGISTER, _REFLECTION_REGISTER)

    c, s = np.cos(angle), -sign * np.sin(angle)
    reflection = np.array(((c, s), (s, -c)))
    expected = np.zeros((32, 32), dtype=complex)
    for word in range(32):
        cell = (word >> (2 if word & 16 else 3)) & 1
        gate = reflection if cell != negative_guard else np.eye(2)
        target_zero = word & ~2
        expected[[target_zero, target_zero | 2], word] = gate[:, (word >> 1) & 1]

    for term, rewrite in ((scope, False), (direct, False), (scope, True)):
        np.testing.assert_allclose(_matrix(term, materialize, rewrite), expected, atol=1e-12, rtol=0)
    assert _native_counts(_routed(compile(scope, materialize=materialize, rewrite=True)))[0] == 9


@pytest.mark.parametrize('materialize', (False, True))
def test_keyed_xor_moves_the_update_to_the_selected_cell(materialize):
    local = DatatypeControl('keyed translation', 2, _BIT, _DATA,
                            (X(2, _DATA), Seq(X(0, _DATA), X(2, _DATA))))
    scope = RepresentationScope(_expose(), local)
    direct = _direct_addressed_scope(scope.forward, scope.body, None)
    expected = np.zeros((16, 16), dtype=complex)
    for word in range(16):
        expected[word ^ (3 if word & 8 else 1), word] = 1
    for term, rewrite in ((scope, False), (direct, False), (scope, True)):
        np.testing.assert_allclose(_matrix(term, materialize, rewrite), expected, atol=1e-12, rtol=0)
    assert _native_counts(_routed(compile(scope, materialize=materialize, rewrite=True)))[0] == 1


def test_selected_action_does_not_discard_branch_phases():
    branch = Seq(H(1, _PAIR), GlobalPhase(0.11, _PAIR))
    local = TenTerm(Id(_BIT), DatatypeControl('phase-sensitive guard', 2, _BIT, _PAIR, (Id(_PAIR), branch)))
    assert _direct_addressed_scope(_expose(), local, None) is None


@pytest.mark.parametrize('gate', (X, Y, Z, H))
def test_direct_known_involution_keeps_the_selected_gate_phase(gate):
    action = TenTerm(Id(_BIT), DatatypeControl('guard involution', 2, _BIT, _PAIR,
                                               (Id(_PAIR), gate(1, _PAIR))))
    scope = RepresentationScope(_expose(), action)
    direct = _direct_addressed_scope(scope.forward, scope.body, None)
    assert type_of(direct) == (_REGISTER, _REGISTER)
    np.testing.assert_allclose(_matrix(direct, True, False), _matrix(scope, True, False), atol=1e-12, rtol=0)
