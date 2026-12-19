"""Check gate-free key regrouping and key reads through overlapping routes."""

from dataclasses import replace

import numpy as np
import pytest

from compile.routed_scopes import rewrite_routed_scope
from compile.to_pytket import compile
from lang.terms import DatatypeControl, GlobalPhase, Id, RepresentationScope, Seq, TenTerm, WireIdentity
from lang.types import Ten, Unit
from tests.test_keyed_routed_scope import _oracle, _scope
from tests.test_nested_routed_scope import _operator, _swaps, _terms
from tests.test_routed_scope_rewrite import _full
from typing_.check import type_of


@pytest.mark.parametrize("materialize", (False, True))
def test_padded_key_survives_a_physical_identity_regrouping(materialize):
    scope, phase = _scope(3)
    local, untouched = scope.body.f, scope.body.g
    selected, _ = type_of(local)
    regrouped = Ten(Unit(), selected)
    regrouped_action = Seq(
        WireIdentity(selected, regrouped),
        TenTerm(Id(Unit()), local),
        WireIdentity(regrouped, selected),
    )
    scope = replace(scope, body=TenTerm(regrouped_action, untouched))
    candidate = rewrite_routed_scope(scope)
    assert candidate != scope
    for term, rewrite in ((scope, False), (candidate, False), (scope, True)):
        result = compile(term, materialize=materialize, rewrite=rewrite)
        np.testing.assert_allclose(_full(result), _oracle(3, phase), atol=1e-12, rtol=0)


@pytest.mark.parametrize("materialize", (False, True))
def test_overlapping_routes_preserve_both_keys_and_their_relative_phase(materialize):
    dom, view, action = _terms()
    vertex_phase = (0.11, 0.23)
    slot_phase = (0.37, -0.41)
    vertex = DatatypeControl(
        "phase on vertex", 2, dom.left, dom.right,
        tuple(GlobalPhase(angle, dom.right) for angle in vertex_phase),
    )
    slot = TenTerm(Id(dom.left), DatatypeControl(
        "phase on slot", 2, dom.right.left, dom.right.right,
        tuple(GlobalPhase(angle, dom.right.right) for angle in slot_phase),
    ))
    scope = RepresentationScope(view, Seq(vertex, slot, action))
    candidate = rewrite_routed_scope(scope)
    assert isinstance(candidate, RepresentationScope)
    assert _swaps(candidate.forward) == ((0, 2, 5), (0, 3, 6), (1, 2, 3))

    keys_phase = [np.exp(1j * (vertex_phase[word >> 7] + slot_phase[(word >> 6) & 1]))
                  for word in range(256)]
    expected = _operator() * np.asarray(keys_phase)[None, :]
    for term, rewrite in ((scope, False), (candidate, False), (scope, True)):
        result = compile(term, materialize=materialize, rewrite=rewrite)
        np.testing.assert_allclose(_full(result), expected, atol=1e-12, rtol=0)
