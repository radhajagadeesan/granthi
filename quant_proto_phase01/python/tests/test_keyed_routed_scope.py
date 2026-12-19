"""Route scoped actions that preserve and coherently read their address."""

from dataclasses import replace

import numpy as np
import pytest

from compile.routed_scopes import rewrite_routed_scope
from compile.to_pytket import compile
from lang.terms import (
    AssocTenR, DatatypeControl, GlobalPhase, H, Id, RepresentationScope, S, Seq,
    TagPerm, TenTerm, TwistTen,
)
from lang.types import Q, Ten
from tests.test_routed_scope_rewrite import _full, _selector


def _scope(arity, trailing_key=False):
    q = Q()
    rest = q
    for _ in range(arity - 2):
        rest = Ten(q, rest)
    payload = Ten(q, rest)
    selector = _selector(arity, payload, tuple(range(arity)))
    tag = selector.dt_rep
    selected = Ten(tag, q)
    phase = tuple(0.13 * (i + 1) for i in range(arity))
    branches = tuple(Seq(S(0, q) if i % 2 else Id(q), GlobalPhase(angle, q))
                     for i, angle in enumerate(phase))
    update = DatatypeControl("keyed update", arity, tag, q, branches)
    local = Seq(update, TenTerm(Id(tag), H(0, q)), GlobalPhase(0.23, selected))
    forward = Seq(selector, AssocTenR(tag, q, rest))
    body = TenTerm(local, Id(rest))
    if trailing_key:
        forward = Seq(forward, TwistTen(selected, rest))
        body = TenTerm(Id(rest), local)
    return RepresentationScope(forward, body), phase


def _oracle(arity, phase):
    n = 1 << (2 + arity)
    result = np.zeros((n, n), dtype=complex)
    for column in range(n):
        address = column >> arity
        cell = address if address < arity else 0
        mask = 1 << (arity - 1 - cell)
        one = bool(column & mask)
        angle = 0.23 + (phase[address] if address < arity else 0)
        amplitude = np.exp(1j * angle) / np.sqrt(2)
        if address < arity and address % 2 and one:
            amplitude *= 1j
        result[column & ~mask, column] = amplitude
        result[column | mask, column] = -amplitude if one else amplitude
    return result


@pytest.mark.parametrize("materialize", (False, True))
@pytest.mark.parametrize("arity", (3, 4))
@pytest.mark.parametrize("trailing_key", (False, True))
def test_keyed_focus_preserves_branch_phase_and_padded_action(materialize, arity, trailing_key):
    scope, phase = _scope(arity, trailing_key=trailing_key)
    candidate = rewrite_routed_scope(scope)
    assert candidate != scope
    expected = _oracle(arity, phase)
    for term, rewrite in ((scope, False), (candidate, False), (scope, True)):
        result = compile(term, materialize=materialize, rewrite=rewrite)
        np.testing.assert_allclose(_full(result), expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("arity", (3, 4))
def test_keyed_focus_declines_a_changed_address(arity):
    scope, _ = _scope(arity)
    tag = scope.forward.f.dt_rep
    q = Q()
    rest = scope.body.g.ty
    update_key = TenTerm(TenTerm(TagPerm(tuple(reversed(range(arity))), tag), Id(q)), Id(rest))
    changed = replace(scope, body=Seq(scope.body, update_key))
    assert rewrite_routed_scope(changed) == changed
