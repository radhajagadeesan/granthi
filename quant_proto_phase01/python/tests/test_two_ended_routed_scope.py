"""A nominal view can have different ordered input and output faces."""

import numpy as np
import pytest

from compile.routed_scopes import rewrite_routed_scope
from compile.to_pytket import compile
from lang.terms import (
    Apply, AssocTenR, Id, Inverse, Lam, LetPair, Pair, RepresentationScope, S, Seq, TenTerm, TwistTen, Var,
)
from lang.types import Q, Ten, Unit
from tests.test_binary_focus_routing import _native_counts, _routed
from tests.test_nested_routed_scope import _operator, _swaps, _terms
from tests.test_routed_scope_rewrite import _full
from typing_.check import type_of


def _closed_map(name, operation):
    domain, codomain = type_of(operation)
    return Lam(name, domain, codomain, Seq(Var(name, domain), operation))


def _two_ended_scope(exchange, valid_restore=True):
    domain, expose, action = _terms()
    regroup = AssocTenR(domain.left, domain.right.left, domain.right.right)
    _, focused_out = type_of(regroup)
    unit = Unit()
    whole = Ten(domain, unit)
    exposed = TenTerm(expose, Id(unit))
    undo = Seq(expose.g, expose.f) if valid_restore else expose.f
    exit_wiring = TwistTen(domain.left, domain.right) if exchange else regroup
    restore = _closed_map(
        "restore_input", TenTerm(Seq(Inverse(regroup), undo, exit_wiring), Id(unit)),
    )
    selected = Seq(Var("selected", domain), action, regroup)
    body = LetPair(
        "selected", "saved", domain, unit, Seq(Var("input", whole), exposed),
        Apply(restore, Pair(selected, Var("saved", unit))),
    )
    _, result = type_of(exit_wiring)
    assert restore.dom.left == focused_out
    return Apply(Lam("input", whole, Ten(result, unit), body), Id(whole))


@pytest.mark.parametrize("materialize", (False, True))
@pytest.mark.parametrize("exchange", (False, True))
def test_routed_scope_matches_two_faces_through_fixed_wiring(materialize, exchange):
    original = _two_ended_scope(exchange)
    candidate = rewrite_routed_scope(original)
    assert isinstance(candidate, Seq)
    assert isinstance(candidate.f, RepresentationScope)
    assert _swaps(candidate.f.forward) == ((0, 2, 5), (0, 3, 6), (1, 2, 3))
    assert type_of(candidate) == type_of(original)

    expected = _operator()
    if exchange:
        words = np.arange(expected.shape[0])
        shifted = ((words & 127) << 1) | (words >> 7)
        moved = np.empty_like(expected)
        moved[shifted, :] = expected
        expected = moved
    for term, rewrite in ((original, False), (candidate, False), (original, True)):
        result = compile(term, rewrite=rewrite, materialize=materialize)
        np.testing.assert_allclose(_full(result), expected, atol=1e-12, rtol=0)


def test_two_ended_scope_needs_a_matching_sectorwise_restore():
    original = _two_ended_scope(False, valid_restore=False)
    assert rewrite_routed_scope(original) == original


@pytest.mark.parametrize("materialize", (False, True))
def test_bound_data_cuts_expose_equal_certified_scope_seams(materialize):
    domain, expose, first = _terms()
    unit = Unit()
    whole = Ten(domain, unit)
    forward = TenTerm(expose, Id(unit))
    restore = _closed_map("restore_in", Inverse(forward))
    row = domain.right.right.left
    q = Q()
    phase_row = TenTerm(TenTerm(TenTerm(S(0, q), Id(q)), Id(q)), Id(row))
    second = TenTerm(Id(domain.left), TenTerm(Id(domain.right.left), phase_row))

    def closed_focus(action):
        body = LetPair(
            "selected", "saved", domain, unit, Seq(Var("scope_in", whole), forward),
            Apply(restore, Pair(Seq(Var("selected", domain), action), Var("saved", unit))),
        )
        return Lam("scope_in", whole, whole, body)

    applied = Apply(closed_focus(second), Apply(closed_focus(first), Var("input", whole)))
    term = Apply(Lam("input", whole, whole, applied), Id(whole))
    words = np.arange(256)
    selected = 1 << (5 - 3 * (words >> 7) - ((words >> 6) & 1))
    expected = np.where((words & selected) != 0, 1j, 1)[:, None] * _operator()
    for rewrite in (False, True):
        result = compile(term, rewrite=rewrite, materialize=materialize)
        np.testing.assert_allclose(_full(result), expected, atol=1e-12, rtol=0)
        if rewrite:
            assert _native_counts(_routed(result))[0] == 48
