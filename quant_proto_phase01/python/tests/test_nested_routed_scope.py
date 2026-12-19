"""Check dependent routing factors on every physical carrier column."""

import numpy as np
import pytest

from compile.rewrite_protocol import rewrite_program
from compile.to_pytket import compile
from lang.terms import (
    CSWAP, DatatypeControl, GlobalPhase, H, Id, RepresentationScope,
    Seq, TenTerm, TwistTen, Z,
)
from lang.types import Plus, Q, Ten, Unit
from tests.test_routed_scope_rewrite import _full


def _terms():
    bit = Plus(Unit(), Unit())
    q = Q()
    cells = Ten(q, q)
    row = Ten(cells, q)
    rows = Ten(row, row)
    inner = Ten(bit, rows)
    dom = Ten(bit, inner)
    select_row = DatatypeControl(
        "outer", 2, bit, inner, (Id(inner), TenTerm(Id(bit), TwistTen(row, row))),
    )
    swap_cell = TenTerm(TenTerm(TwistTen(q, q), Id(q)), Id(row))
    select_cell = TenTerm(Id(bit), DatatypeControl(
        "inner", 2, bit, rows, (Id(rows), swap_cell),
    ))
    update_cell = TenTerm(TenTerm(H(0, q), Id(q)), Id(q))
    update_row = TenTerm(update_cell, Id(row))
    action = TenTerm(Id(bit), TenTerm(Id(bit), update_row))
    return dom, Seq(select_row, select_cell), Seq(action, GlobalPhase(0.37, dom))


def _swaps(leg):
    if isinstance(leg, Seq):
        return (*_swaps(leg.f), *_swaps(leg.g))
    return ((leg.c, leg.i, leg.j),) if isinstance(leg, CSWAP) else ()


def _operator():
    expected = np.zeros((256, 256), dtype=complex)
    scale = np.exp(0.37j) / np.sqrt(2)
    for word in range(256):
        vertex, slot = word >> 7, (word >> 6) & 1
        selected = 1 << (5 - 3 * vertex - slot)
        expected[word, word] = -scale if word & selected else scale
        expected[word ^ selected, word] = scale
    return expected


@pytest.mark.parametrize("materialize", [False, True])
def test_ordered_nested_view_omits_metadata_routes(materialize):
    _, expose, action = _terms()
    scoped = RepresentationScope(expose, action)
    optimized = rewrite_program(scoped)
    assert isinstance(optimized, RepresentationScope)
    assert _swaps(optimized.forward) == ((0, 2, 5), (0, 3, 6), (1, 2, 3))
    np.testing.assert_allclose(
        _full(compile(scoped, materialize=materialize, rewrite=True)),
        _operator(),
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize("materialize", [False, True])
def test_routing_survives_an_enclosing_conjugation(materialize):
    dom, expose, action = _terms()
    inner = RepresentationScope(expose, action)
    body = Z(3, dom)
    # The explicit outer inverse allows the scope seam rules to see the
    # certificate before the inner view is narrowed.
    term = RepresentationScope(Seq(inner, Id(dom)), body)
    optimized = rewrite_program(term)
    assert isinstance(optimized, RepresentationScope)
    assert isinstance(optimized.forward, RepresentationScope)
    assert len(_swaps(optimized.forward.forward)) == 3
    matrix = _operator()
    diag = np.where(np.arange(256) & (1 << 4), -1, 1)
    expected = matrix.conj().T @ (diag[:, None] * matrix)
    np.testing.assert_allclose(
        _full(compile(term, materialize=materialize, rewrite=True)),
        expected,
        atol=1e-12,
        rtol=0,
    )
