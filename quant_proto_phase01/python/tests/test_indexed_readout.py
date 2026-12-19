"""Independent whole-carrier checks for structurally certified live reads."""

import numpy as np
import pytest

from compile.indexed_readout import _bit_carrier, rewrite_indexed_readout
from compile.routed_scopes import _NotRouting, _permutation, _wire_term
from compile.to_pytket import compile
from core.perm import WirePerm
from lang.terms import (
    CX, DatatypeControl, GlobalPhase, Id, Inverse, RepresentationScope, Seq, TagPerm, TenTerm, X,
)
from lang.types import Ten, Unit, build_plus_tree, width
from tests.test_binary_focus_routing import (
    _addressed, _expected_monomial, _monomial_columns, _native_counts, _routed,
)


_BIT = _bit_carrier(1)
_CARRIER = _bit_carrier(7)
_ADDRESS = (4, 1)
_CELLS = (0, 2, 3, 5)
_TARGET = 6


def _pure_permutation(term, dom, cod):
    try:
        order, read = _permutation(term, dom, cod, {})
    except _NotRouting:
        return None
    return order if read.selector is None else None


def _charts(cells=_CELLS):
    for cell in cells:
        wires = list(range(7))
        wires[0], wires[cell] = cell, 0
        yield WirePerm(wires)


def _rewrite(body, charts=None):
    return rewrite_indexed_readout(
        _CARRIER, _CARRIER, body, _ADDRESS,
        tuple(_charts() if charts is None else charts), _pure_permutation, _wire_term,
    )


def _check_lookup(term, materialize, rewrite):
    circuit = _routed(compile(term, materialize=materialize, rewrite=rewrite))
    words = np.arange(128)
    key = 2 * ((words >> 2) & 1) + ((words >> 5) & 1)
    chosen = np.array(_CELLS)[key]
    expected = words ^ ((words >> (6 - chosen)) & 1)
    rows, phases = _monomial_columns(circuit)
    np.testing.assert_array_equal(rows, expected)
    np.testing.assert_allclose(phases, 1, atol=1e-12, rtol=0)
    assert circuit.n_qubits == 7
    return _native_counts(circuit)


@pytest.mark.parametrize("materialize", [False, True])
def test_live_indexed_xor_keeps_every_address_and_source_bit(materialize):
    # This action reads the staged source once through an ordinary two-arm
    # conditional. Independent controls are scattered and ordered (4, 1).
    grouped = Ten(Ten(_BIT, _BIT), _bit_carrier(5))
    target_first = _wire_term(
        _CARRIER, WirePerm((0, _TARGET, 1, 2, 3, 4, 5)), grouped,
    )
    xor = DatatypeControl("toggle", 2, _BIT, _BIT, (Id(_BIT), TagPerm((1, 0), _BIT)))
    action = RepresentationScope(
        target_first,
        TenTerm(xor, Id(_bit_carrier(5))),
    )
    candidate = _rewrite(action)
    assert candidate is not None
    assert _check_lookup(candidate, materialize, rewrite=False) == (35, 35)


def _controlled_layout(control, exchanges):
    payload = _CARRIER.right
    rest = tuple(wire for wire in range(7) if wire != control)
    placement = _wire_term(_CARRIER, WirePerm((control, *rest)))
    moved = list(range(width(payload)))
    for left, right in exchanges:
        a, b = rest.index(left), rest.index(right)
        moved[a], moved[b] = b, a
    selected = DatatypeControl(
        "route", 2, _BIT, payload, (Id(payload), _wire_term(payload, WirePerm(moved))),
    )
    return Seq(placement, selected, Inverse(placement))


@pytest.mark.parametrize("materialize", [False, True])
def test_ordered_views_offer_indexed_xor_to_the_cost_guard(materialize):
    high = _controlled_layout(_ADDRESS[0], ((0, 3), (2, 5)))
    low = _controlled_layout(_ADDRESS[1], ((0, 2),))
    lookup = RepresentationScope(Seq(high, low), CX(0, _TARGET, _CARRIER))
    _check_lookup(lookup, materialize, rewrite=False)
    assert _check_lookup(lookup, materialize, rewrite=True) == (35, 35)


@pytest.mark.parametrize("key_width", [1, 3])
def test_indexed_readout_accepts_other_complete_binary_keys(key_width):
    cell_count = 1 << key_width
    payload = tuple(range(key_width, key_width + cell_count))
    target = payload[-1] + 1
    carrier = _bit_carrier(target + 1)
    charts = []
    for wire in payload:
        placed = list(range(target + 1))
        placed[key_width], placed[wire] = wire, key_width
        charts.append(WirePerm(placed))
    readout = rewrite_indexed_readout(
        carrier, carrier, CX(key_width, target, carrier), tuple(range(key_width)),
        tuple(charts), _pure_permutation, _wire_term,
    )
    assert readout is not None
    circuit = _routed(compile(readout, materialize=False, rewrite=False))
    words = np.arange(1 << (target + 1))
    chosen = key_width + (words >> (cell_count + 1))
    rows, phases = _monomial_columns(circuit)
    np.testing.assert_array_equal(rows, words ^ ((words >> (target - chosen)) & 1))
    np.testing.assert_allclose(phases, 1, atol=1e-12, rtol=0)


def test_indexed_xor_declines_phase_and_aliasing():
    xor = CX(0, _TARGET, _CARRIER)
    assert _rewrite(xor) is not None
    assert _rewrite(Seq(xor, GlobalPhase(0.31, _CARRIER))) is None
    assert _rewrite(CX(0, _ADDRESS[0], _CARRIER)) is None
    assert _rewrite(CX(_ADDRESS[0], _TARGET, _CARRIER)) is None
    assert _rewrite(xor, _charts((0, 2, 3, 0))) is None
    changed_target = WirePerm((5, 1, 2, 3, 6, 0, 4))
    assert _rewrite(xor, (*tuple(_charts())[:3], changed_target)) is None
    padded = Ten(build_plus_tree([Unit()] * 3), _bit_carrier(5))
    assert rewrite_indexed_readout(
        padded, padded, CX(2, _TARGET, padded), _ADDRESS, tuple(_charts()),
        _pure_permutation, _wire_term,
    ) is None


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("size, expected_cost", [(2, (9, 9)), (4, (35, 35)), (8, (113, 126))])
def test_closed_indexed_xor_competes_with_binary_routing(size, expected_cost, materialize):
    selector = _addressed(size, 1, "read")
    expected = _expected_monomial(size, 1, "read")
    for rewrite in (False, True):
        circuit = _routed(compile(selector, materialize=materialize, rewrite=rewrite))
        assert 1 << circuit.n_qubits == len(expected)
        destinations, phases = _monomial_columns(circuit)
        np.testing.assert_array_equal(destinations, expected)
        np.testing.assert_allclose(phases, 1, atol=1e-12, rtol=0)
        if rewrite:
            assert _native_counts(circuit) == expected_cost


@pytest.mark.parametrize("materialize", [False, True])
def test_closed_indexed_xor_uses_affine_actions_and_retains_relative_phase(materialize):
    size = 4
    lanes = 2
    payload = _bit_carrier((size + 1) * lanes)
    positions = (2, 0, 3, 1)
    branches = []
    for address, cell in enumerate(positions):
        first = cell * lanes
        target = size * lanes
        read_first = CX(first, target, payload)
        if address == 1:
            # The same local action written in a different affine basis.
            read_first = Seq(X(first, payload), read_first, X(first, payload), X(target, payload))
        phase = 0.37 if address == 2 else 0.0
        branches.append(Seq(read_first, CX(first + 1, target + 1, payload), GlobalPhase(phase, payload)))
    selector = DatatypeControl("read packed cell", size, build_plus_tree([Unit()] * size), payload,
                               tuple(branches))
    input_words = np.arange(1 << (2 + width(payload)))
    address = input_words >> width(payload)
    source_offset = (size - 1 - np.array(positions)[address]) * lanes + lanes
    expected_words = input_words ^ ((input_words >> source_offset) & 3)
    expected_phases = np.exp(1j * np.where(address == 2, 0.37, 0.0))
    result = compile(selector, materialize=materialize, rewrite=True, explain=True)
    assert any("Indexed XOR read" in line for line in result.log)
    circuit = _routed(result)
    assert circuit.n_qubits == 2 + width(payload)
    actual_words, actual_phases = _monomial_columns(circuit)
    np.testing.assert_array_equal(actual_words, expected_words)
    np.testing.assert_allclose(actual_phases, expected_phases, atol=1e-12, rtol=0)
