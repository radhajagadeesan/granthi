"""Check addressed focus on the full carrier, including phase and padding."""

from itertools import product

import numpy as np
import pytest
from pytket.circuit import OpType
from pytket.passes import AutoRebase, DecomposeBoxes

from backends.materialize import apply_swaps, swaps_for_perm
from compile.to_pytket import compile, compile_with_artifacts
from lang.terms import (
    CX, DatatypeControl, GlobalPhase, H, Id, RepresentationScope, Seq, TenTerm, TwistTen, X,
)
from lang.types import Q, Ten, Unit, build_plus_tree
from tests.test_routed_scope_rewrite import _full, _selector, _wire_swap


_QUBIT = Q()
_HADAMARD = np.array([[1, 1], [1, -1]]) / np.sqrt(2)


def _tensor(factors):
    result = factors[-1]
    for factor in reversed(factors[:-1]):
        result = Ten(factor, result)
    return result


def _addressed(size, lanes, action, *, phased=False, mixed=False,
               positions=None, common_phase=0.0):
    cell = _tensor([_QUBIT] * lanes)
    cells = _tensor([cell] * size)
    payload = cells if action == "hadamard" else Ten(cells, cell)
    branches = []
    order = range(size) if positions is None else positions
    for address, position in enumerate(order):
        first = position * lanes
        if action == "swap":
            moves = tuple(
                _wire_swap(payload, first + lane, size * lanes + lane)
                for lane in range(lanes)
            )
            branch = moves[0] if len(moves) == 1 else Seq(*moves)
        elif action == "read":
            branch = CX(first, size * lanes, payload)
        elif mixed and address == 1:
            branch = X(first, payload)
        else:
            branch = H(first, payload)
        phase = common_phase + (0.37 if phased and address == 1 else 0.0)
        if phase:
            branch = Seq(branch, GlobalPhase(phase, payload))
        branches.append(branch)
    return DatatypeControl(
        "indexed_cell", size, build_plus_tree([Unit()] * size), payload, tuple(branches)
    )


def _routed(result):
    circuit = result.circuit.copy()
    apply_swaps(circuit, swaps_for_perm(result.perm))
    return circuit


def _monomial_columns(circuit):
    """Propagate all basis words through the native gates, recording phase."""
    width = circuit.n_qubits
    qubit_index = {qubit: index for index, qubit in enumerate(circuit.qubits)}
    destinations = np.arange(1 << width)
    phases = np.full(len(destinations), np.exp(1j * np.pi * float(circuit.phase)))
    for command in circuit.get_commands():
        masks = [1 << (width - 1 - qubit_index[wire]) for wire in command.qubits]
        local = np.zeros_like(destinations)
        for mask in masks:
            local = (local << 1) | ((destinations & mask) != 0)
        columns = command.op.get_unitary()[:, local]
        rows = np.argmax(np.abs(columns), axis=0)
        amplitudes = columns[rows, np.arange(len(rows))]
        np.testing.assert_allclose(np.abs(amplitudes), 1, atol=1e-12, rtol=0)
        phases *= amplitudes
        destinations &= ~sum(masks)
        for index, mask in enumerate(reversed(masks)):
            destinations |= ((rows & (1 << index)) != 0) * mask
    return destinations, phases


def _expected_monomial(size, lanes, action):
    address_bits = (size - 1).bit_length()
    width = address_bits + (size + 1) * lanes
    before = np.arange(1 << width)
    address = before >> ((size + 1) * lanes)
    after = before.copy()
    active = address < size
    for lane in range(lanes):
        source_bit = address_bits + np.minimum(address, size - 1) * lanes + lane
        source_mask = 1 << (width - 1 - source_bit)
        target_mask = 1 << (lanes - 1 - lane)
        if action == "read":
            condition = active & ((before & source_mask) != 0)
            after[condition] ^= target_mask
        else:
            different = ((before & source_mask) != 0) != ((before & target_mask) != 0)
            condition = active & different
            after[condition] ^= (source_mask | target_mask)[condition]
    return after


def _native_counts(circuit):
    rebased = circuit.copy()
    DecomposeBoxes().apply(rebased)
    AutoRebase({OpType.CX, OpType.TK1}, allow_swaps=False).apply(rebased)
    return rebased.n_gates_of_type(OpType.CX), rebased.n_gates_of_type(OpType.TK1)


@pytest.mark.parametrize("materialize,rewrite", product((False, True), repeat=2))
@pytest.mark.parametrize(
    "size,lanes,action",
    [(2, 1, "swap"), (4, 1, "swap"), (8, 1, "swap"), (4, 2, "swap"), (4, 1, "read")],
)
def test_complete_addressed_operation(size, lanes, action, materialize, rewrite):
    selector = _addressed(size, lanes, action)
    circuit = _routed(compile(selector, materialize=materialize, rewrite=rewrite))
    assert circuit.n_qubits == (size - 1).bit_length() + (size + 1) * lanes
    destinations, phases = _monomial_columns(circuit)
    np.testing.assert_array_equal(destinations, _expected_monomial(size, lanes, action))
    np.testing.assert_allclose(phases, 1, atol=1e-12, rtol=0)
    if rewrite:
        if (size, lanes, action) == (4, 1, "swap"):
            assert _native_counts(circuit) == (51, 54)
        elif size >= 4:
            flat = _routed(compile(selector, materialize=materialize, rewrite=False))
            assert _native_counts(circuit)[0] < _native_counts(flat)[0]


@pytest.mark.parametrize("materialize", [False, True])
def test_route_survives_typed_scope(materialize):
    size = 4
    payload = _tensor([_QUBIT] * (size + 1))
    forward = _selector(size, payload, tuple(range(size)))
    body = TenTerm(Id(forward.dt_rep), _wire_swap(payload, 0, size))
    result = compile(RepresentationScope(forward, body), materialize=materialize, rewrite=True)
    circuit = _routed(result)
    destinations, phases = _monomial_columns(circuit)
    np.testing.assert_array_equal(destinations, _expected_monomial(size, 1, "swap"))
    np.testing.assert_allclose(phases, 1, atol=1e-12, rtol=0)
    assert _native_counts(circuit) == (51, 54)


@pytest.mark.parametrize("materialize", [False, True])
def test_typed_scope_routes_a_gateful_action(materialize):
    size = 4
    remainder = _tensor([_QUBIT] * (size - 1))
    payload = Ten(_QUBIT, remainder)
    forward = _selector(size, payload, tuple(range(size)))
    action = Seq(H(0, _QUBIT), GlobalPhase(0.37, _QUBIT))
    body = TenTerm(Id(forward.dt_rep), TenTerm(action, Id(remainder)))
    scope = RepresentationScope(forward, body)
    reference = compile(scope, materialize=materialize)
    result = compile(scope, materialize=materialize, rewrite=True)
    np.testing.assert_allclose(_full(result), _full(reference), atol=1e-12, rtol=0)
    assert _native_counts(_routed(result))[0] < _native_counts(_routed(reference))[0]


@pytest.mark.parametrize("materialize,rewrite", product((False, True), repeat=2))
@pytest.mark.parametrize("size,phased,mixed", [(4, False, False), (4, True, False),
                                              (3, True, False), (4, False, True)])
def test_addressed_action_with_phase_and_padding(size, phased, mixed, materialize, rewrite):
    selector = _addressed(size, 1, "hadamard", phased=phased, mixed=mixed)
    width = (size - 1).bit_length() + size
    expected = np.zeros((1 << width, 1 << width), dtype=complex)
    for source in range(1 << width):
        address = source >> size
        if address >= size:
            expected[source, source] = 1
            continue
        selected = 1 << (size - 1 - address)
        if mixed and address == 1:
            expected[source ^ selected, source] = 1
            continue
        bit = int(bool(source & selected))
        amplitude = np.exp(0.37j) if phased and address == 1 else 1
        expected[source, source] = amplitude * _HADAMARD[bit, bit]
        expected[source ^ selected, source] = amplitude * _HADAMARD[1 - bit, bit]
    result = compile(selector, materialize=materialize, rewrite=rewrite)
    np.testing.assert_allclose(_full(result), expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("materialize", [False, True])
def test_binary_focus_preserves_common_phase(materialize):
    phase = 0.37
    selector = _addressed(4, 1, "swap", common_phase=phase)
    circuit = _routed(compile(selector, materialize=materialize, rewrite=True))
    destinations, amplitudes = _monomial_columns(circuit)
    np.testing.assert_array_equal(destinations, _expected_monomial(4, 1, "swap"))
    np.testing.assert_allclose(amplitudes, np.exp(1j * phase), atol=1e-12, rtol=0)
    assert _native_counts(circuit) == (51, 54)


@pytest.mark.parametrize("materialize", [False, True])
def test_placed_tag_and_live_spectator(materialize):
    selector = _addressed(4, 1, "swap", positions=(2, 0, 3, 1))
    region = Ten(selector.dt_rep, selector.a_ty)
    term = Seq(TwistTen(_QUBIT, region), TenTerm(selector, H(0, _QUBIT)),
               TwistTen(region, _QUBIT))
    before = compile(term, materialize=materialize)
    after, artifacts = compile_with_artifacts(term, materialize=materialize, rewrite=True)
    np.testing.assert_allclose(_full(after), _full(before), atol=1e-12, rtol=0)
    assert artifacts
    assert _native_counts(_routed(after))[0] == 51
