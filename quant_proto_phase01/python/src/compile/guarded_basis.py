"""Lower certified basis permutations on the emitter's placed wires.

Only exact basis permutations are recognized here. The calling cut supplies
the ordered placement and the exact classical word for its branch.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from pytket.circuit import Circuit, Command, Op, OpType, QControlBox, ToffoliBox, ToffoliBoxSynthStrat


Guard = tuple[tuple[int, bool], ...]
_FLIPS = frozenset({OpType.X, OpType.CX, OpType.CCX, OpType.CnX})
_EXCHANGES = frozenset({OpType.SWAP, OpType.CSWAP})
_X = Op.create(OpType.X)


@dataclass(frozen=True, slots=True)
class _Flip:
    target: int
    guard: Guard


def sparse_tag_permutation_box(permutation: Sequence[int], width: int) -> ToffoliBox:
    """The box fixes every word omitted from its permutation."""

    def bits(word: int) -> tuple[bool, ...]:
        return tuple(bool(word & (1 << shift)) for shift in reversed(range(width)))

    pairs = [(bits(start), bits(end)) for start, end in enumerate(permutation) if start != end]
    if not pairs:
        # Keep the width of an identity box explicit.
        zero = bits(0)
        pairs.append((zero, zero))
    return ToffoliBox(pairs, ToffoliBoxSynthStrat.Matching)


def _transpose_words(
    start: tuple[bool, ...], end: tuple[bool, ...], wires: tuple[int, ...], guard: Guard,
) -> list[_Flip]:
    """An affine change of coordinates exposes the exchange on one bit."""
    different = [i for i, (a, b) in enumerate(zip(start, end)) if a != b]
    if not different:
        return []
    pivot, *other = different
    compute = [_Flip(wires[i], ((wires[pivot], True),)) for i in other]
    encoded = list(start)
    if start[pivot]:
        for i in other:
            encoded[i] = not encoded[i]
    local = tuple((wire, value) for i, (wire, value) in enumerate(zip(wires, encoded))
                  if i != pivot)
    # The compute and uncompute gates cancel outside the exact-word guard.
    return [*compute, _Flip(wires[pivot], guard + local), *reversed(compute)]


def _exchange(left: int, right: int, guard: Guard) -> tuple[_Flip, _Flip, _Flip]:
    # Conjugating by CX makes SWAP a single flip conditioned on parity.
    # Only that flip needs the outer guard.
    to_right = _Flip(right, ((left, True),))
    return to_right, _Flip(left, guard + ((right, True),)), to_right


def _unwrap(op: Op, wires: tuple[int, ...], guard: Guard) -> tuple[Op, tuple[int, ...], Guard]:
    while isinstance(op, QControlBox):
        n = op.get_n_controls()
        guard += tuple(zip(wires[:n], op.get_control_state_bits()))
        wires = wires[n:]
        op = op.get_op()
    return op, wires, guard


def _distinct(op: Op, wires: tuple[int, ...], guard: Guard) -> bool:
    placed = (*wires, *(wire for wire, _ in guard))
    return len(wires) == op.n_qubits and len(set(placed)) == len(placed)


def _selected_flips(op: Op, wires: tuple[int, ...], guard: Guard) -> list[_Flip] | None:
    """Return the exact action or decline before emitting any gates."""
    if not _distinct(op, wires, guard):
        return None
    op, wires, guard = _unwrap(op, wires, guard)
    if op.type in _FLIPS:
        return [_Flip(wires[-1], guard + tuple((wire, True) for wire in wires[:-1]))]
    if op.type in _EXCHANGES:
        left, right = wires[-2:]
        guard += tuple((wire, True) for wire in wires[:-2])
        return list(_exchange(left, right, guard))
    if isinstance(op, ToffoliBox):
        permutation = op.get_permutation()
        seen = set()
        flips = []
        for first in permutation:
            if first in seen:
                continue
            seen.add(first)
            word = permutation[first]
            while word != first:
                flips.extend(_transpose_words(first, word, wires, guard))
                seen.add(word)
                word = permutation[word]
        return flips
    return None


def _emit_flips(circuit: Circuit, flips: Iterable[_Flip]) -> None:
    for flip in flips:
        if not flip.guard:
            circuit.X(flip.target)
            continue
        wires, values = zip(*flip.guard)
        if all(values):
            if len(wires) == 1:
                circuit.CX(wires[0], flip.target)
            elif len(wires) == 2:
                circuit.CCX(*wires, flip.target)
            else:
                circuit.add_gate(OpType.CnX, [], [*wires, flip.target])
        else:
            # Keep signed controls available to an enclosing branch instead of
            # inserting control-bit flips that it would have to control again.
            box = QControlBox(_X, len(wires), tuple(map(bool, values)))
            circuit.add_qcontrolbox(box, [*wires, flip.target])


def emit_guarded_operation(
    circuit: Circuit, op: Op, wires: Sequence[int], guard: Guard,
) -> bool:
    """Lower a placed instruction if it certifies an exact basis permutation."""
    wires = tuple(wires)
    if not _distinct(op, wires, guard):
        return False
    op, wires, guard = _unwrap(op, wires, guard)
    if guard and isinstance(op, ToffoliBox):
        permutation = op.get_permutation()
        if len(permutation) > 2:
            control_wires, values = zip(*guard)
            atoms = tuple(map(bool, values))
            # Matching can exploit an entire sparse permutation directly.
            # Its extended support stays visible to an enclosing guard.
            pairs = [(atoms + a, atoms + b) for a, b in permutation.items() if a != b]
            if pairs:
                box = ToffoliBox(pairs, ToffoliBoxSynthStrat.Matching)
                circuit.add_toffolibox(box, (*control_wires, *wires))
            return True
    flips = _selected_flips(op, wires, guard)
    if flips is None:
        return False
    _emit_flips(circuit, flips)
    return True


def emit_guarded_commands(
    circuit: Circuit,
    commands: Sequence[Command],
    wire_map: Callable[[int], int],
    guard: Guard,
) -> bool:
    """Lower a whole placed branch while carrying its unconditional wire swaps."""
    if len(commands) == 1:
        command = commands[0]
        placed = tuple(wire_map(qubit.index[0]) for qubit in command.qubits)
        return emit_guarded_operation(circuit, command.op, placed, guard)
    if len({wire for wire, _ in guard}) != len(guard):
        return False
    flips: list[_Flip] = []
    route: dict[int, int] = {}
    controls = {wire for wire, _ in guard}
    for command in commands:
        placed = tuple(wire_map(qubit.index[0]) for qubit in command.qubits)
        wires = tuple(route.get(wire, wire) for wire in placed)
        if command.op.type == OpType.SWAP:
            if controls.intersection(wires) or len(set(wires)) != 2:
                return False
            route.update(zip(placed, reversed(wires)))
            continue
        selected = _selected_flips(command.op, wires, guard)
        if selected is None:
            return False
        flips.extend(selected)

    # The same unconditional route within a branch becomes conditional on exit.
    # Other branches still have their own placements on the shared carrier.
    emitted_positions = set()
    for first in route:
        if first in emitted_positions:
            continue
        emitted_positions.add(first)
        next_wire = route[first]
        previous = first
        while next_wire != first:
            flips.extend(_exchange(previous, next_wire, guard))
            emitted_positions.add(next_wire)
            previous, next_wire = next_wire, route[next_wire]
    _emit_flips(circuit, flips)
    return True


def _shared_swap_order(branches):
    """Group ready exchanges without reordering any individual branch."""
    pending = [list(reversed(branch)) for branch in branches]
    ready = {}
    for word, route in enumerate(pending):
        if route:
            ready.setdefault(route.pop(), []).append(word)
    while ready:
        exchange = max(ready, key=lambda swap: len(ready[swap]))
        words = ready.pop(exchange)
        yield exchange, words
        for word in words:
            route = pending[word]
            if route:
                ready.setdefault(route.pop(), []).append(word)


def _tag_guards(words, tag_wires):
    """Cover a set of exact tag words by disjoint partial bit tests."""
    bits = tuple(1 << i for i in reversed(range(len(tag_wires))))
    full_mask = sum(bits)
    cubes = {(full_mask, word) for word in words}
    for bit in bits:
        for mask, value in tuple(cubes):
            if mask & bit and not value & bit and (mask, value | bit) in cubes:
                cubes.remove((mask, value))
                cubes.remove((mask, value | bit))
                cubes.add((mask ^ bit, value))
    return (
        tuple((wire, bool(value & bit))
              for wire, bit in zip(tag_wires, bits) if mask & bit)
        for mask, value in sorted(cubes)
    )


def xor_branch_targets(commands, width):
    """Read a materialized branch as a translation of the entire carrier."""
    targets = set()
    for command in commands:
        op = command.op
        wires = tuple(qubit.index[0] for qubit in command.qubits)
        if not all(0 <= wire < width for wire in wires):
            return None
        if op.type == OpType.X:
            targets.symmetric_difference_update(wires)
            continue
        if not isinstance(op, ToffoliBox):
            return None

        permutation = op.get_permutation()
        zero = (False,) * len(wires)
        mask = permutation.get(zero, zero)
        if any(mask) and len(permutation) != 1 << len(wires):
            # Omitted words are fixed and a nontrivial translation fixes none.
            return None
        if any(end != tuple(bit ^ flip for bit, flip in zip(start, mask, strict=True))
               for start, end in permutation.items()):
            return None
        targets.symmetric_difference_update(wire for wire, flip in zip(wires, mask, strict=True) if flip)
    return targets


def emit_selector_xors(circuit, branches, tag_wires, payload_wires):
    """Apply the per-bit XOR predicates of a finite selector, fixing padding."""
    words_by_target = {}
    for word, targets in enumerate(branches):
        for target in targets:
            words_by_target.setdefault(target, set()).add(word)

    for target, words in sorted(words_by_target.items()):
        wire = payload_wires[target]
        bias = 0 in words
        bits = tuple(1 << shift for shift in reversed(range(len(tag_wires))))
        mask = sum(bit for bit in bits if (bit in words) != bias)
        if all((word in words) == (bias ^ bool((word & mask).bit_count() & 1))
               for word in range(1 << len(tag_wires))):
            if bias:
                circuit.X(wire)
            for control, bit in zip(tag_wires, bits, strict=True):
                if mask & bit:
                    circuit.CX(control, wire)
        else:
            _emit_flips(circuit, (_Flip(wire, guard) for guard in _tag_guards(words, tag_wires)))


def emit_shared_guarded_swaps(
    circuit: Circuit, branches: Sequence[Sequence[Command]], tag_wires: Sequence[int],
    payload_wires: Sequence[int],
) -> bool:
    """Try sharing exchanges in a closed selector with zero branch phase.

    The supplied commands are already materialized on their branch boundary.
    Check every command before emitting. Tag bits never participate in a
    swap. The circuit on an unused tag word stays identity.
    """
    if not tag_wires or len(branches) > 1 << len(tag_wires):
        return False
    placed = (*tag_wires, *payload_wires)
    if len(set(placed)) != len(placed):
        return False
    routes = []
    for commands in branches:
        route = []
        for command in commands:
            if command.op.type != OpType.SWAP:
                return False
            left, right = (qubit.index[0] for qubit in command.qubits)
            if left == right or not all(0 <= i < len(payload_wires) for i in (left, right)):
                return False
            route.append(tuple(sorted((payload_wires[left], payload_wires[right]))))
        routes.append(route)

    forward = tuple(_shared_swap_order(routes))
    backward = tuple(reversed(tuple(_shared_swap_order(
        [tuple(reversed(route)) for route in routes]
    ))))

    # A common suffix is just as useful as a common prefix. Estimate both
    # schedules by control arity; the rewrite pass checks the circuit cost.
    schedules = [
        [((left, right), tuple(_tag_guards(words, tag_wires)))
         for (left, right), words in order]
        for order in (forward, backward)
        if any(len(words) > 1 for _, words in order)
    ]
    if not schedules:
        return False
    schedule = min(schedules, key=lambda candidate: sum(
        2 + sum(1 + len(guard) for guard in guards) for _, guards in candidate
    ))
    for (left, right), guards in schedule:
        between = _Flip(right, ((left, True),))
        flips = [_Flip(left, guard + ((right, True),)) for guard in guards]
        # Exchange when the parity bit and any one of the disjoint guards
        # are true. The surrounding change of coordinates is shared.
        _emit_flips(circuit, (between, *flips, between))
    return True
