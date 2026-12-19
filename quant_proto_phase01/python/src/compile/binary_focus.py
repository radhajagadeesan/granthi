"""Plan a shared focus from certified, placed selector branches."""

from collections.abc import Sequence
from dataclasses import dataclass

from pytket.circuit import Circuit, Command, Op, OpType

from compile.rewrite_cost import _operation_key


_UNSUPPORTED = frozenset({
    OpType.Barrier, OpType.Collapse, OpType.Create, OpType.Discard,
    OpType.Measure, OpType.Reset,
})
Slot = tuple[bool, int]
ActionLayer = tuple[int, tuple, tuple[Slot, ...]]


@dataclass(frozen=True, slots=True)
class _PlacedCommand:
    operation: Op
    wires: tuple[int, ...]
    key: tuple


Action = tuple[_PlacedCommand, ...]


@dataclass(frozen=True, slots=True)
class BinaryFocus:
    route: tuple[tuple[int, int, int], ...]
    action: tuple[tuple[Op, tuple[int, ...]], ...]

    def emit(self, circuit: Circuit) -> None:
        for control, left, right in self.route:
            circuit.CSWAP(control, left, right)
        for operation, wires in self.action:
            circuit.add_gate(operation, wires)
        for control, left, right in reversed(self.route):
            circuit.CSWAP(control, left, right)


def binary_route(
    cells: Sequence[Sequence[int]], tag_wires: Sequence[int],
) -> tuple[tuple[int, int, int], ...]:
    """Route a full chart of equal-width cells in issued address order."""
    # Each level chooses the representative of each subarray. Following
    # these swaps puts the addressed cell in slot zero. The inverse
    # restores the ordering of all residual cells after the local action.
    route = []
    for bit, control in enumerate(reversed(tag_wires)):
        stride = 1 << bit
        for start in range(0, len(cells), 2 * stride):
            route.extend(
                (control, left, right)
                for left, right in zip(cells[start], cells[start + stride], strict=True)
            )
    return tuple(route)


def _place(commands: Sequence[Command], width: int) -> Action | None:
    action = []
    for command in commands:
        qubits = command.qubits
        if (command.op.type in _UNSUPPORTED or len(command.args) != len(qubits)
                or not qubits or len(qubits) != command.op.n_qubits):
            return None
        if any(q.reg_name != "q" or len(q.index) != 1 for q in qubits):
            return None
        wires = tuple(q.index[0] for q in qubits)
        if len(set(wires)) != len(wires) or any(not 0 <= q < width for q in wires):
            return None
        key = _operation_key(command.op, len(wires))
        if key is None:
            return None
        action.append(_PlacedCommand(command.op, wires, key))
    return tuple(action)


def _relative_action(
    action: Action, shared: set[int], support: set[int],
) -> tuple[tuple[ActionLayer, ...], tuple[int, ...]]:
    """Name the cell lanes in payload order and preserve order on each wire."""
    cell = tuple(sorted(support - shared))
    slots = {wire: (False, lane) for lane, wire in enumerate(cell)}
    slots.update((wire, (True, wire)) for wire in shared)
    last_layer: dict[Slot, int] = {}
    relative = []
    for command in action:
        ordered = tuple(slots[wire] for wire in command.wires)
        layer = 1 + max(last_layer.get(slot, 0) for slot in ordered)
        relative.append((layer, command.key, ordered))
        last_layer.update((slot, layer) for slot in ordered)
    # Emission can order independent commands differently at different
    # placements. Sorting a layer only reorders disjoint commands.
    relative.sort(key=lambda entry: (entry[0], entry[2]))
    return tuple(relative), cell


class BinaryFocusBuilder:
    """Match one local action on disjoint cells and fixed shared operands.

    The caller supplies materialized, closed, unitary branches on the same
    payload boundary and checks that their global phases agree. Comparing
    every command with the same identified arguments certifies one common
    body. This does not require a particular operation on the selected cell.
    """

    def __init__(self, payload_width: int) -> None:
        self._width = payload_width
        self._first: Action | None = None
        self._first_support: set[int] = set()
        self._shared: set[int] = set()
        self._signature: tuple[ActionLayer, ...] = ()
        self._cells: list[tuple[int, ...]] = []
        self._selected: set[int] = set()

    def add(self, commands: Sequence[Command]) -> bool:
        action = _place(commands, self._width)
        if not action:
            return False
        support = {wire for command in action for wire in command.wires}
        if self._first is None:
            self._first = action
            self._first_support = support
            return True

        if not self._cells:
            self._shared = self._first_support & support
            self._signature, first = _relative_action(
                self._first, self._shared, self._first_support
            )
            if not first:
                return False
            self._cells.append(first)
            self._selected.update(first)

        signature, cell = _relative_action(action, self._shared, support)
        if self._selected.intersection(cell) or signature != self._signature:
            return False
        self._cells.append(cell)
        self._selected.update(cell)
        return True

    def plan(
        self, tag_wires: Sequence[int], payload_wires: Sequence[int],
    ) -> BinaryFocus | None:
        placed = (*tag_wires, *payload_wires)
        if (self._first is None or not tag_wires or
                len(self._cells) != 1 << len(tag_wires) or
                len(payload_wires) != self._width or len(set(placed)) != len(placed)):
            return None

        cells = tuple(tuple(payload_wires[wire] for wire in cell) for cell in self._cells)
        action = tuple(
            (command.operation, tuple(payload_wires[wire] for wire in command.wires))
            for command in self._first
        )
        return BinaryFocus(binary_route(cells, tag_wires), action)
