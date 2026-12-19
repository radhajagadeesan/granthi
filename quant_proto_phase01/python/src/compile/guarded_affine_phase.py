"""Hoist a certified affine round trip through stable coherent guards."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from pytket.circuit import Circuit, Command, Op, OpType, QControlBox

from compile.guarded_basis import Guard, _unwrap


# Native controlled gates use the same all-one convention as QControlBox.
# Reading these gates and the exact H-X-H identity uses no matrix extraction.
_CONTROLLED = {
    OpType.CX: (OpType.X, 1),
    OpType.CCX: (OpType.X, 2),
    OpType.CH: (OpType.H, 1),
    OpType.CSWAP: (OpType.SWAP, 1),
    OpType.CZ: (OpType.Z, 1),
    OpType.CS: (OpType.S, 1),
    OpType.CSdg: (OpType.Sdg, 1),
    OpType.CU1: (OpType.U1, 1),
    OpType.CRz: (OpType.Rz, 1),
}
_PHASES = frozenset({OpType.Z, OpType.S, OpType.Sdg, OpType.T, OpType.Tdg, OpType.U1, OpType.Rz})
_AFFINE = frozenset({OpType.X, OpType.SWAP})


@dataclass(frozen=True, slots=True)
class _Placed:
    op: Op
    wires: tuple[int, ...]
    guard: Guard

    @property
    def touched(self) -> tuple[int, ...]:
        return (*self.wires, *(wire for wire, _ in self.guard))


def _placed(command: Command, wire_map: Callable[[int], int]) -> _Placed | None:
    wires = tuple(wire_map(qubit.index[0]) for qubit in command.qubits)
    op, wires, guard = _unwrap(command.op, wires, ())
    if op.type in _CONTROLLED or op.type == OpType.CnX:
        kind, n = (OpType.X, len(wires) - 1) if op.type == OpType.CnX else _CONTROLLED[op.type]
        guard += tuple((wire, True) for wire in wires[:n])
        op, wires = Op.create(kind, op.params), wires[n:]
    if op.type not in _PHASES | _AFFINE | {OpType.H}:
        return None
    result = _Placed(op, wires, guard)
    return result if len(set(result.touched)) == len(result.touched) else None


def _pull_common_guards(gates: list[_Placed]) -> tuple[Guard, list[_Placed]]:
    # Every constituent of the branch has this guard. Distinct placement
    # excludes these controls from the remaining actions' targets.
    common = tuple(atom for atom in gates[0].guard if all(atom in gate.guard for gate in gates[1:]))
    return common, [replace(gate, guard=tuple(atom for atom in gate.guard if atom not in common))
                    for gate in gates]


def _phases(gates: list[_Placed]) -> list[_Placed] | None:
    """Read H-X-H on a target even if disjoint commands are interleaved."""
    next_touch = {}
    next_target = {}
    for index in reversed(range(len(gates))):
        gate = gates[index]
        if gate.op.type in (OpType.H, OpType.X):
            next_target[index] = next_touch.get(gate.wires[0])
        next_touch.update((wire, index) for wire in gate.touched)

    paired = set()
    for index, gate in enumerate(gates):
        if index in paired or gate.op.type != OpType.H:
            continue
        middle = next_target[index]
        if (gate.guard or middle is None or gates[middle].wires != gate.wires
                or gates[middle].op.type != OpType.X):
            return None
        end = next_target[middle]
        if end is None or gates[end] != gate:
            return None
        paired.update((index, end))
        gates[middle] = replace(gates[middle], op=Op.create(OpType.Z))
    return [gate for index, gate in enumerate(gates) if index not in paired]


def _restores_basis(gates: list[_Placed]) -> bool:
    """Certify that the non-diagonal gates compose to the identity."""
    touched = dict.fromkeys(wire for gate in gates for wire in gate.touched)
    inputs = {wire: 1 << index for index, wire in enumerate(touched)}
    constant = 1 << len(inputs)
    rows = inputs.copy()
    for gate in gates:
        if gate.op.type in _PHASES:
            continue
        if gate.op.type == OpType.X and len(gate.guard) <= 1:
            if gate.guard:
                control, value = gate.guard[0]
                rows[gate.wires[0]] ^= rows[control] ^ (0 if value else constant)
            else:
                rows[gate.wires[0]] ^= constant
        elif gate.op.type == OpType.SWAP and not gate.guard:
            a, b = gate.wires
            rows[a], rows[b] = rows[b], rows[a]
        else:
            return False
    return rows == inputs


def emit_guarded_affine_phase(
    circuit: Circuit, commands: Sequence[Command], wire_map: Callable[[int], int], guard: Guard,
) -> bool:
    """Emit the phase-only controlled action with its affine changes unguarded.

    Outside the exact word, the unguarded gates compose to the identity on
    the full carrier. Inside it, they follow the original local wire order.
    Scalar branch phases remain with the caller.
    """
    if not commands or not guard:
        return False
    fixed = {wire for wire, _ in guard}
    if len(fixed) != len(guard):
        return False
    gates = []
    for command in commands:
        gate = _placed(command, wire_map)
        if gate is None or not fixed.isdisjoint(gate.touched):
            return False
        gates.append(gate)
    common, gates = _pull_common_guards(gates)
    phases = _phases(gates)
    if (phases is None or not any(gate.op.type in _PHASES for gate in phases)
            or not (len(phases) < len(gates) or any(gate.op.type in _AFFINE for gate in phases))
            or not _restores_basis(phases)):
        return False

    for gate in phases:
        controls = gate.guard if gate.op.type in _AFFINE else (*guard, *common, *gate.guard)
        if controls:
            wires, states = zip(*controls, strict=True)
            box = QControlBox(gate.op, len(wires), states)
            circuit.add_qcontrolbox(box, [*wires, *gate.wires])
        else:
            circuit.add_gate(gate.op, gate.wires)
    return True
