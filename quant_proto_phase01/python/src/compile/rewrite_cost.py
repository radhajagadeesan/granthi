"""Additive CX/TK1 cost of the emitted circuit, including output routing."""

from pytket.circuit import Circuit, Op, OpType, QControlBox
from pytket.passes import AutoRebase

from backends.materialize import swaps_for_perm


_BASIS = {OpType.CX, OpType.TK1}
_UNITARY_BOXES = {OpType.Unitary1qBox, OpType.Unitary2qBox, OpType.Unitary3qBox}


# Parameter-free gates have the same additive price at every placement.
# A partial histogram never decides a comparison. The command walk remains
# authoritative for other gates, parameters, boxes and deferred pricing.
_FIXED_GATES = ((OpType.CSWAP, 3), (OpType.CX, 2), (OpType.SWAP, 2),
                (OpType.CCX, 3), (OpType.X, 1), (OpType.H, 1),
                (OpType.Z, 1), (OpType.Y, 1), (OpType.S, 1), (OpType.T, 1))


def _fixed_counts(circuit):
    remaining = circuit.n_gates
    counts = []
    for kind, arity in _FIXED_GATES:
        if not remaining:
            return counts
        n = circuit.n_gates_of_type(kind)
        if n:
            counts.append((kind, arity, n))
            remaining -= n
    return None if remaining else counts


class CircuitCost:
    """Score a comparison without expanding either whole circuit.

    Box substitution and rebase with swaps disabled operate locally. Sum
    their costs without running any of the circuit optimization passes.
    Keep counts, rather than decomposed circuits, for repeated operations.
    """

    def __init__(self):
        self._rebase = AutoRebase(_BASIS, allow_swaps=False)
        self._gate_counts = {}
        self._box_costs = {}

    def choose(self, incumbent, *alternatives, placed=False):
        """Keep the cheapest comparable implementation at this boundary.

        Compare emitted CX + TK1 first, then decomposed commands. A box
        need not be cheaper than a longer list of native gates. Exact ties
        keep the incumbent. The alternatives must have the same interface,
        including any branch phase. Placed fragments have no pending route.
        """
        # Price ordinary commands and output routing first. A box with
        # nonnegative cost can only increase this lower bound. Unknown or
        # potentially unsupported operations stay in the mandatory pass.
        pending = []
        for rank, item in enumerate((incumbent, *alternatives)):
            try:
                circuit = item if placed else getattr(item, "circuit", None)
                deferred = []
                if isinstance(circuit, Circuit) and circuit.n_gates_of_type(OpType.ToffoliBox):
                    decomp, gates = self._price(item, placed, deferred)
                else:
                    score = self.score_circuit if placed else self.score
                    decomp, gates = score(item)
                pending.append(((gates, decomp, rank), item, deferred))
            except (RuntimeError, ValueError):
                if rank == 0:
                    return incumbent

        # Rank gives the original tie break, even when a challenger is
        # priced first. Never publish a partial cost or cache one as exact.
        best, winner = None, incumbent
        for bound, item, deferred in sorted(pending, key=lambda entry: entry[0]):
            if best is not None and bound >= best:
                break
            gates, decomp, rank = bound
            try:
                for op, arity in deferred:
                    dc, gc = self._op_cost(op, arity)
                    gates += gc
                    decomp += dc
                    if best is not None and (gates, decomp, rank) >= best:
                        break
                else:
                    best, winner = (gates, decomp, rank), item
            except (RuntimeError, ValueError):
                if rank == 0:
                    return incumbent
        return winner

    def score(self, compiled):
        return self._price(compiled, False, None)

    def _price(self, compiled, placed, deferred):
        if placed:
            return self._commands(compiled, deferred)
        decomposed, rebased = self._commands(compiled.circuit, deferred)
        swaps = len(swaps_for_perm(compiled.perm))
        if swaps:
            decomposed += swaps
            rebased += swaps * self._gate_count(Op.create(OpType.SWAP), 2)
        return decomposed, rebased

    def score_circuit(self, circuit):
        """Score a placed circuit whose output routing is already materialized."""

        return self._commands(circuit, None)

    def _commands(self, circuit, deferred):
        if circuit.n_bits:
            raise RuntimeError("cannot score a circuit with classical bits")

        # Constructing an ordered command list on a wide DAG can dwarf
        # gate synthesis. A complete additive census needs no ordering.
        if isinstance(circuit, Circuit) and circuit.n_gates >= 16:
            counts = _fixed_counts(circuit)
            if counts is not None:
                return circuit.n_gates, sum(
                    n * self._gate_count(Op.create(kind), arity)
                    for kind, arity, n in counts)
        decomposed = rebased = 0
        for command in circuit.get_commands():
            if deferred is not None and command.op.type == OpType.ToffoliBox:
                deferred.append((command.op, len(command.qubits)))
                continue
            local_commands, local_gates = self._op_cost(command.op, len(command.qubits))
            decomposed += local_commands
            rebased += local_gates
        return decomposed, rebased

    def _op_cost(self, op, arity):
        if op.is_gate():
            return 1, self._gate_count(op, arity)

        key = _operation_key(op, arity)
        if key is not None and key in self._box_costs:
            return self._box_costs[key]

        decompose = getattr(op, "get_circuit", None)
        if decompose is None:
            raise RuntimeError(f"could not score operation {op.type} in the CX/TK1 basis")
        cost = self.score_circuit(decompose())
        if key is not None:
            self._box_costs[key] = cost
        return cost

    def _gate_count(self, op, arity):
        if op.type in _BASIS:
            return 1

        key = _operation_key(op, arity)
        count = self._gate_counts.get(key)
        if count is None:
            circuit = Circuit(arity).add_gate(op, list(range(arity)))
            self._rebase.apply(circuit)
            count = circuit.n_gates
            accounted = sum(circuit.n_gates_of_type(kind) for kind in _BASIS)
            if count != accounted:
                raise RuntimeError(f"could not score gate {op.type} in the CX/TK1 basis")
            self._gate_counts[key] = count
        return count


def _operation_key(op, arity):
    """Identify operations with a complete structural description.

    Gate parameters, signed control words, and unitary entries participate
    in exact equality. Opaque operations have no key.
    """
    if op.is_gate():
        return op.type, arity, tuple(op.params)
    if isinstance(op, QControlBox):
        controls = op.get_n_controls()
        base = _operation_key(op.get_op(), arity - controls)
        if base is not None:
            return op.type, tuple(op.get_control_state_bits()), base
    if op.type in _UNITARY_BOXES:
        return op.type, op.get_matrix().tobytes()
    # Other boxes are decomposed locally without assuming a structural key.
    return None


def circuit_cost(compiled):
    """Count decomposed commands and CX/TK1 gates, including output routing."""
    return CircuitCost().score(compiled)
