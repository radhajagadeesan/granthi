"""Cost of the emitted circuit on a copy, independent of output optimization."""

from pytket.circuit import OpType
from pytket.passes import AutoRebase, DecomposeBoxes

from backends.materialize import apply_swaps, swaps_for_perm


def circuit_cost(compiled):
    """Count decomposed commands and CX/TK1 gates, including output routing."""
    circuit = compiled.circuit.copy()
    apply_swaps(circuit, swaps_for_perm(compiled.perm))
    DecomposeBoxes().apply(circuit)
    decomposed = circuit.n_gates
    AutoRebase({OpType.CX, OpType.TK1}, allow_swaps=False).apply(circuit)
    if any(command.op.type not in {OpType.CX, OpType.TK1}
           for command in circuit.get_commands()):
        raise RuntimeError("could not score circuit in the CX/TK1 basis")
    return decomposed, circuit.n_gates
