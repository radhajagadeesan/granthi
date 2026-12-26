"""Static output wiring shared by the emitters and the circuit optimizer.

A result (G, p) implements P G, where p[i] names the output of G read
at logical position i. A controlled SWAP is an operation, never a rename.
"""
from pytket.circuit import Circuit, Command, Op, OpType

from backends.materialize import apply_swaps, swaps_for_perm
from core.perm import WirePerm, compose, identity, inverse


def split_wiring(circuit):
    """Extract unconditional SWAPs and pytket's implicit final permutation.

    This is a single pass over the top-level *unitary* circuit. Leave boxes
    intact: in particular do not look through a control. Preserve phase and
    the actual qubit names. No matrix, even for a large wire permutation.
    """
    n = circuit.n_qubits
    implicit = circuit.implicit_qubit_permutation()
    if (not circuit.n_gates_of_type(OpType.SWAP)
            and all(a == b for a, b in implicit.items())):
        return circuit, identity(n)
    if circuit.n_bits or circuit.created_qubits or circuit.discarded_qubits:
        raise ValueError("wire renaming requires a unitary circuit")
    qs = circuit.qubits
    index = {q: i for i, q in enumerate(qs)}
    lines = list(range(n))
    out = Circuit()
    for q in qs:
        out.add_qubit(q)
    out.add_phase(circuit.phase)
    for cmd in circuit:
        wires = [index[q] for q in cmd.qubits]
        if cmd.op.type == OpType.SWAP:
            a, b = wires
            lines[a], lines[b] = lines[b], lines[a]
        else:
            out.add_gate(cmd.op, [qs[lines[i]] for i in wires])
    # pytket reports input -> output, WirePerm asks output -> input.
    order = [None] * n
    for src, dst in implicit.items():
        order[index[dst]] = lines[index[src]]
    return out, WirePerm(order)


def finish_wiring(circuit, pending, *, fixed):
    """Return executable, remaining assignment, and motion of raw egress.

    Raw egress motion is what must be applied to already issued cut charts.
    Logical output = pending * extracted * executable in both modes.
    """
    if circuit.n_qubits != pending.n:
        raise ValueError("carrier and output assignment have different widths")
    raw, extracted = split_wiring(circuit)
    route = compose(pending, extracted)
    if fixed:
        apply_swaps(raw, swaps_for_perm(route))
        return raw, identity(pending.n), pending
    return raw, route, inverse(extracted)


def logical_matrix(circuit, perm):
    """Read the operator in logical order, including its exact scalar."""
    import numpy as np

    u = circuit.get_unitary()
    if perm == identity(circuit.n_qubits):
        return u
    if perm.n != circuit.n_qubits:
        raise ValueError("incorrect physical permutation width")
    # Only the output (row) bits move.
    return np.transpose(u.reshape((2,) * perm.n + (-1,)),
                        [*perm.new_to_old, perm.n]).reshape(u.shape)


def routed_commands(commands, perm, common=None):
    """Place only the relative permutation behind a coherent control."""
    if common is not None:
        perm = compose(inverse(common), perm)
    if perm == identity(perm.n):
        return commands
    from pytket.circuit import Qubit
    swap = Op.create(OpType.SWAP)
    return [*commands, *(Command(swap, [Qubit(i), Qubit(j)])
                         for i, j in swaps_for_perm(perm))]


def common_route(routes):
    """Choose an output placement for a complete, equally placed selector.

    Minimize the number of relative transpositions over a bounded set of
    candidates. Identity wins ties. Never assume an unused tag is unreachable.
    """
    base = identity(routes[0].n)
    if any(r.n != base.n for r in routes):
        return None
    if all(r == routes[0] for r in routes):
        return routes[0]
    from collections import Counter
    counts = Counter(routes)
    def price(p):
        inv = inverse(p)
        return sum(k * len(swaps_for_perm(compose(inv, r))) for r, k in counts.items())
    return min([base, *(r for r, _ in counts.most_common(8))], key=price)
