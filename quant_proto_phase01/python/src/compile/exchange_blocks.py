"""Synthesis candidates for regions of guarded, exact wire exchanges.

All information comes from placed gates, including the action on unused
words. There is no assumption about an address type, layout or caller.
"""
from pytket.circuit import Circuit, Command, Op, OpType, QControlBox

from compile.guarded_basis import _unwrap


def _step(cmd):
    wires = tuple(q.index[0] for q in cmd.qubits)
    op, targets, guard = _unwrap(cmd.op, wires, ())
    if op.type == OpType.X and not guard:
        return (), targets
    if op.type == OpType.CSWAP:
        return guard + ((targets[0], True),), targets[1:]
    if op.type == OpType.SWAP:
        return guard, targets
    return None


def regions(commands):
    """A flip, phase, or unknown operation delimits a region."""
    start, steps, multi = 0, [], False
    for i, cmd in enumerate(commands):
        step = _step(cmd)
        if step is None:
            if multi:
                yield start, i, steps
            start, steps, multi = i + 1, [], False
        else:
            steps.append(step)
            multi |= len(step[0]) > 1
    if multi:
        yield start, len(commands), steps


def _normalize(steps):
    # Pull unconditional wiring to the end. Track signs on stable controls.
    # A bit written by a conditional move cannot select a later move here.
    place, neg, touched, controls = {}, set(), set(), {}
    moves, tail = [], []
    for guard, targets in steps:
        if len(targets) == 1:
            q, = targets
            neg.symmetric_difference_update([place.get(q, q)])
            continue
        i, j = targets
        a, b = place.get(i, i), place.get(j, j)
        if not guard:
            place[i], place[j] = b, a
            tail.append(((), targets))
            continue
        if a in neg or b in neg:
            return None
        touched.update((a, b))
        word = []
        for q, sign in guard:
            bit = place.get(q, q)
            controls.setdefault(bit, len(controls))
            word.append((bit, bool(sign) != (bit in neg)))
        moves.append((word, a, b))
    if touched.intersection(controls):
        return None
    tail[:0] = [((), (q,)) for q in sorted(neg)]
    return moves, tuple(controls), tail


def _lookup(moves, bits):
    # Bounded check over the selector only. Data lines are distinct tokens.
    # Sparse selectors retain the exact local implementation.
    if len(bits) > len(moves).bit_length() + 1 or len(moves) << len(bits) > 1 << 20:
        return None
    masks = {q: 1 << i for i, q in enumerate(reversed(bits))}
    tests = [(sum(masks[q] for q, _ in guard),
              sum(masks[q] for q, pos in guard if pos), a, b)
             for guard, a, b in moves]
    pivot, pairs = None, []
    for word in range(1 << len(bits)):
        out = {}
        for mask, code, a, b in tests:
            if word & mask == code:
                out[a], out[b] = out.get(b, b), out.get(a, a)
        pair = {i for i, v in out.items() if v != i}
        pairs.append(pair)
        if pair:
            if len(pair) != 2:
                return None
            pivot = pair if pivot is None else pivot & pair
            if not pivot:
                return None
    if pivot is None:
        return []
    root = min(pivot)
    cells = [next(iter(p - {root})) if p else None for p in pairs]
    actions = []
    def split(guard, cells):
        # A total injective suffix selects one line by an exchange tree.
        # The prefix controls only the central exchange. All other words
        # see the route immediately followed by its inverse.
        if len(set(cells)) == 1:
            if cells[0] is not None:
                actions.append((guard, (cells[0], root)))
        elif None not in cells and len(set(cells)) == len(cells):
            path = []
            for bit in reversed(bits[len(guard):]):
                path.extend((((bit, True),), pair)
                            for pair in zip(cells[::2], cells[1::2]))
                cells = cells[::2]
            actions.extend(path)
            actions.append((guard, (cells[0], root)))
            actions.extend(reversed(path))
        else:
            mid = len(cells) // 2
            bit = bits[len(guard)]
            split(guard + ((bit, False),), cells[:mid])
            split(guard + ((bit, True),), cells[mid:])
    split((), cells)
    return actions


def alternatives(steps):
    yield steps
    data = _normalize(steps)
    if data is not None:
        moves, bits, tail = data
        block = _lookup(moves, bits)
        if block is not None:
            yield block + tail


# A single selector has a stronger lowering than the multi-bit lookup
# above. Every pair of permutations qualifies, with no common pivot.
def _binary_step(cmd):
    """A selector toggle or a Fredkin with a known control polarity."""
    op = cmd.op
    if op.type == OpType.X:
        return cmd.qubits[0], None
    if op.type == OpType.CSWAP:
        return cmd.qubits[0], True
    if (isinstance(op, QControlBox) and op.get_n_controls() == 1
            and op.get_op().type == OpType.SWAP):
        return cmd.qubits[0], bool(op.get_control_state())
    return None, None


def _relative_route(block, tag, fixed, cost):
    """Synthesize P0 after a positive-controlled P0^-1 P1.

    Number only the touched targets. A selector X changes the sense of
    subsequent tests. Reproduce its net parity even for an unmatched X.
    """
    from backends.materialize import swaps_for_perm
    from core.perm import WirePerm, compose, inverse

    targets = {}
    arms = ([], [])
    flipped = False
    boxed = False
    for cmd, sense in block:
        if sense is None:
            flipped = not flipped
            continue
        boxed |= cmd.op.type == OpType.QControlBox
        q, r = cmd.qubits[1:]
        a = targets.setdefault(q, len(targets))
        b = targets.setdefault(r, len(targets))
        branch = int(sense != flipped)
        arms[branch].append((a, b))

    def permutation(pairs):
        order = list(range(len(targets)))
        for i, j in pairs:
            order[i], order[j] = order[j], order[i]
        return WirePerm(order)

    zero, one = map(permutation, arms)
    relative = swaps_for_perm(compose(inverse(zero), one))
    if not boxed and len(relative) + int(flipped) >= len(block):
        return None
    wires = list(targets)
    swap = Op.create(OpType.SWAP)
    fredkin = Op.create(OpType.CSWAP)
    gates = [Command(fredkin, [tag, wires[a], wires[b]]) for a, b in relative]
    if flipped:
        gates.append(Command(Op.create(OpType.X), [tag]))
    # The following swaps enter the normal wire-assignment pass. With
    # fixed pins, charging all of them bounds the extra terminal cost by
    # subadditivity of transposition distance. With free pins they cost zero.
    tail = [Command(swap, [wires[a], wires[b]]) for a, b in swaps_for_perm(zero)]
    try:
        before = cost.rank((cmd for cmd, _ in block), 0)
        after = cost.rank(gates + tail if fixed else gates, 0)
    except (RuntimeError, ValueError):
        return None
    return gates + tail if after < before else None


class PlacedExchanges:
    """Append-only local instructions in physical order, including boundaries.

    A placement is evidence for exactly one circuit. Keep the actual operation
    as well as its arguments, so a payload gate between two routing regions
    neither disappears nor forces a topological walk over the entire circuit.
    Opaque emitters may bypass the recorder. In that case the count check
    fails and pytket remains authoritative. Phases stay on the circuit.
    """
    def __init__(self, circuit):
        self.circuit = circuit
        self.steps = []

    def gate(self, circuit, op, wires):
        circuit.add_gate(op, list(wires))
        if circuit is self.circuit:
            self.steps.append((op, tuple(wires)))

    def native(self, circuit, kind, wires, *params):
        self.gate(circuit, Op.create(kind, list(params)), wires)

    def emit(self, circuit, tag, left, right):
        self.native(circuit, OpType.CSWAP, (tag, left, right))

    def append(self, circuit, child):
        """Keep only direct appends in the same physical numbering."""
        circuit.append(child.circuit)
        if circuit is self.circuit:
            self.steps.extend(child.steps)

    def attach(self, circuit, block, wires, adjoint):
        """Follow the embedding of an already placed subcircuit."""
        if circuit is not self.circuit:
            return
        steps = reversed(block.steps) if adjoint else block.steps
        self.steps.extend((op.dagger if adjoint else op, tuple(wires[i] for i in qs))
                          for op, qs in steps)

    def complete(self, circuit):
        # Emitters append only. Any other operation invalidates the trace.
        return circuit is self.circuit and len(self.steps) == circuit.n_gates

    def commands(self, circuit):
        if not self.complete(circuit):
            return circuit.get_commands()
        wires = circuit.qubits
        return [Command(op, [wires[i] for i in qs]) for op, qs in self.steps]


def factor_binary(circuit, *, fixed, placed=None):
    """Factor maximal adjacent runs of exact exchanges on one Boolean.

    Gates on other controls, multi-controls, payload edits, phases and
    opaque operations end the run. No type, basis enumeration or scratch
    is needed. Run before finish_wiring so placement evidence moves once.
    """
    from compile.rewrite_cost import NativeCost

    if not (circuit.n_gates_of_type(OpType.QControlBox)
            or circuit.n_gates_of_type(OpType.CSWAP)):
        return circuit
    if (circuit.n_bits or circuit.created_qubits or circuit.discarded_qubits
            or circuit.n_gates_of_type(OpType.Barrier)
            or any(a != b for a, b in circuit.implicit_qubit_permutation().items())):
        return circuit
    commands = placed.commands(circuit) if placed is not None else circuit.get_commands()
    costs = NativeCost()
    replacements = {}
    start = 0
    while start < len(commands):
        tag, _ = _binary_step(commands[start])
        if tag is None:
            start += 1
            continue
        i, block, count = start, [], 0
        while i < len(commands):
            control, sense = _binary_step(commands[i])
            if control is None or control != tag:
                break
            block.append((commands[i], sense))
            count += sense is not None
            i += 1
        if count:
            alt = _relative_route(block, tag, fixed, costs)
            if alt is not None:
                replacements[start] = i, alt
        start = i
    if not replacements:
        return circuit
    out = Circuit()
    for q in circuit.qubits:
        out.add_qubit(q)
    out.add_phase(circuit.phase)
    i = 0
    while i < len(commands):
        if i in replacements:
            i, gates = replacements[i]
            for cmd in gates:
                out.add_gate(cmd.op, cmd.qubits)
        else:
            cmd = commands[i]
            out.add_gate(cmd.op, cmd.qubits)
            i += 1
    return out
