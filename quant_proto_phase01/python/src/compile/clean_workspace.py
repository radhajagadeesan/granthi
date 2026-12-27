"""Unitary synthesis with a private, clean suffix of a completed circuit.

All cut, carrier, and branch placement decisions have already been made.
A region below has an exact signed control on each flip. The intersection
of those controls is a stable selector. Tests never cross a foreign command.
Only the final executable has work wires. Intermediate artifacts never do.
"""

from collections import Counter
from dataclasses import replace
from itertools import permutations

from pytket.circuit import Circuit, Op, OpType, QControlBox, ToffoliBox

from compile.guarded_basis import _Flip, _selected_flips
from compile.rewrite_cost import NativeCost


def _scope(arm):
    """Remove controls on a commuting network and its matching adjoint."""
    h = len(arm) // 2
    if not h or len(arm) % 2 == 0:
        return (), arm
    first, mid, last = arm[:h], arm[h], arm[h + 1:]
    targets = {g.target for g in first}
    if Counter(first) != Counter(last) or any(q in targets for g in first for q, _ in g.guard):
        return (), arm
    # Guard literals shared with the central action may be omitted from
    # the shell only when that shell preserves them. If any is false, the
    # center is identity and the modified outer operations cancel.
    stable = {(q, value) for q, value in mid.guard if q not in targets}
    return tuple(_Flip(g.target, tuple(lit for lit in g.guard if lit not in stable))
                 for g in first), (mid,)


def _and():
    # Relative-phase Toffoli on clean work. Only paired with its exact
    # inverse after the original arguments (including the child) return.
    return (Circuit(3).H(2).T(2).CX(1, 2).Tdg(2).CX(0, 2)
            .T(2).CX(1, 2).Tdg(2).H(2))


_AND = _and()
_UNDO = _AND.dagger()
_X = Op.create(OpType.X)


def _toggle(c, target, guard, work):
    """Use the available conjunctions, then one exact residual gate."""
    controls = [q for q, _ in guard]
    neg = [q for q, sense in guard if not sense]
    for q in neg:
        c.X(q)
    live = []
    for bit in work:
        if len(controls) <= 2:
            break
        left, right, *rest = controls
        live.append([left, right, bit])
        c.add_circuit(_AND, live[-1])
        controls = [bit, *rest]
    if not controls:
        c.X(target)
    elif len(controls) == 1:
        c.CX(controls[0], target)
    elif len(controls) == 2:
        c.CCX(*controls, target)
    else:
        c.add_qcontrolbox(QControlBox(_X, len(controls)), [*controls, target])
    for args in reversed(live):
        c.add_circuit(_UNDO, args)
    for q in reversed(neg):
        c.X(q)


def _plan(n, bits, arms, levels, limit, *, late=True):
    """One clean lifetime per prefix. Siblings borrow the same suffix."""
    # A prefix of length p occupies p - 1 flags. The suffix of the
    # address stays on the exact local control. Never allocate by budget.
    local = 0
    for before, body in arms.values():
        for g in before:
            local = max(local, len(g.guard) - 2)
        for g in body:
            local = max(local, len(g.guard) + len(bits) - levels - 1)
    used = min(limit, levels - 1 + local)
    c = Circuit(n + used)

    signs = {word: dict(word) for word in arms}

    def visit(words, flag, level):
        if not words:
            return
        if level == levels:
            for word in words:
                before, body = arms[word]
                extra = tuple((q, signs[word][q]) for q in bits[level:]) + ((flag, True),)
                work = range(n + level - 1, n + used)
                for g in before:
                    _toggle(c, g.target, g.guard, work)
                for g in body:
                    guard = g.guard + extra if late else extra + g.guard
                    _toggle(c, g.target, guard, work)
                for g in reversed(before):
                    _toggle(c, g.target, g.guard, work)
            return
        bit, child = bits[level], n + level - 1
        c.add_circuit(_AND, [flag, bit, child])
        visit([w for w in words if signs[w][bit]], child, level + 1)
        # (p AND b) XOR p = p AND (NOT b). Restore BEFORE uncomputation.
        c.CX(flag, child)
        visit([w for w in words if not signs[w][bit]], child, level + 1)
        c.CX(flag, child)
        c.add_circuit(_UNDO, [flag, bit, child])

    first = bits[0]
    visit([w for w in arms if signs[w][first]], first, 1)
    c.X(first)
    visit([w for w in arms if not signs[w][first]], first, 1)
    c.X(first)
    return c


_FLIP_KINDS = (OpType.QControlBox, OpType.CnX, OpType.CCX, OpType.CX,
               OpType.ToffoliBox)


def _flip(command):
    """Recognise one placed, exact control word. Keep other operations opaque."""
    op = command.op
    if op.type not in _FLIP_KINDS:
        return None
    if isinstance(op, ToffoliBox) and len(op.get_permutation()) != 2:
        return None
    wires = tuple(q.index[0] for q in command.qubits)
    flips = _selected_flips(op, wires, ())
    if flips is not None and len(flips) == 1 and flips[0].guard:
        return flips[0]
    return None


def _regions(commands):
    """Read a common physical control prefix, stopping at the first write.

    Each resulting group is self-certifying even when the emitted code
    contains several nested selectors or partially processed functions.
    Never rely on an address arity inferred from the width of a type.
    """
    i = 0
    while i < len(commands):
        first = _flip(commands[i])
        j = i + 1
        if first is None:
            yield i, j, (), ()
        else:
            group = [first]
            bits = tuple(q for q, _ in first.guard)
            while j < len(commands):
                more = _flip(commands[j])
                if more is None or bits[0] != more.guard[0][0]:
                    break
                common = 0
                for q, (r, _) in zip(bits, more.guard):
                    if q != r:
                        break
                    common += 1
                bits = bits[:common]
                group.append(more)
                j += 1
            yield i, j, bits, group
        i = j


def cheaper_executable(trial, incumbent):
    """Compare completed programs, under the selected output contract.

    The external clean suffix is fixed by the physical permutation. Stream
    local costs instead of decomposing two entire circuits into memory.
    """
    from itertools import chain

    from backends.materialize import apply_swaps, swaps_for_perm

    costs = NativeCost()

    def rank(program):
        if not program.fixed_outputs:
            return costs.rank(program.circuit, len(program.work_qubits))
        route = Circuit(program.circuit.n_qubits)
        apply_swaps(route, swaps_for_perm(program.physical_perm))
        return costs.rank(chain(program.circuit, route), len(program.work_qubits))

    def prefix(program):
        swaps = len(swaps_for_perm(program.physical_perm)) if program.fixed_outputs else 0
        counts = costs.additive(program.circuit, swaps)
        return None if counts is None else (*counts, len(program.work_qubits))

    try:
        # Only a tie on CX, TK1 and clean wires needs the depth comparison.
        a, b = prefix(trial), prefix(incumbent)
        if a is not None and b is not None and a != b:
            return a < b
        return rank(trial) < rank(incumbent)
    except (RuntimeError, ValueError):
        return False


def _alternatives(n, bits, flips, limit):
    # Straight-line clean synthesis is available even for a single
    # controlled flip or a sparse, all-positive address.
    if len(flips) == 1:
        g = flips[0]
        if len(g.guard) > 2:
            work = min(limit, len(g.guard) - 2)
            c = Circuit(n + work)
            _toggle(c, g.target, g.guard, range(n, n + work))
            yield c
        return

    by_word = {}
    k = len(bits)
    for f in flips:
        by_word.setdefault(f.guard[:k], []).append(_Flip(f.target, f.guard[k:]))
    arms = {word: _scope(ops) for word, ops in by_word.items()}
    if not any(before for before, _ in arms.values()) and (
            not limit or all(len(g.guard) <= 2 for g in flips)):
        return
    # Bound the search independently of the size of the user's budget.
    # Try direct controls and maximum sharing. A small complete prefix
    # can be reordered without changing the selected operation.
    levels = min(k, limit + 1)
    if levels > 1:
        yield _plan(n, bits, arms, 1, limit)
    yield _plan(n, bits, arms, levels, limit)
    if levels > 1:
        yield _plan(n, bits, arms, levels, limit, late=False)
    if 1 < k <= 4 and len(arms) >= 3 and levels == k:
        for order in permutations(bits):
            if order != bits:
                yield _plan(n, order, arms, levels, limit)


def _exchange_candidates(n, steps, budget):
    from compile.exchange_blocks import alternatives
    from compile.guarded_basis import _exchange

    for sequence in alternatives(steps):
        need = max((len(guard) - 1 for guard, _ in sequence), default=0)
        work = min(budget, max(0, need))
        c = Circuit(n + work)
        for guard, targets in sequence:
            if not guard:
                if len(targets) == 1:
                    c.X(*targets)
                else:
                    c.SWAP(*targets)
            elif len(guard) == 1 and guard[0][1]:
                c.add_gate(OpType.CSWAP, [guard[0][0], *targets])
            else:
                for flip in _exchange(*targets, guard):
                    _toggle(c, flip.target, flip.guard, range(n, n + work))
        yield c


def _proposals(commands, n, budget):
    from compile.exchange_blocks import regions

    # Flip and exchange regions cannot overlap. The latter contain only
    # exact swaps, possibly controlled, and unconditional X gates.
    for start, end, bits, flips in _regions(commands):
        if bits:
            yield start, end, _alternatives(n, bits, flips, budget)
    for start, end, steps in regions(commands):
        yield start, end, _exchange_candidates(n, steps, budget)


def synthesize(compiled, budget):
    """Reuse one suffix across disjoint lifetimes after *all* cuts close."""
    original = compiled.circuit
    # A lone CX has no alternative, and no other region can start
    # without an eligible gate. Avoid ordering a whole circuit to learn this.
    if (original.n_gates_of_type(OpType.CX) <= 1 and
            not any(original.n_gates_of_type(k) for k in _FLIP_KINDS if k != OpType.CX)):
        return compiled
    n = original.n_qubits
    if (original.n_bits or compiled.perm.n != n
            or original.qubits != Circuit(n).qubits
            or any(q != r for q, r in original.implicit_qubit_permutation().items())):
        return compiled
    commands = original.get_commands()
    costs = NativeCost()
    replacements = {}
    peak = 0
    for start, end, proposals in _proposals(commands, n, budget):
        best, chosen = None, None
        for candidate in proposals:
            try:
                if best is None:
                    best = costs.rank(commands[start:end], 0)
                priced = candidate
                if not compiled.fixed_outputs and candidate.n_gates_of_type(OpType.SWAP):
                    from backends.wiring import split_wiring
                    priced, _ = split_wiring(candidate)
                key = costs.rank(priced, candidate.n_qubits - n)
            except (RuntimeError, ValueError):
                # Cost is an admission test. Keep the original on failure.
                break
            if key < best:
                best, chosen = key, candidate
        if chosen is not None:
            replacements[start] = end, chosen
            peak = max(peak, chosen.n_qubits - n)
    if not replacements:
        return compiled
    out = Circuit(n + peak)
    out.add_phase(original.phase)
    i = 0
    while i < len(commands):
        if i in replacements:
            i, region = replacements[i]
            out.add_circuit(region, list(range(region.n_qubits)))
        else:
            cmd = commands[i]
            out.add_gate(cmd.op, cmd.qubits)
            i += 1
    log = compiled.log
    if log is not None:
        log = [*log, f"Clean workspace: {len(replacements)} regions, {n} carrier, {peak} work"]
    updated = replace(compiled, circuit=out, global_phase=float(out.phase), log=log,
                      work_qubits=tuple(range(n, n + peak)))
    if compiled.fixed_outputs or not out.n_gates_of_type(OpType.SWAP):
        return updated
    # An apparently conditional block may select the very same exchange
    # on every word. Its new static part belongs to the output assignment.
    from backends.wiring import finish_wiring
    from core.perm import WirePerm
    from compile.frames import apply_wire_perm

    body, route, motion = finish_wiring(out, updated.physical_perm, fixed=False)
    if tuple(route.new_to_old[n:]) != updated.work_qubits:
        raise ValueError("exchange synthesis moved the clean work suffix")
    frame, boundary = compiled.output_frame, compiled.selected_boundary
    if frame is not None:
        frame = apply_wire_perm(frame, motion.new_to_old[:n])
    if boundary is not None:
        boundary = boundary.transport_egress(motion.new_to_old[:n])
    return replace(updated, circuit=body, perm=WirePerm(route.new_to_old[:n]),
                   output_frame=frame, selected_boundary=boundary,
                   output_ports=frame.ports if frame is not None else compiled.output_ports)
