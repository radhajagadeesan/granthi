"""Synthesize read-only indexed XOR from a certified family of wire charts.

The source recognition here is exact and phase free. The routing certificate
must describe the full physical carrier, including every unused address word.
"""

from core.perm import WirePerm, inverse
from lang.terms import (
    CCX, CX, Ctrl, DatatypeControl, Id, RepresentationScope, Seq, TagPerm,
    TenTerm, WireIdentity, X,
)
from lang.types import Plus, Ten, Unit, width
from typing_.check import _has_arrow, type_of


_BIT = Plus(Unit(), Unit())


class _NotReadout(Exception):
    """The local action does not certify a pure XOR read."""


def _affine_rows(term, rows, one, permutation):
    """Evaluate phase-free affine wiring in GF(2), including its constants."""
    if isinstance(term, Id):
        return rows
    if isinstance(term, Seq):
        return _affine_rows(term.g, _affine_rows(term.f, rows, one, permutation), one, permutation)
    if isinstance(term, TenTerm):
        split = width(type_of(term.f)[0])
        return (_affine_rows(term.f, rows[:split], one, permutation)
                + _affine_rows(term.g, rows[split:], one, permutation))
    if isinstance(term, RepresentationScope):
        dom, cod = type_of(term.forward)
        view = permutation(term.forward, dom, cod)
        if view is None:
            raise _NotReadout
        focused = tuple(rows[i] for i in view.new_to_old)
        result = _affine_rows(term.body, focused, one, permutation)
        return tuple(result[i] for i in inverse(view).new_to_old)
    if isinstance(term, (CX, X)):
        control, target = (rows[term.i], term.j) if isinstance(term, CX) else (one, term.i)
        return rows[:target] + (rows[target] ^ control,) + rows[target + 1:]
    if isinstance(term, TagPerm) and len(rows) == 1:
        if term.perm == (1, 0):
            return (rows[0] ^ one,)
        if term.perm == tuple(range(len(term.perm))):
            return rows
        raise _NotReadout
    if isinstance(term, Ctrl):
        branches = Id(type_of(term.body)[0]), term.body
    elif isinstance(term, DatatypeControl) and term.dt_rep == _BIT:
        if term.arity != 2 or len(term.branches) != 2:
            raise _NotReadout
        branches = term.branches
    else:
        order = permutation(term, *type_of(term))
        if order is None:
            raise _NotReadout
        return tuple(rows[i] for i in order.new_to_old)

    zero, high = (_affine_rows(arm, rows[1:], one, permutation) for arm in branches)
    differences = tuple(a ^ b for a, b in zip(zero, high, strict=True))
    if any(delta not in (0, one) for delta in differences):
        raise _NotReadout
    return (rows[0], *(value ^ rows[0] if delta else value
                       for value, delta in zip(zero, differences, strict=True)))


def _read_pairs(body, cod, permutation):
    """Recover independent read-only source and XOR destination positions."""
    before = tuple(1 << i for i in range(width(cod)))
    one = 1 << len(before)
    after = _affine_rows(body, before, one, permutation)
    pairs = []
    for target, (original, written) in enumerate(zip(before, after, strict=True)):
        change = original ^ written
        if change:
            if change == one or change & (change - 1):
                raise _NotReadout
            pairs.append((change.bit_length() - 1, target))
    return pairs


def _placed_reads(pairs, charts, address):
    """Require fixed destinations and read-only payload in every sector."""
    writes = set()
    reads = []
    for source, target in pairs:
        destination = charts[0].new_to_old[target]
        if any(chart.new_to_old[target] != destination for chart in charts[1:]):
            raise _NotReadout
        cells = tuple(chart.new_to_old[source] for chart in charts)
        if len(set(cells)) != len(charts):
            raise _NotReadout
        writes.add(destination)
        reads.append((cells, destination))
    sources = {wire for cells, _ in reads for wire in cells}
    if not writes.isdisjoint(address | sources) or not sources.isdisjoint(address):
        raise _NotReadout
    return reads


def _bit_carrier(n):
    ty = _BIT
    for _ in range(n - 1):
        ty = Ten(_BIT, ty)
    return ty


def _controlled_read(controls, source, target, ty, reify):
    if not controls:
        return CX(source, target, ty)
    if len(controls) == 1:
        return CCX(controls[0], source, target, ty)
    rest = tuple(i for i in range(width(ty)) if i not in controls)
    layout = reify(ty, WirePerm((*controls, *rest)))
    gate = CX(rest.index(source), rest.index(target), _bit_carrier(len(rest)))
    for _ in controls:
        gate = Ctrl(gate)
    return RepresentationScope(layout, gate)


def _readout_gates(reads, address, dom, reify):
    """Evaluate a multiplexer via a reversible binary Möbius transform."""
    ty = _bit_carrier(width(dom)) if len(address) > 1 else dom
    actions = []
    for cells, target in reads:
        changes = []
        for bit in range(len(address)):
            flag = 1 << bit
            for word in range(len(cells)):
                if word & flag:
                    changes.append(CX(cells[word ^ flag], cells[word], ty))
        actions.extend(changes)
        for word, source in enumerate(cells):
            controls = tuple(wire for bit, wire in enumerate(reversed(address)) if word & (1 << bit))
            actions.append(_controlled_read(controls, source, target, ty, reify))
        actions.extend(reversed(changes))
    if ty != dom:
        return Seq(WireIdentity(dom, ty), *actions, WireIdentity(ty, dom))
    return Seq(*actions)


def rewrite_indexed_readout(dom, cod, body, address, charts, permutation, reify):
    """Return the equivalent indexed XOR operation or leave the view intact.

    The optional pass budgets this dense construction to small address cubes.
    The chart order is the physical binary order of the listed address bits.
    `permutation` and `reify` read and write phase-free structural wiring.
    """
    from compile.frames import semantic_dim

    arity = len(address)
    carrier = width(dom)
    if (not 1 <= arity <= 3 or len(set(address)) != arity or len(charts) != 1 << arity
            or _has_arrow(dom) or _has_arrow(cod) or type_of(body) != (cod, cod)
            or width(cod) != carrier or any(len(chart.new_to_old) != carrier for chart in charts)
            or not all(0 <= bit < carrier for bit in address)
            or semantic_dim(dom) != 1 << carrier or semantic_dim(cod) != 1 << carrier):
        return None
    try:
        reads = _placed_reads(_read_pairs(body, cod, permutation), charts, set(address))
    except _NotReadout:
        return None
    return _readout_gates(reads, address, dom, reify) if reads else None
