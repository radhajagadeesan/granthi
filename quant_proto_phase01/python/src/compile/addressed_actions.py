"""Synthesize certified actions on addressed wires without moving their cells."""

from dataclasses import dataclass
from math import copysign, isfinite, pi

from compile.indexed_readout import _NotReadout, _affine_rows, _bit_carrier, _controlled_read, multiplexer_parts
from core.perm import WirePerm, inverse
from lang.terms import (
    CX, CZ, Ctrl, DatatypeControl, ExpInvolution, GlobalPhase, H, Id, RepresentationScope,
    Rx, Ry, Seq, TagPerm, TenTerm, WireIdentity, X, Y, Z,
)
from lang.types import Ten, Unit, build_plus_tree, flatten_plus, width
from typing_.check import type_of


class _NotAddressedAction(Exception):
    """The candidate has no exact structural certificate."""


def _legs(term):
    if isinstance(term, Seq):
        yield from _legs(term.f)
        yield from _legs(term.g)
    elif not isinstance(term, (Id, WireIdentity)):
        yield term


def _single_lane(term, wires):
    """Look through identity lanes without discarding their wire positions."""
    if isinstance(term, TenTerm):
        split = width(type_of(term.f)[0])
        if not tuple(_legs(term.g)):
            yield from _single_lane(term.f, wires[:split])
            return
        if not tuple(_legs(term.f)):
            yield from _single_lane(term.g, wires[split:])
            return
    if isinstance(term, Seq):
        for leg in _legs(term):
            yield from _single_lane(leg, wires)
    elif not isinstance(term, (Id, WireIdentity)):
        yield term, wires


def _arms(term):
    if isinstance(term, Ctrl):
        return Id(type_of(term.body)[0]), term.body
    if isinstance(term, DatatypeControl) and (term.arity == 2 and len(term.branches) == 2
                                             and flatten_plus(term.dt_rep) == [Unit(), Unit()]):
        return term.branches
    raise _NotAddressedAction


@dataclass(frozen=True)
class _Reflection:
    target: int
    axis: str
    before: tuple = ()


def _quarter_phase(term, wires):
    low, high = _arms(term)
    if not tuple(_legs(low)):
        phases = tuple(_legs(high))
        if (len(phases) == 1 and isinstance(phases[0], GlobalPhase)
                and phases[0].theta in (-pi / 2, pi / 2)):
            return wires[0], phases[0].theta
    raise _NotAddressedAction


def _is_x(term):
    return ((isinstance(term, X) and width(term.ty_total) == 1)
            or isinstance(term, TagPerm) and term.perm == (1, 0) and width(term.ty) == 1)


def _reflection(term, wires):
    actions = tuple(_single_lane(term, wires))
    if len(actions) == 1:
        gate, lane = actions[0]
        if isinstance(gate, (X, Y, Z, H)):
            target = lane[gate.i]
            if isinstance(gate, X):
                return _Reflection(target, 'X')
            if isinstance(gate, Y):
                return _Reflection(target, 'Z', ((Rx, 0.5),))
            if isinstance(gate, H):
                return _Reflection(target, 'Z', ((Ry, -0.25),))
            return _Reflection(target, 'Z')
        if _is_x(gate):
            return _Reflection(lane[0], 'X')

    # D exp(i theta X) D is a reflection for either signed quarter phase D.
    # Its axis is cos(theta) Z - sign(D) sin(theta) X. Emit the conjugating
    # Ry in the backend's half-turn units, fixing the phase under control.
    if len(actions) == 3:
        first, middle, final = actions
        start = _quarter_phase(*first)
        if start == _quarter_phase(*final):
            rotation, lane = middle
            if (isinstance(rotation, ExpInvolution) and len(lane) == 1 and lane[0] == start[0]
                    and isfinite(rotation.theta) and _is_x(rotation.body)):
                angle = copysign(1, start[1]) * (rotation.theta / pi)
                return _Reflection(lane[0], 'Z', ((Ry, angle),))
    raise _NotAddressedAction


def _guarded_reflection(body, wires, permutation):
    actions = tuple(_single_lane(body, wires))
    if len(actions) != 1:
        raise _NotAddressedAction
    term, lane = actions[0]
    if isinstance(term, RepresentationScope):
        order = permutation(term.forward, *type_of(term.forward))
        if order is None:
            raise _NotAddressedAction
        return _guarded_reflection(term.body, tuple(lane[i] for i in order.new_to_old), permutation)
    low, high = _arms(term)
    if not tuple(_legs(low)):
        return lane[0], False, _reflection(high, lane[1:])
    if not tuple(_legs(high)):
        return lane[0], True, _reflection(low, lane[1:])
    raise _NotAddressedAction


def _emit_reflection(dom, cells, address, target, negative, reflection, reify):
    ty = _bit_carrier(width(dom))
    transform, predicates = multiplexer_parts(cells, address)
    changes = tuple(CX(source, dest, ty) for source, dest in transform)
    before = tuple(gate(theta, target, ty) for gate, theta in reflection.before)
    after = tuple(gate(-theta, target, ty) for gate, theta in reversed(reflection.before))
    emit_x = reflection.axis == 'X'
    apply = [X(target, ty) if emit_x else Z(target, ty)] if negative else []
    for controls, cell in predicates:
        if emit_x:
            apply.append(_controlled_read(controls, cell, target, ty, reify))
        elif not controls:
            apply.append(CZ(cell, target, ty))
        else:
            apply.extend((H(target, ty), _controlled_read(controls, cell, target, ty, reify), H(target, ty)))
    return Seq(WireIdentity(dom, ty), *changes, *before, *apply, *after,
               *reversed(changes), WireIdentity(ty, dom))


def _selected_involution(dom, cod, body, address, charts, permutation, reify):
    guard, negative, reflection = _guarded_reflection(body, tuple(range(width(cod))), permutation)
    cells = tuple(chart.new_to_old[guard] for chart in charts)
    target = charts[0].new_to_old[reflection.target]
    if (any(chart.new_to_old[reflection.target] != target for chart in charts)
            or len(set(cells)) != len(cells) or target in cells or target in address
            or not set(cells).isdisjoint(address)):
        raise _NotAddressedAction
    return _emit_reflection(dom, cells, address, target, negative, reflection, reify)


def _sector_rows(term, rows, constant, permutation):
    """Propagate an exact affine action after fixing the exposed address word."""
    if isinstance(term, Seq):
        first = _sector_rows(term.f, rows, constant, permutation)
        return _sector_rows(term.g, first, constant, permutation)
    if isinstance(term, TenTerm):
        boundary = width(type_of(term.f)[0])
        return (_sector_rows(term.f, rows[:boundary], constant, permutation)
                + _sector_rows(term.g, rows[boundary:], constant, permutation))
    if isinstance(term, RepresentationScope):
        order = permutation(term.forward, *type_of(term.forward))
        if order is None:
            raise _NotAddressedAction
        aligned = tuple(rows[i] for i in order.new_to_old)
        result = _sector_rows(term.body, aligned, constant, permutation)
        return tuple(result[i] for i in inverse(order).new_to_old)
    if isinstance(term, (Ctrl, DatatypeControl)):
        if isinstance(term, Ctrl):
            count, branches = 1, _arms(term)
        else:
            count, branches = width(term.dt_rep), term.branches
            if (len(branches) != term.arity or len(branches) > 1 << count
                    or any(not isinstance(tag, Unit) for tag in flatten_plus(term.dt_rep))):
                raise _NotAddressedAction
        key = 0
        for row in rows[:count]:
            if row not in (0, constant):
                return _affine_rows(term, rows, constant, permutation)
            key = (key << 1) | bool(row)
        if key >= len(branches):
            return rows
        return rows[:count] + _sector_rows(branches[key], rows[count:], constant, permutation)
    if isinstance(term, GlobalPhase) and term.theta == 0:
        return rows
    return _affine_rows(term, rows, constant, permutation)


def _keyed_translation(dom, body, address, charts, permutation, reify):
    carrier = width(dom)
    unit = 1 << carrier
    packed = tuple(i for i in range(carrier) if i not in address)
    changed = []
    for word, chart in enumerate(charts):
        start = [1 << wire for wire in range(carrier)]
        for bit, wire in enumerate(reversed(address)):
            start[wire] = unit if word & (1 << bit) else 0
        focused = tuple(start[i] for i in chart.new_to_old)
        output = _sector_rows(body, focused, unit, permutation)
        placed = tuple(output[i] for i in inverse(chart).new_to_old)
        delta = tuple(src ^ dst for src, dst in zip(start, placed, strict=True))
        if any(value not in (0, unit) for value in delta) or any(delta[wire] for wire in address):
            raise _NotAddressedAction
        changed.append(tuple(i for i, wire in enumerate(packed) if delta[wire]))
    if not any(changed) or not packed:
        raise _NotAddressedAction
    ty = _bit_carrier(carrier)
    tag = build_plus_tree([Unit()] * len(charts))
    data = _bit_carrier(len(packed))
    grouped = Ten(tag, data)
    alignment = reify(ty, WirePerm((*address, *packed)))
    view = Seq(WireIdentity(dom, ty), alignment, WireIdentity(ty, grouped))
    actions = tuple(Seq(Id(data), *(X(wire, data) for wire in targets)) if targets else Id(data)
                    for targets in changed)
    return RepresentationScope(view, DatatypeControl('addressed translation', len(actions), tag, data, actions))


def addressed_candidates(dom, cod, body, address, charts, permutation, reify):
    """Offer direct candidates using the same full-carrier chart certificate."""
    from compile.frames import semantic_dim

    if (not 1 <= len(address) <= 3 or width(dom) != width(cod)
            or len(charts) != 1 << len(address)
            or semantic_dim(dom) != 1 << width(dom) or semantic_dim(cod) != 1 << width(cod)):
        return None
    for recognize in (
        lambda: _selected_involution(dom, cod, body, address, charts, permutation, reify),
        lambda: _keyed_translation(dom, body, address, charts, permutation, reify),
    ):
        try:
            return recognize()
        except (_NotAddressedAction, _NotReadout):
            continue
    return None
