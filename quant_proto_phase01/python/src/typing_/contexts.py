"""Typing evidence for regrouping the result of a single producer.

A position is the index of an original binder, never a printed name or
an interface width. The proof says which arguments to *use*. It cannot
assert that a computed value is an untouched argument. At every stage the
checker derives the residual contexts, including those at waiting ports.
"""
from dataclasses import dataclass

from lang.analysis import node_fact
from lang.terms import (Contextual, Apply, Lam, LetPair, Var, FunVar, Seq,
                        WireIdentity, UndistL, UndistR, NPlusMap, PlusMap)
from lang.types import Ten, Plus, Arrow, Q, Unit, build_plus_tree, has_arrow
from typing_.check import TypeCheckError, type_of


def product(types):
    last = types[-1]
    for ty in reversed(types[:-1]):
        last = Ten(ty, last)
    return last


def register(ports):
    return build_plus_tree(list(ports))


@dataclass(frozen=True)
class Part:
    occurrence: int
    members: tuple
    register: object
    take: tuple
    action: object


@dataclass(frozen=True)
class Derivation:
    dom: object
    cod: object
    residual: tuple
    steps: tuple
    views: tuple


def _require(condition, message):
    if not condition:
        raise TypeCheckError("held context: " + message)


def _multiplicative(ty):
    if isinstance(ty, (Q, Unit)):
        return True
    if isinstance(ty, Plus):
        # A finite ground digit is a data atom inside a tensor or arrow.
        # A sum carrying functions cannot be a held atom.
        return not has_arrow(ty)
    if isinstance(ty, Ten):
        return _multiplicative(ty.left) and _multiplicative(ty.right)
    if isinstance(ty, Arrow):
        return _multiplicative(ty.dom) and _multiplicative(ty.cod)
    return False


@node_fact
def _closed_map(t):
    """Check the ordinary linear application fragment at exact types.
    Applications in a consumer cannot capture another held argument."""
    from compile.to_pytket import _free_names, _subterms
    _require(not _free_names(t), "free variable in local map")

    def visit(m, env):
        if isinstance(m, (Var, FunVar)):
            cell = env.get(m.name)
            _require(cell is not None and cell[0] == type_of(m)[1],
                     "incorrect local variable type")
            cell[1] += 1
            return
        if isinstance(m, (Lam, LetPair)):
            if isinstance(m, Lam):
                names = [(m.name, m.dom)]
                _require(type_of(m.body)[1] == m.cod, "wrong lambda result")
            else:
                visit(m.pair, env)
                _require(m.x != m.y and type_of(m.pair)[1] == Ten(m.ty_x, m.ty_y),
                         "inexact split")
                names = [(m.x, m.ty_x), (m.y, m.ty_y)]
            extra = {n: [ty, 0] for n, ty in names}
            visit(m.body, {**env, **extra})
            _require(all(x[1] == 1 for x in extra.values()), "nonlinear local binder")
            return
        if isinstance(m, (UndistL, UndistR, WireIdentity)):
            _require(not any(map(has_arrow, type_of(m))),
                     "a raw wire cast or inverse distributor cannot return a held slot")
        if isinstance(m, NPlusMap):
            _require(all(type_of(f)[0] == a for a, f in
                         zip(m.summand_types, m.branches, strict=True)), "inexact sum arm")
        if isinstance(m, PlusMap):
            _require(type_of(m.left)[0] == m.ty_left and type_of(m.right)[0] == m.ty_right,
                     "inexact sum arm")
        if isinstance(m, Apply):
            fn = type_of(m.f)[1]
            _require(isinstance(fn, Arrow) and fn.dom == type_of(m.arg)[1], "inexact application")
        if isinstance(m, Seq):
            _require(type_of(m.f)[1] == type_of(m.g)[0], "inexact composition")
        for child in _subterms(m):
            visit(child, env)
    visit(t, {})
    return type_of(t)


@node_fact
def derive(t):
    """Start with one bank outside the sum. Reconstruct each factorization
    from that bank, never from an arbitrary sum of purported copies."""
    _require(t.ports and t.slots, "need a nonempty register and bank")
    _require(all(_multiplicative(s) for s in t.slots), "slot is not multiplicative")
    _require(all(not isinstance(p, Plus) and not has_arrow(p) for p in t.ports),
             "each register port must be one ground summand")
    dom = Ten(register(t.ports), product(t.slots))
    types = list(t.ports)
    held = [tuple(range(len(t.slots)))] * len(types)
    views, steps = [], []
    cursor = 0
    for row in t.proof:
        indices = [i for members, _ in row for i in members]
        _require(all(type(i) is int for i in indices) and
                 sorted(indices) == list(range(len(types))), "not a partition of the alternatives")
        by_port, alternatives = [None]*len(types), []
        for members, take in row:
            _require(members and cursor < len(t.maps), "missing map or empty group")
            action = t.maps[cursor]
            remaining = held[members[0]]
            _require(all(held[i] == remaining for i in members),
                     "group has different original arguments")
            reg = register([types[i] for i in members])
            alternatives.append(Ten(reg, product([t.slots[j] for j in remaining]))
                                if remaining else reg)
            _require(len(set(take)) == len(take) and
                     all(type(j) is int and j in remaining for j in take),
                     "repeated or unavailable argument")
            before = Ten(reg, product([t.slots[j] for j in take])) if take else reg
            a, b = _closed_map(action)
            _require(a == before, "map domain is not the selected interface")
            if len(members) > 1:
                _require(not take and b == reg, "a grouped edit must preserve its ground register")
            else:
                _require(not has_arrow(b) and not isinstance(b, Plus), "edge must return one ground port")
                types[members[0]] = b
            part = Part(cursor, members, reg, take, action)
            cursor += 1
            for local, i in enumerate(members):
                by_port[i] = part, local
                held[i] = tuple(j for j in remaining if j not in take)
        views.append(register(alternatives))
        steps.append(tuple(by_port))
    _require(cursor == len(t.maps), "extra maps")
    result = [Ten(p, product([t.slots[j] for j in js])) if js else p
              for p, js in zip(types, held, strict=True)]
    return Derivation(dom, register(result), tuple(held), tuple(steps), tuple(views))


def producer(ports, slots, rows):
    """Each row gives disjoint (port indices, arguments consumed, map).
    The identity on every argument outside the selection is implicit."""
    proof, maps = [], []
    for row in rows:
        selection = []
        for members, take, action in row:
            selection.append((tuple(members), tuple(take)))
            maps.append(action)
        proof.append(tuple(selection))
    t = Contextual(tuple(ports), tuple(slots), tuple(proof), tuple(maps))
    derive(t)
    return t
