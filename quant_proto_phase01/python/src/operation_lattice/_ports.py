"""Typed ports for a unit of flow through a bank of operations.

A local register is a tensor of elementary ground factors. Group the
factors for memory and for the slot, use the slot once, then restore the
canonical factor order. Only ground values are regrouped.
"""
from collections import Counter
from math import prod

import numpy as np

from lang.terms import Apply, LetPair, Pair, Seq, Var, WireIdentity
from lang.types import Arrow, Plus, Q, Ten, Unit, build_plus_tree, has_arrow, semantic_dim
from typing_.contexts import product
from .bank import Slot, client, pair


def factors(size):
    """One factor per prime, so a tensor and its product have the same wires."""
    if size < 1:
        raise ValueError("a port needs a positive dimension")
    dims = []
    p = 2
    while p * p <= size:
        while size % p == 0:
            dims.append(p)
            size //= p
        p += 1
    if size > 1:
        dims.append(size)
    return tuple(dims)


def atoms(t):
    """Split only tensors. A sum is a single, exact ground type."""
    if isinstance(t, Unit):
        return ()
    if isinstance(t, Ten):
        return atoms(t.left) + atoms(t.right)
    return (t,)


def digit(p):
    # Keep a finite digit separate from the surrounding sum of ports.
    if p == 2:
        return Q()
    return Ten(Unit(), build_plus_tree([Unit()] * p))


def word(size):
    digits = tuple(map(digit, factors(size)))
    return product(digits) if digits else Unit()


def slot(name, dims):
    i, o = dims
    return Slot(name, Arrow(word(i), word(o)))


def _group(x, a, b):
    """Reassociate two lists of tensor factors, inserting/removing units only."""
    if a == b:
        return x
    # WireIdentity is only used between the same ground factors. Equality
    # of physical width alone is insufficient for this change of bracketing.
    if atoms(a) != atoms(b):
        raise ValueError("regrouping changed a ground factor")
    return Seq(x, WireIdentity(a, b))


def _shuffle(x, types, order, name):
    """A linear permutation of tensor factors using ordinary split and pair."""
    if order == tuple(range(len(types))):
        return x
    def split(tail, pos, values):
        if pos == len(types) - 1:
            values.append(tail)
            return pair([values[j] for j in order])
        a = Var(name + str(pos), types[pos])
        rest = Var(name + "tail" + str(pos), product(types[pos+1:]))
        return LetPair(a.name, rest.name, a.ty, rest.ty, tail,
                       split(rest, pos+1, values + [a]))
    return split(x, 0, [])


def _port(t):
    # A sum embedded in a local port is data, not extra order labels.
    return Ten(Unit(), t) if isinstance(t, Plus) else t


def _pack(types):
    return product(types) if types else Unit()


def _key(t):
    return semantic_dim(t), repr(t)


def _order(memory, data):
    """Canonical tensor order at a vertex, independent of the incoming edge."""
    types = memory + atoms(data)
    order = tuple(sorted(range(len(types)), key=lambda k: _key(types[k])))
    return tuple(map(_port, types)), order


def coordinates(memory, data):
    """Memory-major indices in the order of the canonical local word."""
    types, order = _order(atoms(word(memory)), word(data))
    dims = tuple(map(semantic_dim, types))
    return np.arange(prod(dims)).reshape(dims).transpose(order).reshape(-1)


def crossing(slots, j, memory):
    """Use slot j at its declared type, threading the other factors unchanged."""
    op = slots[j].ty
    before, to_canonical = _order(memory, op.dom)
    after, out_order = _order(memory, op.cod)
    ordered = tuple(before[k] for k in to_canonical)
    payload = _pack(ordered)
    if not memory and payload == op.dom and _pack(after) == op.cod and (
            out_order == tuple(range(len(after)))):
        return client(slots, (j,), payload=payload)

    mem = _pack(tuple(map(_port, memory)))
    in_order = tuple(to_canonical.index(axis) for axis in range(len(before)))

    def use(x, f):
        unpack = _shuffle(x, ordered, in_order, "input")

        def restore(value, ty):
            packed = _group(value, ty, _pack(after))
            return _shuffle(packed, after, out_order, "output")

        if not memory:
            arg = _group(unpack, _pack(before), op.dom)
            return restore(Apply(f, arg), op.cod)
        unpack = _group(unpack, _pack(before), Ten(mem, op.dom))
        keep, arg = Var("memory", mem), Var("arg", op.dom)
        result = restore(Pair(keep, Apply(f, arg)), Ten(mem, op.cod))
        return LetPair(keep.name, arg.name, mem, op.dom, unpack, result)

    return client(slots, (j,), use, payload=payload)


def inferred_actions(slots, choices):
    """Compute the least initial tensor containing each required input.

    At K the change to the tensor is the sum of the outputs minus the
    inputs of the consumed slots. An edge must find its input there.
    Solve these inclusions separately for each exact ground factor.
    """
    inputs, outputs = [], []
    for item in slots:
        t = item.ty
        if not isinstance(t, Arrow) or has_arrow(t.dom) or has_arrow(t.cod):
            raise ValueError("a higher-order slot needs an explicit client")
        inputs.append(Counter(atoms(t.dom)))
        outputs.append(Counter(atoms(t.cod)))
    change = {}
    initial = Counter()
    for used, i, _, _ in choices:
        if used not in change:
            delta = Counter()
            for j in used:
                delta.update(outputs[j])
                delta.subtract(inputs[j])
            change[used] = delta
        initial |= inputs[i] - change[used]

    cache = {}
    for used, i, _, _ in choices:
        rest = initial.copy()
        rest.update(change[used])
        rest.subtract(inputs[i])
        memory = tuple(sorted(rest.elements(), key=_key))
        if (i, memory) not in cache:
            cache[i, memory] = crossing(slots, i, memory)
        yield cache[i, memory]
