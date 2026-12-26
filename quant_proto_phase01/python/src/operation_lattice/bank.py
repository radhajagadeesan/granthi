"""Local regrouping of a bank of Granthi values, at staging time.

A port carries data. An edge carries a typed client and a memory multiplicity.
The integer identities below are positions in the original tensor, never names
of functions, their answers, or a register recording the history of the run.
"""
from dataclasses import dataclass
from collections import defaultdict
from lang.terms import Apply, Id, Lam, LetPair, Pair, Seq, Var
from lang.types import Arrow, Q, Ten
from typing_.check import type_of
from typing_.contexts import producer, product, register

q = Q()


@dataclass(frozen=True, eq=False)
class Slot:
    """The label is for presentation. The position in the bank identifies a slot."""
    name: object
    ty: object = Arrow(q, q)


@dataclass(frozen=True)
class Edge:
    source: frozenset
    use: tuple
    action: object
    memory: int = 1

    @property
    def target(self):
        return self.source.union(self.use)


def _split(types, value, continue_with, depth=0):
    if len(types) == 1:
        return continue_with([value])
    first, rest = types[0], product(types[1:])
    x, xs = Var(f"slot{depth}", first), Var(f"rest{depth}", rest)
    return LetPair(x.name, xs.name, first, rest, value,
                   _split(types[1:], xs, lambda tail: continue_with([x]+tail), depth+1))


def client(slots, use, build=None, *, payload=q):
    """Bind the target and selected arguments. Default to one application.

    build(x, f, ...) returns ordinary linear IR. The checker validates its
    lexical binders and precise result type when constructing the producer.
    """
    types = [payload] + [slots[i].ty for i in use]
    if len(types) < 2:
        raise ValueError("empty application")
    dom = product(types)
    if build is None:
        if len(use) != 1:
            raise ValueError("a joint edge needs a client")
        def build(x, f):
            return Apply(f, x)
    result = _split(types, Var("edge", dom), lambda args: build(*args))
    return Apply(Lam("edge", dom, type_of(result)[1], result), Id(dom))


def pair(values):
    if not values:
        raise ValueError("empty supplied bank")
    term = values[-1]
    for value in reversed(values[:-1]):
        term = Pair(value, term)
    return term


def seal(p, supplied=None):
    """Pass a single bank to the whole computation, or supply concrete terms."""
    dom, cod = type_of(p)
    state, bank = dom.left, dom.right
    value = Var("bank", bank) if supplied is None else pair(supplied)
    if supplied is not None and len(supplied) != len(p.slots):
        raise ValueError("incorrect number of arguments")
    if type_of(value)[1] != bank:
        raise ValueError("incorrect supplied bank")
    body = Lam("s", state, cod, Seq(Pair(Var("s", state), value), p))
    return Lam("bank", bank, Arrow(state, cod), body) if supplied is None else body


def subsets(slots, multiplicity=None, enabled=None, make=None, *, payload=None):
    """Differentiate once per enabled position, sharing each suffix.

    By default a port represents one complete order. Count prefixes and
    suffixes on the graph instead of listing the orders. With all choices
    enabled this gives k! (n-k-1)! copies for an edge at level k. A supplied
    memory flow can use fewer ports than this permutation basis. By
    default infer the carried tensor for ground-to-ground operations.
    An explicit payload requests direct application to that whole type.
    """
    n = len(slots)
    root, done = frozenset(), frozenset(range(n))
    if not n:
        raise ValueError("empty bank")
    todo, seen, choices = [root], {root}, []
    while todo:
        s = todo.pop()
        for i in range(n):
            if i in s or enabled is not None and not enabled(s, i):
                continue
            target = s | {i}
            amount = multiplicity(s, i) if multiplicity is not None else None
            if multiplicity is not None:
                if type(amount) is not int or amount < 0:
                    raise ValueError("invalid edge multiplicity")
                if not amount:
                    continue
            choices.append((s, i, target, amount))
            if target not in seen:
                todo.append(target)
                seen.add(target)
    if done not in seen:
        raise ValueError("no complete order")
    before, after = defaultdict(int), defaultdict(int)
    before[root], after[done] = 1, 1
    ranked = sorted(choices, key=lambda e: len(e[0]))
    for s, _, t, _ in ranked:
        before[t] += before[s]
    for s, _, t, _ in reversed(ranked):
        after[s] += after[t]
    if any(after[s] == 0 for s in seen):
        raise ValueError("an enabled order cannot finish")
    if make is None and payload is None:
        from ._ports import inferred_actions
        actions = inferred_actions(slots, choices)
    else:
        direct = [make(i) if make else client(slots, (i,), payload=payload) for i in range(n)]
        actions = (direct[i] for _, i, _, _ in choices)
    return tuple(Edge(s, (i,), action, before[s]*after[t] if m is None else m)
                 for (s, i, t, m), action in zip(choices, actions, strict=True))


def walk(slots, edges, coin, *, payload=None, reverse=False, finish=None):
    """One local coin and crossing per vertex. Coins receive port numbers
    in incoming-edge order, at the sink in public output order. Edge order
    fixes the order of outgoing blocks. Process incomparable vertices in
    either order. A long edge waits until all inputs of its target arrive.
    For a terminal coin specified in incoming-edge coordinates, supply
    finish(arrivals, reg). It sees the incoming lane numbers and returns
    an endomorphism of reg in public (sorted lane) order.
    """
    slots, edges = tuple(slots), tuple(edges)
    done = frozenset(range(len(slots)))
    start = frozenset()
    if not slots or not edges:
        raise ValueError("empty bank or graph")
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for j, e in enumerate(edges):
        if (not all(type(i) is int for i in (*e.source, *e.use))
                or not e.use or len(set(e.use)) != len(e.use) or set(e.use) & e.source
                or not e.target <= done or type(e.memory) is not int or e.memory < 1):
            raise ValueError("edge must consume fresh positions")
        incoming[e.target].append(j)
        outgoing[e.source].append(j)
    if set(incoming) | {start} != set(outgoing) | {done}:
        raise ValueError("dangling vertex")
    count = sum(edges[j].memory for j in outgoing[start])
    order = sorted(outgoing.keys() | {done}, key=lambda s:(len(s),tuple(sorted(s))))
    paths = {}
    if payload is None:
        first, _ = type_of(edges[outgoing[start][0]].action)
        if not isinstance(first, Ten):
            raise ValueError("a crossing needs a payload and its selected arguments")
        payload = first.left
    types = [payload]*count
    rows = []
    for k in sorted({len(s) for s in order}):
        layer = [s for s in order if len(s)==k]
        if reverse:
            layer.reverse()
        edits, steps = [], {}
        for s in layer:
            ids = tuple(i for j in incoming[s] for i in paths.pop(j)) if s else tuple(range(count))
            arrivals = ids
            if s == done:
                ids = tuple(sorted(ids))
            elif len(ids) != sum(edges[j].memory for j in outgoing[s]):
                raise ValueError("unbalanced memory multiplicity at "+str(s))
            reg = register([types[i] for i in ids])
            edit = (finish(arrivals, reg) if s == done and finish is not None
                    else coin(s, ids, reg))
            if type_of(edit) != (reg, reg):
                raise ValueError("wrong local transformation")
            edits.append((ids, (), edit))
            pos = 0
            for j in outgoing[s]:
                edge = edges[j]
                paths[j] = ids[pos:pos+edge.memory]
                pos += edge.memory
                for i in paths[j]:
                    if i in steps:
                        raise ValueError("overlapping cells")
                    steps[i] = ((i,), edge.use, edge.action)
        active = {i for group,_,_ in edits for i in group}
        edits.extend(((i,), (), Id(t)) for i,t in enumerate(types) if i not in active)
        rows.append(edits)
        if steps:
            row = [steps.get(i, ((i,), (), Id(t))) for i,t in enumerate(types)]
            rows.append(row)
            types = [type_of(f)[1] for _,_,f in row]
    if paths:
        raise ValueError("unused edge")
    return producer((payload,)*count, tuple(s.ty for s in slots), rows)
