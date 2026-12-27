"""Recognize structural lambda bodies, including arbitrary tensor regrouping.
A tuple lists input origins in output order. Arrows and sums are opaque.
"""
from dataclasses import dataclass
from lang.terms import Var, LetPair, Pair, Id, Seq, Lam
from lang.types import Ten, Ty
from lang.analysis import node_fact


@dataclass(frozen=True, slots=True)
class _SwapRun:
    """Backend instruction bundling an ordered sequence of existing Fredkins.

    Constructed only after a successful structural trace. No source syntax,
    term parser or OCaml constructor accepts a schedule.
    """
    ty: Ty
    steps: tuple[tuple[int, int, int], ...]


class NotWiring(Exception):
    pass


def shape(ty, leaves):
    if isinstance(ty, Ten):
        return shape(ty.left, leaves), shape(ty.right, leaves)
    leaves.append(ty)
    return len(leaves)-1


def flatten(v):
    if isinstance(v, tuple):
        yield from flatten(v[0])
        yield from flatten(v[1])
    else:
        yield v


def body(t, env):
    if isinstance(t, Var):
        return env.pop(t.name)
    if isinstance(t, Pair):
        return body(t.fst, env), body(t.snd, env)
    if isinstance(t, Seq) and isinstance(t.g, Id):
        return body(t.f, env)
    if isinstance(t, LetPair):
        p = body(t.pair, env)
        if not isinstance(p, tuple) or t.x == t.y or t.x in env or t.y in env:
            raise NotWiring
        env[t.x], env[t.y] = p
        return body(t.body, env)
    raise NotWiring


@node_fact
def permutation(f):
    if not isinstance(f, Lam) or f.dom != f.cod:
        return None
    leaves = []
    env = {f.name: shape(f.dom, leaves)}
    try:
        order = tuple(flatten(body(f.body, env)))
    except (NotWiring, KeyError):
        return None
    if env or sorted(order) != list(range(len(leaves))):
        return None
    if any(leaves[i] != leaves[j] for i, j in enumerate(order)):
        return None
    return order


@node_fact
def _contains_selector(t):
    from compile.to_pytket import _subterms
    from lang.terms import DatatypeControl
    return isinstance(t, DatatypeControl) or any(_contains_selector(x) for x in _subterms(t))


@node_fact
def steps_for(term):
    """Read an ordered, first-order family of binary conditional permutations."""
    from compile.routed_scopes import _routing_trace, _NotRouting
    from compile.to_pytket import _free_names
    from lang.terms import Apply, DatatypeControl
    from lang.types import width
    from typing_.check import _has_arrow, TypeCheckError, assert_well_typed
    from backends.materialize import swaps_for_perm
    # The ordinary emitter sees closed lambdas. After higher-order cuts
    # have exposed their bodies, the same routes arrive as morphisms.
    if isinstance(term, Lam) and term.dom == term.cod:
        ty = term.dom
        operation = Apply(term, Id(ty))
    elif isinstance(term, DatatypeControl):
        ty = Ten(term.dt_rep, term.a_ty)
        operation = term
    else:
        return None
    if _has_arrow(ty) or _free_names(term):
        return None
    try:
        ref, factors = _routing_trace(operation, ty, ty, {})
    except (_NotRouting, TypeCheckError):
        return None
    if not factors or list(ref.new_to_old) != list(range(width(ty))):
        return None
    steps = []
    for factor in factors:
        if len(factor.address) != 1 or len(factor.branches) != 2 or factor.movements(0):
            return None
        control, = factor.address
        # Disjoint exchanges, and also a run of overlapping exchanges
        # governed by the same bit, are a single branch permutation.
        steps.extend((control, factor.payload[i], factor.payload[j])
                     for i, j in swaps_for_perm(factor.branches[1]))
    if not steps:
        return None
    # The compact instruction must never hide a rejected Source derivation.
    assert_well_typed(term)
    return tuple(steps)


@node_fact
def schedule_wiring(t):
    from compile.to_pytket import _rebuild, _term_fields, _is_term_node
    if not _contains_selector(t):
        return t
    if type(t) is Lam:
        steps = steps_for(t)
        if steps:
            return Lam(t.name, t.dom, t.cod,
                       Seq(Var(t.name, t.dom), _SwapRun(t.dom, steps)))
    changes = {}
    for key, child in _term_fields(t):
        if _is_term_node(child):
            new = schedule_wiring(child)
            if new is not child:
                changes[key] = new
    return _rebuild(t, changes) if changes else t
