"""Compilation-local templates for *closed*, unplaced operations.

Control, inversion and placement consume different projections of an
operation. Each consumer defines its own projection. No projection may
retain a provenance scope, a cut, a branch parameter or an attached wire.
"""
from dataclasses import fields
from math import isfinite
from struct import pack

from lang.analysis import facts, fold_nodes
from lang.terms import Contextual, Deferred, Export, Freeze, Seq
from lang.types import Arrow, Dual, Plus, Q, Ten, Unit, type_key


def _children(item):
    if type(item) is Seq:
        return item.f, item.g
    if type(item) is tuple:
        return item
    if _syntax(item):
        return (getattr(item, f.name) for f in fields(item))
    return ()


def _syntax(item):
    from compile.to_pytket import _is_term_node
    return _is_term_node(item) and not isinstance(
        item, (Contextual, Deferred, Export, Freeze))


def _intern(value, children):
    """Exact constructor and field equality, including binder names and types.

    Intern child identifiers bottom up. This avoids repeatedly hashing a deep
    tree. Structural keys and their identifiers live in the same analysis
    scope. Never evict one independently of the other.
    """
    cls = type(value)
    if None in children:
        return None
    if cls in (Q, Unit, Arrow, Dual, Ten, Plus):
        contents = type_key(value)
    elif cls in (int, str, bool, type(None)):
        contents = value
    elif cls is float and isfinite(value):
        contents = pack("!d", value)
    elif cls is Seq:
        # An attached plan carries occurrence evidence. A certified miss
        # is safe to share with another miss but is distinct from no check.
        if getattr(value, "_case_plan", None) is not None:
            return None
        contents = hasattr(value, "_case_plan"), children
    elif cls is tuple or _syntax(value):
        contents = children
    else:
        return None
    intern = facts(_children)
    return intern.setdefault((cls, contents), len(intern))


def _audits():
    from compile import to_pytket as cp
    return tuple(map(len, (cp._CS_PLANNED, cp._CS_EXECUTED,
                           cp._CS_UNSUPPORTED, cp._USE_BLOCK_OBSERVED)))


def local_template(term, mode, build):
    """Reuse an exact interface projection, never an occurrence artifact.

    Only nested compiles with the same fixed options may share. A successful
    build must say how much space its projection takes, or return None as
    its weight to prohibit reuse. A changed audit requires fresh execution
    at every occurrence.
    """
    from compile import to_pytket as cp
    table = facts(local_template)
    if table is None or not cp._CS_COMPILE_DEPTH.get() or cp._free_names(term):
        return build()[0]
    syntax = fold_nodes(term, _children, _intern)
    if syntax is None:
        return build()[0]
    key = mode, syntax
    if key in table:
        return table[key]
    before = _audits()
    result, weight = build()
    if weight is not None and _audits() == before:
        # Bound both entries and aggregate local commands / register width.
        # Eviction changes only the amount of recomputation.
        used = table.get(None, 0)
        if weight <= 65536:
            if used + weight > 65536 or len(table) >= 512:
                table.clear()
                used = 0
            table[key] = result
            table[None] = used + weight
    return result
