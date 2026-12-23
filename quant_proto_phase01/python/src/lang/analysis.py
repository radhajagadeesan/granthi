"""Reuse pure facts while compiling one immutable term and its alternatives."""
from contextvars import ContextVar
from functools import wraps

_tables = ContextVar("granthi_analysis", default=None)


def analysis_scope(fn):
    """Subcompilations share tables. Even failed compilation releases them."""
    @wraps(fn)
    def run(*args, **kwargs):
        if _tables.get() is not None:
            return fn(*args, **kwargs)
        token = _tables.set({})
        try:
            return fn(*args, **kwargs)
        finally:
            _tables.reset(token)
    return run


def facts(fn):
    tables = _tables.get()
    return tables.setdefault(fn, {}) if tables is not None else None


def node_fact(fn):
    """Key on identity, retaining the node to prevent object-id reuse.

    Avoid hashing a whole subtree on every recursive call. Only apply to
    pure analyses. Any context must be immutable, explicitly passed and
    part of the key. Never memoize cut identities or emission.
    """
    @wraps(fn)
    def lookup(t, *context):
        table = facts(fn)
        if table is None:
            return fn(t, *context)
        key = (id(t), context) if context else id(t)
        found = table.get(key)
        if found is not None:
            return found[1]
        result = fn(t, *context)
        table[key] = t, result
        return result
    return lookup


def type_fact(fn):
    """Memoize by exact constructor and child keys, without rehashing subtrees."""
    from lang.types import type_key

    @wraps(fn)
    def lookup(ty):
        table = facts(fn)
        if table is None:
            return fn(ty)
        key = type_key(ty)
        if key not in table:
            table[key] = fn(ty)
        return table[key]
    return lookup


def remember(table, key, value, limit=1024):
    """Keep temporary numerical proofs bounded within a compilation.

    Clearing a full table affects only the number of recomputations.
    """
    if len(table) >= limit:
        table.clear()
    table[key] = value


def fold_nodes(root, children, combine):
    """Bottom-up fact over an immutable DAG, without recursive Python frames.

    Retain the actual subject with every identity key. A shared child is
    analysed once, but still occurs once per edge in its parent's inputs.
    Even a standalone query uses a local table for that walk. Only use
    constant-size summaries here, never a flattened list per ancestor.
    """
    table = facts(combine)
    if table is None:
        table = {}
    hit = table.get(id(root))
    if hit is not None:
        return hit[1]
    stack = [(root, None)]
    while stack:
        node, edges = stack.pop()
        key = id(node)
        if key in table:
            continue
        if edges is None:
            edges = tuple(children(node))
            if edges:
                stack.append((node, edges))
                stack.extend((item, None) for item in reversed(edges)
                             if id(item) not in table)
                continue
        table[key] = node, combine(node, tuple(table[id(item)][1] for item in edges))
    return table[id(root)][1]
