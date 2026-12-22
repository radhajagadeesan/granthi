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
    context-independent analyses. Never memoize cut identities or emission.
    """
    @wraps(fn)
    def lookup(t):
        table = facts(fn)
        if table is None:
            return fn(t)
        key = id(t)
        found = table.get(key)
        if found is not None:
            return found[1]
        result = fn(t)
        table[key] = t, result
        return result
    return lookup


def type_fact(fn):
    """Share canonical layouts across separately decoded equal types."""
    @wraps(fn)
    def lookup(ty):
        table = facts(fn)
        if table is None:
            return fn(ty)
        try:
            result = table.get(ty)
        except RecursionError:
            # A nested dataclass hash may exhaust the stack before the
            # ordinary layout constructor does. Caching is optional.
            return fn(ty)
        if result is None:
            result = fn(ty)
            table[ty] = result
        return result
    return lookup


def remember(table, key, value, limit=1024):
    """Keep temporary numerical proofs bounded within a compilation.

    Clearing a full table affects only the number of recomputations.
    """
    if len(table) >= limit:
        table.clear()
    table[key] = value
