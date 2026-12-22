"""Recognise the uniform reflection presented as a complete XOR spectrum."""

import math

from lang.terms import ExpInvolution, GlobalPhase, H, Seq, TagPerm, X
from lang.types import Unit, flatten_plus, width


def _reflection(steps, start):
    phase = steps[start]
    if not isinstance(phase, GlobalPhase):
        return None
    ty = phase.ty
    k = width(ty)
    n = 1 << k
    if k < 2 or n > len(steps) - start or phase.theta != -(n - 1) * math.pi / n:
        return None
    # All physical words must be occupied. In particular never reinterpret
    # a padded or payload-bearing sum as a binary register.
    labels = flatten_plus(ty)
    if len(labels) != n or not all(isinstance(t, Unit) for t in labels):
        return None
    masks = set()
    for op in steps[start + 1:start + n]:
        if not (isinstance(op, ExpInvolution) and op.theta == math.pi / n
                and isinstance(op.body, TagPerm) and op.body.ty == ty):
            return None
        table = op.body.perm
        if len(table) != n or not 0 < table[0] < n or table[0] in masks:
            return None
        if any(value != i ^ table[0] for i, value in enumerate(table)):
            return None
        masks.add(table[0])

    # The sum of all translations (including I) is n |+><+|.
    # Conjugate a single phase mark. Its scalar minus is observable when
    # this scope is itself an alternative of a coherent selection.
    prep = [gate(i, ty) for i in range(k) for gate in (H, X)] + [H(k - 1, ty)]
    mark = TagPerm((*range(n - 2), n - 1, n - 2), ty)
    return n, Seq(GlobalPhase(math.pi, ty), *prep, mark, *reversed(prep))


def uniform_scopes(term):
    """Preserve the original tree wherever the exact certificate is absent."""
    from compile.rewrite_protocol import _legs, _chain
    from compile.to_pytket import _is_term_node, _rebuild, _term_fields

    def visit(t):
        if isinstance(t, Seq):
            steps = _legs(t)
            result = []
            i = 0
            while i < len(steps):
                found = _reflection(steps, i)
                if found is None:
                    result.append(visit(steps[i]))
                    i += 1
                else:
                    count, scope = found
                    result.append(scope)
                    i += count
            if len(result) != len(steps):
                return _chain(result)
            if all(a is b for a, b in zip(result, steps)):
                return t
            # Do not reassociate a surrounding case or an unrelated cut.
            it = iter(result)

            def rebuild(node):
                if not isinstance(node, Seq):
                    return next(it)
                f, g = rebuild(node.f), rebuild(node.g)
                return node if f is node.f and g is node.g else Seq(f, g)

            return rebuild(t)

        changes = {}
        for key, child in _term_fields(t):
            if _is_term_node(child):
                new = visit(child)
                if new is not child:
                    changes[key] = new
            elif isinstance(child, tuple) and any(_is_term_node(x) for x in child):
                new = tuple(visit(x) if _is_term_node(x) else x for x in child)
                if any(a is not b for a, b in zip(child, new)):
                    changes[key] = new
        return _rebuild(t, changes) if changes else t

    return visit(term)
