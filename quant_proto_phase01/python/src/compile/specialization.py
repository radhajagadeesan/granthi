"""Recover typed operation boundaries before emission.

Recover closed providers before ordinary rewrites. Moving permutations
through rotations remains a separate costed transformation.
The rules rely only on typed syntax and never on library operation names.
"""

from dataclasses import replace

from compile.frames import frames_agree
from compile.operation_rewrites import (
    certified_inverse_pair, operations_equal,
)
from compile.rewrite_protocol import _chain, _legs
from compile.to_pytket import (
    _all_names, _composition_children, _free_names, _fresh_name, _normalize,
    _normalize_split, _substitute, _subterms, select_frames,
)
from lang.analysis import fold_nodes, node_fact
from lang.terms import (
    Apply, Capture, CasePar, Ctrl, DatatypeControl, ExpInvolution, GlobalPhase,
    HandleFamily, Id, Inverse, Lam, LetPair, Pair, PositionalLam,
    RepresentationScope, Seq, TagPerm, TenTerm, Var,
)
from lang.types import Plus, Ten, Unit, flatten_plus
from typing_.check import _has_arrow, type_of


def _head(term):
    """Contract nominal head redexes only. Keep the view and its split intact."""
    while isinstance(term, Apply):
        f = _head(term.f)
        if (type(f) is not Lam or f.name not in _free_names(f.body)
                or type_of(term.arg)[1] != f.dom or type_of(f.body)[1] != f.cod):
            break
        term = _substitute(f.body, f.name, term.arg)
    return term


def _lane(expr, formal):
    """Extract an endomorphism on this factor, independent of the other one."""
    if expr == formal:
        return Id(formal.ty)
    if _free_names(expr) != {formal.name}:
        return None
    reduced = _head(expr)
    if isinstance(reduced, Seq):
        steps = _legs(reduced)
        if steps[0] == formal and all(not _free_names(x) for x in steps[1:]):
            return _chain(steps[1:])
    # A sealed action may itself begin with a split.
    if type_of(reduced)[1] == formal.ty and type_of(expr) == (formal.ty, formal.ty):
        return Apply(Lam(formal.name, formal.ty, formal.ty, reduced), Id(formal.ty))
    return None


def _lanes(pair, left, right):
    a, b = _lane(pair.fst, left), _lane(pair.snd, right)
    if (a is not None and b is not None and type_of(a) == (left.ty, left.ty)
            and type_of(b) == (right.ty, right.ty)):
        return TenTerm(a, b)
    return None


def _scope(source, body, inverse):
    """Only the actual closed forward operand certifies its return map."""
    if body is None or _free_names(body) or _free_names(inverse.body):
        return None
    forward = inverse.body
    dom, rep = type_of(forward)
    if _has_arrow(dom) or _has_arrow(rep) or type_of(body) != (rep, rep):
        return None
    if isinstance(source, Apply):
        actual, operand = Apply(source.f, Id(dom)), source.arg
    elif isinstance(source, Seq):
        actual, operand = source.g, source.f
    else:
        return None
    if type_of(operand)[1] != dom or not operations_equal(actual, forward):
        return None
    return operand, RepresentationScope(forward, body)


def _provider(split, view):
    """Commute the splits of (focus, restore) and (focus, context).

    Open both binders with fresh variables before substituting the callback.
    This also covers a callback that shadows names in the surrounding split.
    """
    if (split.x == split.y or view.x == view.y or not isinstance(view.body, Pair)
            or type_of(view.body)[1] != Ten(split.ty_x, split.ty_y)):
        return None
    avoid = _all_names(split) | _all_names(view)
    a = Var(_fresh_name("focus", avoid), view.ty_x)
    b = Var(_fresh_name("context", avoid), view.ty_y)
    pair = _substitute(_substitute(view.body, view.x, a), view.y, b)
    result = _head(_substitute(_substitute(split.body, split.x, pair.fst),
                               split.y, pair.snd))
    if (isinstance(result, Seq) and isinstance(result.g, Inverse)
            and isinstance(result.f, Pair)
            and type_of(view.pair)[1] == Ten(a.ty, b.ty)):
        return _scope(view.pair, _lanes(result.f, a, b), result.g)
    return None


def _explicit(end):
    """The same scope after inlining a provider, including a split action."""
    inner = _head(end.f)
    if (isinstance(inner, LetPair) and isinstance(inner.body, Pair) and inner.x != inner.y
            and type_of(inner.pair)[1] == Ten(inner.ty_x, inner.ty_y)):
        body = _lanes(inner.body, Var(inner.x, inner.ty_x), Var(inner.y, inner.ty_y))
        return _scope(inner.pair, body, end.g)
    if isinstance(inner, Seq):
        return _scope(inner.f, inner.g, end.g)
    return None


def _recover(term):
    """Follow the input of each certified use, from the consumer back."""
    arg, suffix = term, []
    while True:
        node = _head(arg)
        if isinstance(node, LetPair):
            view = _head(node.pair)
            if not isinstance(view, LetPair):
                break
            found = _provider(node, view)
            if found is None and isinstance(view.pair, Apply):
                # An opaque outer restore must remain intact. Its input
                # may still be the result of another closed view.
                operand = view.pair.arg
                if isinstance(operand, (Apply, LetPair)) and not _free_names(operand):
                    changed = _recover(operand)
                    if changed is not operand:
                        source = Apply(view.pair.f, changed)
                        arg = replace(node, pair=replace(view, pair=source))
        elif isinstance(node, Seq) and isinstance(node.g, Inverse):
            found = _explicit(node)
        else:
            break
        if found is None:
            break
        arg, op = found
        suffix.append(op)
    if not suffix:
        return arg
    scopes = _chain(suffix[::-1])
    return scopes if isinstance(arg, Id) else Seq(arg, scopes)


def _inverse(table):
    result = [0] * len(table)
    for i, j in enumerate(table):
        result[j] = i
    return tuple(result)


def _then(first, second):
    return tuple(second[i] for i in first)


def _transport(term, ty):
    """Commute a known permutation through rotations on a single label type.

    In execution order P ; exp(i t Q) = exp(i t (P ; Q ; P^-1)) ; P.
    Short permutation tables fix their unused suffix. All tables fix padding.
    """
    leaves = flatten_plus(ty)
    if not all(isinstance(x, Unit) for x in leaves):
        return term
    identity = tuple(range(len(leaves)))

    def table(op):
        if isinstance(op, Inverse):
            p = table(op.body)
            return None if p is None else _inverse(p)
        if isinstance(op, TagPerm) and op.ty == ty and len(op.perm) <= len(identity):
            return tuple(op.perm) + identity[len(op.perm):]
        return None

    def stream(t):
        for op in _legs(t):
            if isinstance(op, RepresentationScope) and table(op.forward) is not None:
                yield op.forward
                yield from stream(op.body)
                yield Inverse(op.forward)
            else:
                yield op

    pending, result, changed = identity, [], False
    for op in stream(_normalize(term)):
        if type_of(op) != (ty, ty):
            return term
        p = table(op)
        if p is not None:
            changed |= pending != identity
            pending = _then(pending, p)
        elif isinstance(op, GlobalPhase):
            result.append(op)
        elif isinstance(op, Id):
            continue
        elif (isinstance(op, ExpInvolution) and pending != identity
              and (q := table(op.body)) is not None):
            if _then(q, q) != identity:
                return term
            moved = _then(_then(pending, q), _inverse(pending))
            changed |= moved != q
            result.append(replace(op, body=TagPerm(moved, ty)))
        else:
            if pending != identity:
                result.append(TagPerm(pending, ty))
                pending = identity
            result.append(op)
    if not changed:
        return term
    if pending != identity:
        result.append(TagPerm(pending, ty))
    return _chain(result) if result else Id(ty)


def fuse_open_cuts(term):
    """Cancel a return against a closed operation before lowering open code.

    Keep closed operations intact while reducing nominal applications
    and tensor eliminations. For closed V, commute V inside the split
    in V(let p = a in (x ; V†)) and cancel the adjacent certified
    inverse. The producer of x may use open functions. No cancellation
    crosses a control or continuation boundary.
    """
    def children(t):
        if isinstance(t, Pair):
            return t.fst, t.snd
        if isinstance(t, LetPair):
            return t.pair, t.body
        if isinstance(t, Lam) and not isinstance(t, PositionalLam):
            return (t.body,)
        if isinstance(t, Apply):
            return t.f, t.arg
        if isinstance(t, (Seq, TenTerm)):
            return t.f, t.g
        return ()

    def has_return(t, parts):
        return (isinstance(t, Seq) and isinstance(t.g, Inverse)) or any(parts)

    if not fold_nodes(term, children, has_return):
        return term

    changed = False

    def join(value, operation):
        nonlocal changed
        path = []
        end = value
        while isinstance(end, LetPair):
            path.append(end)
            end = end.body
        if not (isinstance(end, Seq) and isinstance(end.g, Inverse)
                and not _free_names(operation)
                and certified_inverse_pair(end.g, operation)):
            return None
        changed = True
        result = end.f
        for split in reversed(path):
            result = replace(split, body=result)
        return result

    def combine(t, parts):
        if not parts:
            return reduce_node(t)
        if isinstance(t, Seq):
            fused = join(parts[0], parts[1])
            if fused is not None:
                return fused
        return t if parts[0] is t.f and parts[1] is t.g else type(t)(*parts)

    def visit(t):
        # Fold long spines iteratively, sharing the result of each subterm.
        return fold_nodes(t, _composition_children, combine)

    def reduce_node(t):
        if isinstance(t, Apply):
            if (type(t.f) is Lam and not _has_arrow(t.f.dom) and not _has_arrow(t.f.cod)
                    and not _free_names(t.f) and not fold_nodes(t.f, children, has_return)):
                arg = visit(t.arg)
                fused = join(arg, Apply(t.f, Id(t.f.dom)))
                return fused if fused is not None else Apply(t.f, arg)
            fn = visit(t.f)
            if type(fn) is Lam and fn.name in _free_names(fn.body):
                return visit(_substitute(fn.body, fn.name, t.arg))
            return Apply(fn, visit(t.arg))
        if isinstance(t, LetPair):
            return _normalize_split(t, visit)
        if isinstance(t, Pair):
            return Pair(visit(t.fst), visit(t.snd))
        if type(t) is Lam:
            return replace(t, body=visit(t.body))
        return t

    candidate = visit(term)
    return candidate if changed and type_of(candidate) == type_of(term) else term


def specialize_program(term):
    """Recover certified provider scopes before the general rewrite pass."""
    return _transform_closed(term, labels=False)


def transport_labels(term):
    """Propose moving label permutations. This can increase the circuit cost."""
    return _transform_closed(term, labels=True)


@node_fact
def _kinds(term):
    """Both passes inspect the same closed syntax. Scan shared nodes once."""
    kinds, pending, seen = set(), [term], set()
    while pending:
        op = pending.pop()
        if id(op) in seen:
            continue
        seen.add(id(op))
        if isinstance(op, (Capture, CasePar, HandleFamily, PositionalLam)):
            return frozenset()
        kinds.add(type(op))
        pending.extend(_subterms(op))
    return frozenset(kinds)


def _transform_closed(term, *, labels):
    kinds = _kinds(term)
    if labels:
        if TagPerm not in kinds:
            return term
    elif Inverse not in kinds or LetPair not in kinds:
        return term
    if _free_names(term) or any(map(_has_arrow, type_of(term))):
        return term

    def visit(t, *, inside_seq=False):
        result = t
        # A maximal sequence is scanned only once. Never normalize each
        # suffix of a long chain, nor open the body of an arbitrary box.
        if (labels and not inside_seq
                and isinstance(t, (Apply, LetPair, Seq, RepresentationScope))):
            dom, cod = type_of(t)
            if dom == cod and isinstance(dom, Plus):
                result = _transport(t, dom)
        if not labels and (isinstance(t, (Apply, LetPair))
                           or isinstance(t, Seq) and isinstance(t.g, Inverse)):
            result = _recover(t)
        if result is t:
            if isinstance(t, (Seq, TenTerm)):
                f = visit(t.f, inside_seq=isinstance(t, Seq) and isinstance(t.f, Seq))
                g = visit(t.g, inside_seq=isinstance(t, Seq) and isinstance(t.g, Seq))
                if f is not t.f or g is not t.g:
                    result = type(t)(f, g)
            elif isinstance(t, DatatypeControl):
                arms = tuple(visit(arm) for arm in t.branches)
                if any(a is not b for a, b in zip(arms, t.branches)):
                    result = replace(t, branches=arms)
            elif isinstance(t, (Ctrl, RepresentationScope)):
                body = visit(t.body)
                if body is not t.body:
                    result = replace(t, body=body)
        if result is t or result == t or type_of(result) != type_of(t):
            return t
        if not all(frames_agree(a, b) for a, b in zip(select_frames(t), select_frames(result))):
            return t
        return result

    return visit(term)
