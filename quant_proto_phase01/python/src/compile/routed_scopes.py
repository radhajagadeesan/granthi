"""Specialize closed, tag-indexed wiring scopes before drawing controls."""

from collections import defaultdict, deque
from dataclasses import dataclass, field, replace

from compile.binary_focus import binary_route
from core.perm import WirePerm, assoc_tensor_L_perm, assoc_tensor_R_perm, compose, inverse, twist_tensor_perm
from lang.terms import (
    Apply, AssocTenL, AssocTenR, CSWAP, DatatypeControl, Id, Lam, LetPair, Pair,
    PositionalLam, RepresentationScope, Seq, TenTerm, TwistTen, Var,
)
from lang.types import Ten, Ty, Unit, flatten_plus, tag_width, width
from typing_.check import TypeCheckError, _has_arrow, type_of


class _NotRouting(Exception):
    """The term has no certificate in the structural fragment."""


@dataclass(frozen=True)
class _Value:
    ty: Ty
    wires: tuple[int, ...]


@dataclass
class _Read:
    branch: int | None = None
    selector: DatatypeControl | None = None
    address: tuple[int, ...] = ()
    types: dict[int, tuple[Ty, Ty]] = field(default_factory=dict)

    def type_of(self, term):
        key = id(term)
        if key not in self.types:
            self.types[key] = type_of(term)
        return self.types[key]


def _at_type(value, ty):
    if value is None or value.ty != ty or len(value.wires) != width(ty):
        raise _NotRouting
    return value


def _split(value, left, right):
    wires = _at_type(value, Ten(left, right)).wires
    boundary = width(left)
    return _Value(left, wires[:boundary]), _Value(right, wires[boundary:])


def _route(term, value, env, read):
    """Evaluate only typed, phase-free structural routing on wire names."""
    if isinstance(term, Id):
        return _at_type(value, term.ty)
    if isinstance(term, Seq):
        return _route(term.g, _route(term.f, value, env, read), env, read)
    if isinstance(term, TenTerm):
        left, right = _split(value, read.type_of(term.f)[0], read.type_of(term.g)[0])
        first = _route(term.f, left, env, read)
        second = _route(term.g, right, env, read)
        return _Value(Ten(first.ty, second.ty), first.wires + second.wires)
    if isinstance(term, (TwistTen, AssocTenL, AssocTenR)):
        dom, cod = read.type_of(term)
        wires = _at_type(value, dom).wires
        if isinstance(term, TwistTen):
            order = twist_tensor_perm(term.a, term.b)
        elif isinstance(term, AssocTenL):
            order = assoc_tensor_L_perm(term.a, term.b, term.c)
        else:
            order = assoc_tensor_R_perm(term.a, term.b, term.c)
        return _Value(cod, tuple(wires[i] for i in order.new_to_old))
    if isinstance(term, DatatypeControl):
        if (read.selector is not None or len(term.branches) != term.arity or
                (read.branch is not None and not 0 <= read.branch < term.arity)):
            raise _NotRouting
        labels = flatten_plus(term.dt_rep)
        if term.arity < 2 or len(labels) != term.arity or any(
            not isinstance(label, Unit) for label in labels
        ):
            raise _NotRouting
        tag, payload = _split(value, term.dt_rep, term.a_ty)
        read.selector, read.address = term, tag.wires
        if read.branch is None:
            return value
        result = _route(term.branches[read.branch], payload, {}, read)
        return _Value(value.ty, tag.wires + _at_type(result, term.a_ty).wires)
    if isinstance(term, Var):
        if value is not None:
            raise _NotRouting
        return _at_type(env.get(term.name), term.ty)
    if isinstance(term, Apply) and isinstance(term.f, Lam):
        arg = _at_type(_route(term.arg, value, env, read), term.f.dom)
        if isinstance(term.f, PositionalLam):
            result = _route(term.f.body, arg, env, read)
        else:
            result = _route(term.f.body, None, env | {term.f.name: arg}, read)
        return _at_type(result, term.f.cod)
    if isinstance(term, Pair) and value is None:
        first = _route(term.fst, None, env, read)
        second = _route(term.snd, None, env, read)
        return _Value(Ten(first.ty, second.ty), first.wires + second.wires)
    if isinstance(term, LetPair):
        first, second = _split(_route(term.pair, value, env, read), term.ty_x, term.ty_y)
        return _route(term.body, None, env | {term.x: first, term.y: second}, read)
    raise _NotRouting


def _permutation(term, dom, cod, types, branch=None):
    read = _Read(branch, types=types)
    result = _route(term, _Value(dom, tuple(range(width(dom)))), {}, read)
    _at_type(result, cod)
    if sorted(result.wires) != list(range(width(dom))):
        raise _NotRouting
    return WirePerm(result.wires), read


def _peel_tag(ty, tag):
    """Regroup a leading typed tag and its payload without changing wires."""
    if not isinstance(ty, Ten):
        raise _NotRouting
    if ty.left == tag:
        return ty.right, Id(ty), Id(ty)
    payload, enter, leave = _peel_tag(ty.left, tag)
    return (
        Ten(payload, ty.right),
        Seq(TenTerm(enter, Id(ty.right)), AssocTenL(tag, payload, ty.right)),
        Seq(AssocTenR(tag, payload, ty.right), TenTerm(leave, Id(ty.right))),
    )


def _wire_term(ty, perm, cod=None):
    """Reify an exact permutation of complete, equally typed tensor factors."""
    cod = ty if cod is None else cod
    if ty == cod and perm == WirePerm(range(width(ty))):
        return Id(ty)
    available = defaultdict(deque)
    bindings = []
    root = Var("_routed", ty)

    def collect(var, start):
        ty = var.ty
        if isinstance(ty, Ten):
            n = len(bindings)
            left, right = Var(f"_routed_{n}l", ty.left), Var(f"_routed_{n}r", ty.right)
            bindings.append((left, right, var))
            collect(left, start)
            collect(right, start + width(ty.left))
        else:
            available[ty, tuple(range(start, start + width(ty)))].append(var)

    def result(ty, start):
        if isinstance(ty, Ten):
            return Pair(result(ty.left, start), result(ty.right, start + width(ty.left)))
        key = ty, tuple(perm.new_to_old[start:start + width(ty)])
        if not available[key]:
            raise _NotRouting
        return available[key].popleft()

    collect(root, 0)
    body = result(cod, 0)
    if any(available.values()):
        raise _NotRouting
    for left, right, pair in reversed(bindings):
        body = LetPair(left.name, right.name, left.ty, right.ty, pair, body)
    return Apply(Lam(root.name, ty, cod, body), Id(ty))


def _action_support(term, ty):
    """Read locality from independent typed lanes, conservatively."""
    from compile.operation_rewrites import tensor_lane_spines

    if term == Id(ty):
        return ()
    if isinstance(ty, Ten):
        spines = tensor_lane_spines(term, ty, ty)
        if spines is not None:
            placed = []
            offset = 0
            for lane, spine in zip((ty.left, ty.right), spines, strict=True):
                if all(type_of(step) == (lane, lane) for step in spine):
                    active = {i for step in spine for i in _action_support(step, lane)}
                else:
                    active = range(width(lane))
                placed.extend(offset + i for i in sorted(active))
                offset += width(lane)
            return tuple(placed)
    return tuple(range(width(ty)))


def _binary_scope(dom, cod, body, address, views):
    """Use an equivalent focus view on the action's certified support."""
    support = _action_support(body, cod)
    if any(wire in address for wire in support):
        raise _NotRouting
    focused = tuple(
        wire for wire in support
        if any(view.new_to_old[wire] != views[0].new_to_old[wire] for view in views[1:])
    )
    cells = tuple(tuple(view.new_to_old[wire] for wire in focused) for view in views)
    wires = [wire for cell in cells for wire in cell]
    if not focused or len(set(wires)) != len(wires):
        raise _NotRouting
    # On the body's support this agrees with the original view in every
    # sector. The discrepancy acts only on the residual, so it commutes
    # through the body and cancels with the inverse view.
    route = tuple(CSWAP(control, left, right, dom)
                  for control, left, right in binary_route(cells, address))
    align = _wire_term(dom, views[0], cod)
    return RepresentationScope(Seq(*route, align), body)


def _has_read(term):
    from compile.to_pytket import _subterms

    pending = [term]
    while pending:
        current = pending.pop()
        if isinstance(current, DatatypeControl):
            return True
        pending.extend(_subterms(current))
    return False


def _certificate(forward, body, backward):
    if not _has_read(forward):
        raise _NotRouting
    types = {}
    dom, cod = type_of(forward)
    if _has_arrow(dom) or _has_arrow(cod):
        raise _NotRouting
    idle_focus, read = _permutation(forward, dom, cod, types)
    selector = read.selector
    if selector is None or type_of(body) != (cod, cod):
        raise _NotRouting
    if backward is not None and type_of(backward) != (cod, dom):
        raise _NotRouting
    k = tag_width(selector.dt_rep)
    address = tuple(range(k))
    if read.address != address or tuple(idle_focus.new_to_old[:k]) != address:
        raise _NotRouting
    payload, enter, leave = _peel_tag(dom, selector.dt_rep)

    def checked_view(focus, branch_read, i):
        if branch_read.address != address or tuple(focus.new_to_old[:k]) != address:
            raise _NotRouting
        if backward is not None:
            back, back_read = _permutation(backward, cod, dom, types, i)
            if (back != inverse(focus) or back_read.address != address or
                    back_read.selector is None or
                    back_read.selector.dt_rep != selector.dt_rep):
                raise _NotRouting
        return focus

    try:
        action, body_read = _permutation(body, cod, cod, types)
    except _NotRouting:
        if selector.arity != 1 << k:
            raise
        views = tuple(
            checked_view(*_permutation(forward, dom, cod, types, i), i)
            for i in range(selector.arity)
        )
        return _binary_scope(dom, cod, body, address, views)
    if body_read.selector is not None or tuple(action.new_to_old[:k]) != address:
        raise _NotRouting

    def routed(focus, branch_read, i):
        checked_view(focus, branch_read, i)
        # Both routes fix the tag. The body is itself a wire permutation,
        # so fixing the tag in the composite also keeps it out of the payload.
        return compose(inverse(focus), compose(action, focus))

    def local(perm):
        if tuple(perm.new_to_old[:k]) != address:
            raise _NotRouting
        return WirePerm(wire - k for wire in perm.new_to_old[k:])

    # A selector fixes the padding words. There the body still runs through
    # the unconditional part of the view. Emit that default once and select
    # corrections, rather than silently changing the unused tag words.
    default = None
    if selector.arity < 1 << k:
        default = local(routed(idle_focus, read, None))
    branches = []
    for i in range(selector.arity):
        focus, branch_read = _permutation(forward, dom, cod, types, i)
        placed = local(routed(focus, branch_read, i))
        if default is not None:
            placed = compose(placed, inverse(default))
        branches.append(_wire_term(payload, placed))

    direct = replace(selector, a_ty=payload, branches=tuple(branches))
    if default is not None and default != WirePerm(range(width(payload))):
        direct = Seq(TenTerm(Id(selector.dt_rep), _wire_term(payload, default)), direct)
    return direct if isinstance(enter, Id) else Seq(enter, direct, leave)


def _routing_spine(term):
    """Expose the nominal elimination cut in an explicit forward/body/undo."""
    from compile.to_pytket import _all_names, _fresh_name

    pending, legs, actions = [term], [], []
    while pending:
        leg = pending.pop()
        if isinstance(leg, Seq):
            pending.extend((leg.g, leg.f))
        elif isinstance(leg, LetPair):
            domain = Ten(leg.ty_x, leg.ty_y)
            if type_of(leg.pair)[1] != domain:
                raise _NotRouting
            name = _fresh_name("_routed_cut", _all_names(leg))
            body = replace(leg, pair=Var(name, domain))
            action = Apply(Lam(name, domain, type_of(leg)[1], body), Id(domain))
            pending.extend((action, leg.pair))
        else:
            legs.append(leg)
            if not isinstance(leg, Id):
                actions.append(leg)
                if len(actions) > 3:
                    raise _NotRouting
    if len(actions) != 3:
        raise _NotRouting
    if any(type_of(left)[1] != type_of(right)[0] for left, right in zip(legs, legs[1:])):
        raise _NotRouting
    return actions


def rewrite_routed_scope(term):
    try:
        if isinstance(term, RepresentationScope):
            return _certificate(term.forward, term.body, None)
        if isinstance(term, Seq) and _has_read(term):
            return _certificate(*_routing_spine(term))
    except (_NotRouting, TypeCheckError, ValueError):
        pass
    return term
