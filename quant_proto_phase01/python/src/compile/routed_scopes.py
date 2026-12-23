"""Specialize closed, tag-indexed wiring scopes before drawing controls."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field, replace

from compile.binary_focus import address_route, binary_route
from core.perm import WirePerm, assoc_tensor_L_perm, assoc_tensor_R_perm, compose, inverse, twist_tensor_perm
from compile.linear_wiring import _SwapRun
from lang.analysis import fold_nodes
from lang.terms import (
    Apply, AssocTenL, AssocTenR, CSWAP, DatatypeControl, GlobalPhase, Id, Inverse, Lam, LetPair, Pair,
    PositionalLam, RepresentationScope, Seq, TagPerm, TenTerm, TwistTen, Var, WireIdentity,
)
from lang.types import Arrow, Plus, Q, Ten, Ty, Unit, flatten_plus, tag_width, width
from typing_.check import TypeCheckError, _has_arrow, type_of


class _NotRouting(Exception):
    """The term has no certificate in the structural fragment."""


@dataclass(frozen=True)
class _Value:
    ty: Ty
    wires: tuple[int, ...]


@dataclass(frozen=True)
class _SelectorFactor:
    tag: Ty
    address: tuple[int, ...]
    payload: tuple[int, ...]
    branches: tuple[WirePerm, ...]
    payload_ty: Ty
    name: str

    def movements(self, branch):
        """Return the moved input names in one sector."""
        order = self.branches[branch].new_to_old
        return {wire: self.payload[source]
                for slot, (wire, source) in enumerate(zip(self.payload, order, strict=True))
                if slot != source}

    def rename(self, branch, wires):
        names = self.movements(branch)
        return tuple(names.get(wire, wire) for wire in wires)


@dataclass
class _Effects:
    active: set[int] = field(default_factory=set)
    writes: set[int] = field(default_factory=set)

    def change(self, wires):
        self.active.update(wires)
        self.writes.update(wires)

    def move(self, before, after):
        self.change({wire for pair in zip(before, after, strict=True)
                     if pair[0] != pair[1] for wire in pair})


@dataclass
class _Read:
    branch: int | None = None
    selector: DatatypeControl | None = None
    address: tuple[int, ...] = ()
    types: dict[int, tuple[Ty, Ty]] = field(default_factory=dict)
    factors: list[_SelectorFactor] | None = None
    owned: set[int] = field(default_factory=set)
    ordered: bool = False
    effects: _Effects | None = None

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


def _append_factor(factor, read):
    support = set(factor.address + factor.payload)
    if (len(support) != len(factor.address) + len(factor.payload)
            or not read.ordered and support & read.owned):
        raise _NotRouting
    read.factors.append(factor)
    read.owned.update(support)


def _record_factor(term, tag, payload, read):
    """Read branch permutations in the selector's own typed payload."""
    branches = []
    for body in term.branches:
        perm, branch_read = _permutation(body, payload.ty, payload.ty, read.types)
        if branch_read.selector is not None:
            raise _NotRouting
        branches.append(perm)
    _append_factor(_SelectorFactor(tag.ty, tag.wires, payload.wires, tuple(branches),
                                   payload.ty, term.name), read)


def _inverse_factors(factors, restored):
    """Reverse the selectors, transporting their names through the fixed inverse."""
    for factor in reversed(factors):
        yield replace(factor,
                      address=tuple(restored[i] for i in factor.address),
                      payload=tuple(restored[i] for i in factor.payload),
                      branches=tuple(inverse(branch) for branch in factor.branches))


def _inverse_trace(body, dom, cod, wires, read):
    factors = []
    forward, _ = _permutation(body, cod, dom, read.types, factors=factors, ordered=read.ordered)
    restored = tuple(wires[index] for index in inverse(forward).new_to_old)
    for factor in _inverse_factors(factors, restored):
        _append_factor(factor, read)
    return _Value(cod, restored)


def _unknown_effect(term, value, read):
    dom, cod = read.type_of(term)
    wires = _at_type(value, dom).wires
    if len(wires) != width(cod):
        raise _NotRouting
    read.effects.change(wires)
    return _Value(cod, wires)


def _selector_effect(term, tag, payload, read):
    # The address controls the payload (including any scalar phase) and
    # retains its value. A branch-dependent wire permutation is itself a
    # payload action in the reference coordinates.
    from compile.to_pytket import _free_names

    read.effects.active.update(tag.wires)
    for branch in term.branches:
        if read.type_of(branch) != (payload.ty, payload.ty) or _free_names(branch):
            raise _NotRouting
        out = _at_type(_route(branch, payload, {}, read), payload.ty)
        read.effects.move(payload.wires, out.wires)


def _route(term, value, env, read):
    """Evaluate only typed, phase-free structural routing on wire names."""
    if isinstance(term, Id):
        return _at_type(value, term.ty)
    if isinstance(term, _SwapRun):
        wires = _at_type(value, term.ty).wires
        if read.factors is None and read.effects is None:
            raise _NotRouting
        pair, bit = Ten(Q(), Q()), Plus(Unit(), Unit())
        select = DatatypeControl("exchange", 2, bit, pair,
                                 (Id(pair), TwistTen(Q(), Q())))
        for control, i, j in term.steps:
            tag = _Value(bit, (wires[control],))
            bank = _Value(pair, (wires[i], wires[j]))
            if read.effects is not None:
                _selector_effect(select, tag, bank, read)
            else:
                _record_factor(select, tag, bank, read)
        return value
    if isinstance(term, WireIdentity):
        dom, cod = read.type_of(term)
        return _at_type(_Value(cod, _at_type(value, dom).wires), cod)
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
    if isinstance(term, Inverse):
        dom, cod = read.type_of(term)
        wires = _at_type(value, dom).wires
        if read.factors is not None:
            return _inverse_trace(term.body, dom, cod, wires, read)
        if read.effects is None:
            forward, inside = _permutation(term.body, cod, dom, read.types)
            if inside.selector is not None:
                raise _NotRouting
            return _Value(cod, tuple(wires[i] for i in inverse(forward).new_to_old))
        forward, active, writes = _body_chart(term.body, cod, read.types)
        restored = tuple(wires[i] for i in inverse(forward).new_to_old)
        read.effects.active.update(restored[i] for i in active)
        read.effects.writes.update(restored[i] for i in writes)
        return _Value(cod, restored)
    if isinstance(term, RepresentationScope) and read.effects is not None:
        dom, cod = read.type_of(term.forward)
        wires = _at_type(value, dom).wires
        try:
            view, inside = _permutation(term.forward, dom, cod, read.types)
            if inside.selector is not None:
                raise _NotRouting
        except _NotRouting:
            return _unknown_effect(term, value, read)
        focused = _Value(cod, tuple(wires[i] for i in view.new_to_old))
        action = _at_type(_route(term.body, focused, {}, read), cod)
        return _Value(dom, tuple(action.wires[i] for i in inverse(view).new_to_old))
    if isinstance(term, GlobalPhase) and read.effects is not None:
        return _at_type(value, read.type_of(term)[0])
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
        if read.effects is not None:
            _selector_effect(term, tag, payload, read)
            return value
        if read.factors is not None:
            # Record the local chart and leave the reference wires unchanged.
            # Fixed rewiring can still move their names through later cuts.
            _record_factor(term, tag, payload, read)
            return value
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
    if read.effects is not None and value is not None:
        return _unknown_effect(term, value, read)
    raise _NotRouting


def _permutation(term, dom, cod, types, branch=None, *, factors=None, ordered=False):
    read = _Read(branch, types=types, factors=factors, ordered=ordered)
    result = _route(term, _Value(dom, tuple(range(width(dom)))), {}, read)
    _at_type(result, cod)
    if sorted(result.wires) != list(range(width(dom))):
        raise _NotRouting
    return WirePerm(result.wires), read


def _factor_view(term, dom, cod, types):
    factors = []
    reference, _ = _permutation(term, dom, cod, types, factors=factors)
    return reference, factors


def _routing_trace(term, dom, cod, types):
    """Read ordered overlapping selectors on unchanged address wires."""
    factors = []
    reference, _ = _permutation(term, dom, cod, types, factors=factors, ordered=True)
    address = {wire for factor in factors for wire in factor.address}
    changed = {wire for factor in factors for branch in range(len(factor.branches))
               for wire in factor.movements(branch)}
    if address & changed:
        raise _NotRouting
    return reference, factors


def _trace_charts(reference, factors):
    """Materialize small joint sector tables, with identity padding."""
    address = tuple(dict.fromkeys(wire for factor in factors for wire in factor.address))
    if len(address) > 6:
        raise _NotRouting
    positions = {wire: len(address) - 1 - i for i, wire in enumerate(address)}
    reversed_factors = [(factor, tuple(positions[wire] for wire in factor.address))
                        for factor in reversed(factors)]
    charts = []
    for word in range(1 << len(address)):
        wires = tuple(reference.new_to_old)
        for factor, bits in reversed_factors:
            branch = 0
            for bit in bits:
                branch = (branch << 1) | ((word >> bit) & 1)
            if branch < len(factor.branches):
                wires = factor.rename(branch, wires)
        charts.append(WirePerm(wires))
    return address, tuple(charts)


def _body_chart(term, ty, types=None):
    """Return the fixed chart, active input wires, and possibly written wires."""
    from compile.to_pytket import _free_names

    wires = tuple(range(width(ty)))
    effects = _Effects()
    read = _Read(types={} if types is None else types, effects=effects)
    try:
        if _free_names(term):
            raise _NotRouting
        out = _at_type(_route(term, _Value(ty, wires), {}, read), read.type_of(term)[1])
        chart = WirePerm(out.wires)
        return chart, effects.active, effects.writes
    except (_NotRouting, TypeCheckError, ValueError):
        return WirePerm(wires), set(wires), set(wires)


def _dependency_layers(factors):
    """Canonical trace up to exchanges of independent controlled permutations.

    Both readers certify phase-free permutations with read-only addresses.
    A selector depends on the last use of every wire moved in ANY branch.
    Hence dependent selectors have strictly increasing layers. Sorting by
    layer crosses only independent selectors, even for shared controls.
    Keep multiplicity, typed control order, and the entire local branch table
    (including its arity, which determines identity padding). No joint table.
    """
    last = {}
    layers = Counter()
    for factor in factors:
        branches = tuple(frozenset(factor.movements(i).items())
                         for i in range(len(factor.branches)))
        moved = {wire for movement in branches for wire, _ in movement}
        layer = 1 + max((last.get(wire, 0) for wire in moved), default=0)
        for wire in moved:
            last[wire] = layer
        layers[layer, factor.tag, factor.address, branches] += 1
    return layers


def _check_trace_restore(reference, factors, backward, cod, dom, types):
    reverse_reference, reverse_factors = _routing_trace(backward, cod, dom, types)
    if reverse_reference != inverse(reference) or len(reverse_factors) != len(factors):
        raise _NotRouting
    transported = _inverse_factors(reverse_factors, reference.new_to_old)
    if _dependency_layers(factors) != _dependency_layers(transported):
        raise _NotRouting


def _complete_projection(branch, live):
    """Keep demanded output sources and close the open paths into cycles."""
    sources = {branch.new_to_old[i] for i in live}
    projected = list(range(branch.n))
    for i in live:
        projected[i] = branch.new_to_old[i]
    for head in live - sources:
        tail = projected[head]
        while tail in live:
            tail = projected[tail]
        projected[tail] = head
    return WirePerm(projected), sources


def _leaves(ty, wires):
    if isinstance(ty, Ten):
        boundary = width(ty.left)
        yield from _leaves(ty.left, wires[:boundary])
        yield from _leaves(ty.right, wires[boundary:])
    else:
        yield ty, wires


def _projected_selector(dom, factor, branches):
    # A binary selector admits controlled physical exchanges without
    # restaging its tensor cuts. Reify the common branch as ordinary wiring.
    if len(factor.address) == 1 and len(branches) == 2:
        first, second = branches
        local_first = _wire_term(factor.payload_ty, first)
        _wire_term(factor.payload_ty, second)
        if isinstance(local_first, Id):
            # A local identity extends to the ambient identity.
            operations = [Id(dom)]
        else:
            order = list(range(width(dom)))
            for i, source in enumerate(first.new_to_old):
                order[factor.payload[i]] = factor.payload[source]
            operations = [_wire_term(dom, WirePerm(order))]
        desired = compose(second, inverse(first)).new_to_old
        order = list(range(len(desired)))
        at = order.copy()
        for i, source in enumerate(desired):
            if order[i] != source:
                j = at[source]
                at[order[i]], at[source] = j, i
                order[i], order[j] = order[j], order[i]
                operations.append(CSWAP(factor.address[0], factor.payload[i], factor.payload[j], dom))
        return Seq(*operations) if len(operations) > 1 else operations[0]

    # Keep the original nominal chart for wider selectors, including their
    # idle behavior on padded tag words. Reject projections that cannot be
    # reified from the original typed leaves.
    tag, payload = factor.tag, factor.payload_ty
    placed = factor.address + factor.payload
    rest = list(_leaves(dom, tuple(range(width(dom)))))
    try:
        for leaf in (*_leaves(tag, factor.address), *_leaves(payload, factor.payload)):
            rest.remove(leaf)
    except ValueError as exc:
        raise _NotRouting from exc
    grouped = Ten(tag, payload)
    select = DatatypeControl(factor.name, len(branches), tag, payload,
                             tuple(_wire_term(payload, branch) for branch in branches))
    if rest:
        residual = rest[-1][0]
        for ty, _ in reversed(rest[:-1]):
            residual = Ten(ty, residual)
        placed += tuple(wire for _, wires in rest for wire in wires)
        grouped = Ten(grouped, residual)
        select = TenTerm(select, Id(residual))
    enter = _wire_term(dom, WirePerm(placed), grouped)
    return Seq(enter, select, Inverse(enter))


def _projected_scope(forward, body, backward):
    """Project an ordered routing trace onto the actual action support."""
    dom, cod = type_of(forward)
    if _has_arrow(dom) or _has_arrow(cod) or type_of(body) != (cod, cod):
        raise _NotRouting
    types = {}
    reference, factors = _routing_trace(forward, dom, cod, types)
    if not factors:
        raise _NotRouting
    if backward is not None:
        if type_of(backward) != (cod, dom):
            raise _NotRouting
        _check_trace_restore(reference, factors, backward, cod, dom, types)

    from compile.indexed_readout import rewrite_indexed_readout

    def structural_permutation(term, source, target):
        try:
            order, read = _permutation(term, source, target, types)
        except _NotRouting:
            return None
        return order if read.selector is None else None

    if len({wire for factor in factors for wire in factor.address}) <= 3:
        address, charts = _trace_charts(reference, factors)
        readout = rewrite_indexed_readout(dom, cod, body, address, charts,
                                          structural_permutation, _wire_term)
        if readout is not None:
            return readout

    live = {reference.new_to_old[i] for i in _action_support(body, cod)}
    read_addresses = {wire for factor in factors if not live.isdisjoint(factor.address)
                      for wire in factor.address}
    if read_addresses:
        to_output = inverse(reference).new_to_old
        if not _preserves_addresses(body, cod, (to_output[wire] for wire in read_addresses)):
            raise _NotRouting
    route = []
    changed = False
    for factor in reversed(factors):
        projected = []
        positions = {i for i, wire in enumerate(factor.payload) if wire in live}
        live.difference_update(factor.payload)
        if len(factor.branches) < 1 << len(factor.address):
            live.update(factor.payload[i] for i in positions)
        for branch in factor.branches:
            restricted, sources = _complete_projection(branch, positions)
            live.update(factor.payload[i] for i in sources)
            projected.append(restricted)
            changed |= restricted != branch
        identity = WirePerm(range(len(factor.payload)))
        if any(branch != identity for branch in projected):
            route.append((factor, projected))
    if not changed:
        raise _NotRouting
    # Reify a scope only if liveness actually changed its wiring.
    route = [_projected_selector(dom, f, branches) for f, branches in route]
    align = _wire_term(dom, reference, cod)
    # Backward liveness preserved each demanded wire and all sector controls.
    # The difference between the views only permutes unused wires within a
    # sector, and the certified inverse cancels it after the same action.
    return RepresentationScope(Seq(*reversed(route), align) if route else align, body)


def _relabel_address(ty, factor, perm, start=0):
    """Place a legal-word permutation on the factor's original typed tag."""
    if ty == factor.tag and factor.address == tuple(range(start, start + width(ty))):
        return TagPerm(perm, ty)
    if not isinstance(ty, Ten):
        raise _NotRouting
    boundary = start + width(ty.left)
    if factor.address[-1] < boundary:
        return TenTerm(_relabel_address(ty.left, factor, perm, start), Id(ty.right))
    if factor.address[0] >= boundary:
        return TenTerm(Id(ty.left), _relabel_address(ty.right, factor, perm, boundary))
    raise _NotRouting


def _factor_scope(forward, body, backward):
    """Certify independent selectors without a product of cases."""
    dom, cod = type_of(forward)
    if _has_arrow(dom) or _has_arrow(cod) or type_of(body) != (cod, cod):
        raise _NotRouting
    types = {}
    reference, factors = _factor_view(forward, dom, cod, types)
    if not factors:
        raise _NotRouting
    if backward is not None:
        if type_of(backward) != (cod, dom):
            raise _NotRouting
        _check_trace_restore(reference, factors, backward, cod, dom, types)

    support = {reference.new_to_old[i] for i in _action_support(body, cod)}
    read_addresses = {wire for factor in factors if not support.isdisjoint(factor.address)
                      for wire in factor.address}
    if read_addresses:
        to_output = inverse(reference).new_to_old
        if not _preserves_addresses(body, cod, (to_output[wire] for wire in read_addresses)):
            raise _NotRouting
    route = []
    aligned = tuple(reference.new_to_old)
    for factor in factors:
        anchor = 0
        padded = len(factor.branches) < 1 << len(factor.address)
        moving = tuple(
            i for i, wire in enumerate(factor.payload)
            if wire in support and (
                (padded and factor.branches[0].new_to_old[i] != i)
                or any(branch.new_to_old[i] != factor.branches[0].new_to_old[i]
                       for branch in factor.branches[1:])
            )
        )
        if moving:
            cells = tuple(
                tuple(factor.payload[branch.new_to_old[i]] for i in moving)
                for branch in factor.branches
            )
            if len(set(cells)) != len(cells):
                raise _NotRouting
            default = tuple(factor.payload[i] for i in moving) if padded else None
            distinct_cells = set(cells)
            if default is not None:
                distinct_cells.add(default)
            wires = [wire for cell in distinct_cells for wire in cell]
            if len(set(wires)) != len(wires):
                raise _NotRouting
            plan = address_route(cells, factor.address, default)
            if plan is None:
                raise _NotRouting
            relabel = None
            if plan.tag_permutation is not None:
                relabel = _relabel_address(dom, factor, plan.tag_permutation)
                route.append(relabel)
            route.extend(CSWAP(control, left, right, dom)
                         for control, left, right in plan.swaps)
            if relabel is not None and not read_addresses.isdisjoint(factor.address):
                # Recoding is private to routing. The local action reads
                # the original sector, including its phase and defaults.
                route.append(Inverse(relabel))
            anchor = plan.anchor
        aligned = factor.rename(anchor, aligned)

    if not route:
        raise _NotRouting
    # Both views expose the same ordered support. Their difference acts on
    # the residual alone and commutes with the joint body, even for entangled
    # address registers. The certified restore cancels that difference.
    align = _wire_term(dom, WirePerm(aligned), cod)
    return RepresentationScope(Seq(*route, align), body)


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


def structural_case_route(plan):
    """Certify a forwarding case with pure wire permutations in its arms."""
    from compile.frames import semantic_dim

    context, result, tag = plan.ctx_ty, plan.c_ty, plan.sum_ty
    arity = len(plan.arms)
    if (arity < 2 or arity != 1 << width(tag)
            or any(semantic_dim(ty) != 1 << width(ty) for ty in (context, result))):
        return None

    # Unit payloads occupy no wires. All physical tag words are represented.
    # Read each branch on the original payload placement and factor a
    # common layout conversion out of the selector.
    source = Ten(context, Unit()) if plan.sum_on_right else Ten(Unit(), context)
    target = Ten(Unit(), result)
    types = {}
    orders = []
    try:
        for index, arm in enumerate(plan.arms):
            if arm.offset != index or arm.count != 1 or type_of(arm.term) != (source, target):
                return None
            order, read = _permutation(arm.term, source, target, types)
            if read.selector is not None:
                return None
            orders.append(order)
        align = _wire_term(context, orders[0], result)
        to_context = inverse(orders[0])
        branches = tuple(_wire_term(context, compose(to_context, order)) for order in orders)
    except (_NotRouting, TypeCheckError, ValueError):
        return None
    return DatatypeControl("case", arity, tag, context, branches), align


def _lane_support(term, ty):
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
                    active = {i for step in spine for i in _lane_support(step, lane)}
                else:
                    active = range(width(lane))
                placed.extend(offset + i for i in sorted(active))
                offset += width(lane)
            return tuple(placed)
    return tuple(range(width(ty)))


def _action_support(term, ty):
    """Read support through a nested body chart as well as independent lanes."""
    chart, active, _ = _body_chart(term, ty)
    active.update(wire for i, source in enumerate(chart.new_to_old)
                  if i != source for wire in (i, source))
    return tuple(wire for wire in _lane_support(term, ty) if wire in active)


def _preserves_addresses(body, ty, address):
    """Read-only use must return each basis key to its own ordered wire."""
    chart, _, writes = _body_chart(body, ty)
    return all(chart.new_to_old[wire] == wire and wire not in writes for wire in address)


def _binary_scope(dom, cod, body, address, views):
    """Use an equivalent focus view on the action's certified support."""
    support = _action_support(body, cod)
    if not set(address).isdisjoint(support) and not _preserves_addresses(body, cod, address):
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


def _read_children(term):
    from compile.to_pytket import _subterms
    # A selector's arms are alternatives, not additional reads.
    if isinstance(term, (DatatypeControl, _SwapRun)):
        return ()
    return _subterms(term)


def _count_reads(term, parts):
    if isinstance(term, _SwapRun):
        return len(term.steps)
    if isinstance(term, DatatypeControl):
        return 1
    return sum(parts)


def _has_read(term, count=1):
    return fold_nodes(term, _read_children, _count_reads) >= count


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


def _scope_application(term):
    """Retain the split cut when a closed application supplies a scope."""
    from compile.to_pytket import _free_names, _substitute

    original = term
    arguments = []
    while isinstance(term, Apply):
        arguments.append(term.arg)
        term = term.f
    operand = arguments.pop(0)
    if arguments and not _has_read(original):
        raise _NotRouting
    # Instantiate the operation parameters, keeping the application to the
    # data explicit. Ordinary normalization can subsequently erase the cut,
    # for example when the local action itself is a structural permutation.
    for argument in reversed(arguments):
        if (not isinstance(term, Lam) or isinstance(term, PositionalLam)
                or not _has_arrow(term.dom) or term.name not in _free_names(term.body)
                or type_of(argument)[1] != term.dom):
            raise _NotRouting
        term = _substitute(term.body, term.name, argument)
    if (not isinstance(term, Lam) or isinstance(term, PositionalLam)
            or _has_arrow(term.dom) or not isinstance(term.body, LetPair)):
        raise _NotRouting
    split = term.body
    if not _has_read(split.pair):
        raise _NotRouting
    view_ty = Ten(split.ty_x, split.ty_y)
    consumer = split.body
    if isinstance(consumer, Apply) and isinstance(consumer.arg, Pair):
        connected = consumer.arg
        restore = consumer.f
    elif isinstance(consumer, Seq) and isinstance(consumer.f, Pair):
        connected, restore = consumer.f, consumer.g
    else:
        raise _NotRouting
    if _free_names(restore) or _free_names(split.pair) != {term.name}:
        raise _NotRouting
    restore_domain, restore_result = type_of(restore)
    if isinstance(consumer, Apply):
        if not isinstance(restore_result, Arrow):
            raise _NotRouting
        restored_from = restore_result.dom
        backward = Apply(restore, Id(restored_from))
    else:
        restored_from, backward = restore_domain, restore
    if not isinstance(restored_from, Ten):
        raise _NotRouting
    left, right = Var(split.x, split.ty_x), Var(split.y, split.ty_y)
    if connected.snd == right and restored_from.right == right.ty and _free_names(connected.fst) == {left.name}:
        action = Apply(Lam(left.name, left.ty, restored_from.left, connected.fst), Id(left.ty))
        body = TenTerm(action, Id(right.ty))
    elif connected.fst == left and restored_from.left == left.ty and _free_names(connected.snd) == {right.name}:
        action = Apply(Lam(right.name, right.ty, restored_from.right, connected.snd), Id(right.ty))
        body = TenTerm(Id(left.ty), action)
    else:
        raise _NotRouting
    forward = Apply(Lam(term.name, term.dom, view_ty, split.pair), Id(term.dom))
    scoped = _factor_or_project(forward, body, backward, retain=True)
    if type_of(operand)[1] != term.dom:
        raise _NotRouting
    return scoped if operand == Id(term.dom) else Seq(operand, scoped)


def _matching_scope(forward, body, backward, retain):
    try:
        return _factor_scope(forward, body, backward)
    except _NotRouting:
        pass
    try:
        return _projected_scope(forward, body, backward)
    except _NotRouting:
        if not retain or backward is None:
            raise
    # Even when routing cannot get smaller in isolation, a verified
    # explicit round trip can fuse with the next scope on the same view.
    dom, cod = type_of(forward)
    types = {}
    reference, factors = _routing_trace(forward, dom, cod, types)
    if not factors:
        raise _NotRouting
    _check_trace_restore(reference, factors, backward, cod, dom, types)
    return RepresentationScope(forward, body)


def _factor_or_project(forward, body, backward, *, retain=False):
    if backward is None:
        return _matching_scope(forward, body, backward, retain)
    dom, focused = type_of(forward)
    action_in, action_out = type_of(body)
    restore_in, result = type_of(backward)
    if action_in != focused or action_out != restore_in:
        raise _NotRouting
    if focused == restore_in and dom == result:
        return _matching_scope(forward, body, backward, retain)

    # Transport the two ends of the view through their fixed wiring. The
    # sectorwise inverse check still has to certify the transported restore.
    action_chart, _, _ = _body_chart(body, focused)
    action_wiring = _wire_term(focused, action_chart, restore_in)
    exit_chart, _ = _routing_trace(Seq(forward, action_wiring, backward), dom, result, {})
    exit_wiring = _wire_term(dom, exit_chart, result)
    local = Seq(body, Inverse(action_wiring))
    restore = Seq(action_wiring, backward, Inverse(exit_wiring))
    return Seq(_matching_scope(forward, local, restore, retain), exit_wiring)


def _routing_candidate(forward, body, backward):
    if _has_read(forward, 2):
        return _factor_or_project(forward, body, backward)
    try:
        return _certificate(forward, body, backward)
    except _NotRouting:
        return _factor_or_project(forward, body, backward)


def _direct_addressed_scope(forward, body, backward):
    from compile.addressed_actions import addressed_candidates

    if not _has_read(forward):
        raise _NotRouting
    dom, cod = type_of(forward)
    if _has_arrow(dom) or _has_arrow(cod) or type_of(body) != (cod, cod):
        raise _NotRouting
    types = {}
    reference, factors = _routing_trace(forward, dom, cod, types)
    if not factors or len({wire for factor in factors for wire in factor.address}) > 3:
        raise _NotRouting
    if backward is not None:
        if type_of(backward) != (cod, dom):
            raise _NotRouting
        _check_trace_restore(reference, factors, backward, cod, dom, types)

    def structural_permutation(term, source, target):
        try:
            order, read = _permutation(term, source, target, types)
        except _NotRouting:
            return None
        return order if read.selector is None else None

    address, charts = _trace_charts(reference, factors)
    return addressed_candidates(dom, cod, body, address, charts, structural_permutation, _wire_term)


def _prefer_addressed_candidate(routed, direct):
    from compile.rewrite_cost import CircuitCost
    from compile.to_pytket import AlignError, ProvenanceError, UnsupportedFrame, compile

    if routed is None:
        return direct
    try:
        baseline = compile(routed, rewrite=False)
        candidate = compile(direct, rewrite=False)
    except (TypeCheckError, ProvenanceError, UnsupportedFrame, AlignError, NotImplementedError, RuntimeError, ValueError):
        return routed
    # Both preserve the same full carrier. Select by native gate count, using
    # decomposed commands as a tiebreaker. The outer cost guard still applies.
    return direct if CircuitCost().choose(baseline, candidate) is candidate else routed


def _scope(forward, body, backward):
    try:
        direct = _direct_addressed_scope(forward, body, backward)
    except (_NotRouting, TypeCheckError, ValueError):
        direct = None
    try:
        routed = _routing_candidate(forward, body, backward)
    except _NotRouting:
        if direct is None:
            raise
        return direct
    return _prefer_addressed_candidate(routed, direct) if direct is not None else routed


def rewrite_routed_scope(term):
    try:
        if isinstance(term, RepresentationScope):
            return _scope(term.forward, term.body, None)
        if isinstance(term, Seq) and _has_read(term):
            return _scope(*_routing_spine(term))
        if isinstance(term, Apply):
            return _scope_application(term)
    except (_NotRouting, TypeCheckError, ValueError):
        pass
    return term
